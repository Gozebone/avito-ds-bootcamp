import math
import os
import pickle
import random
import sys
import time
import warnings

warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import qa_windows as M

TRAIN = os.environ.get('TRAIN', os.path.join(ROOT, 'data', 'train_clean_v2.csv'))
VAL = os.environ.get('VAL', os.path.join(ROOT, 'data', 'val.csv'))
TEST = os.environ.get('TEST', os.path.join(ROOT, 'data', 'test.csv'))
CALIB = os.environ.get('CALIB', os.path.join(HERE, 'calib_ids_v2.csv'))
OUT = M.OUT

def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    with open(M.DATA, 'rb') as f:
        dd = pickle.load(f)
    trdf = pd.read_csv(TRAIN, dtype={'chat_id': str}, keep_default_na=False)
    vadf = pd.read_csv(VAL, dtype={'chat_id': str}, keep_default_na=False)
    tedf = pd.read_csv(TEST, dtype={'chat_id': str}, keep_default_na=False)
    calib_ids = set(pd.read_csv(CALIB, dtype={'chat_id': str}, keep_default_na=False).chat_id.astype(str).tolist())
    print('loading tokenizer', M.MODEL_NAME, flush=True)
    tok = M.AutoTokenizer.from_pretrained(M.MODEL_NAME, use_fast=True)
    cand_maps = {}
    for split in ['train', 'val', 'test']:
        cm = {}
        for cid, vert, target, entries, msgs in dd[split]['dialogs']:
            seen = set()
            cs = []
            for t, val, idx in entries:
                if t not in seen:
                    seen.add(t)
                    cs.append(t)
            cm[str(cid)] = cs
        cand_maps[split] = cm
    print('building train QA windows...', flush=True)
    train_ex = []
    skipped = 0
    for i, r in enumerate(trdf.itertuples(index=False)):
        if str(r.chat_id) in calib_ids:
            continue
        target = str(r.target).strip()
        exs = M.prepare_dialog(r, tok, True, target)
        if target != 'NONE' and not any(e['has'] for e in exs):
            skipped += 1
            continue
        train_ex.extend(exs)
        if (i + 1) % 5000 == 0:
            print(' prep', i + 1, 'ex', len(train_ex), 'time', round(time.time() - t0, 1), flush=True)
    print('train windows', len(train_ex), 'pos windows', sum(e['has'] for e in train_ex), 'skipped pos', skipped, 'time', round(time.time() - t0, 1), flush=True)
    rep = {'Services': M.SVC_REPEAT, 'Realty': M.REALTY_REPEAT, 'Goods': 1, 'Transport': 1}
    order = []
    for i, ex in enumerate(train_ex):
        vert = M.VERTICALS[ex['vert']]
        order.extend([i] * rep.get(vert, 1))
    print('epoch examples', len(order), 'repeat', rep, flush=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    model = M.QAModel(M.MODEL_NAME).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=M.LR, weight_decay=0.01)
    steps_per_ep = math.ceil(len(order) / M.BATCH)
    total_steps = steps_per_ep * M.EPOCHS
    warmup = max(1, int(0.05 * total_steps))
    def _lr(step):
        if step < warmup:
            return max(0.05, step / max(1, warmup))
        prog = (step - warmup) / max(1, total_steps - warmup)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr)
    scaler = torch.amp.GradScaler('cuda')
    for ep in range(1, M.EPOCHS + 1):
        ds = M.TrainDS(train_ex, order)
        loader = DataLoader(ds, batch_size=M.BATCH, shuffle=True, num_workers=2, pin_memory=True, collate_fn=lambda b: M.collate_train(b, pad_id))
        model.train()
        t1 = time.time()
        tot = 0.0
        n = 0
        for step, (ids, att, st, en, has, vert) in enumerate(loader):
            ids = ids.cuda(non_blocking=True)
            att = att.cuda(non_blocking=True)
            st = st.cuda(non_blocking=True)
            en = en.cuda(non_blocking=True)
            has = has.cuda(non_blocking=True)
            opt.zero_grad()
            with torch.amp.autocast('cuda', dtype=torch.float16):
                sl, el, hl = model(ids, att)
                sl = sl.float()
                el = el.float()
                hl = hl.float()
                ls = F.cross_entropy(sl, st, reduction='none') + F.cross_entropy(el, en, reduction='none')
                w = torch.where(has > 0.5, M.SPAN_POS_W, 1.0)
                loss_s = (ls * w).mean() * 0.5
                loss_h = F.binary_cross_entropy_with_logits(hl, has)
                loss = loss_s + M.HAS_W * loss_h
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            n += 1
            if step % 50 == 0 or step == len(loader) - 1:
                print(f'ep {ep} step {step}/{len(loader)} loss {tot/n:.4f} span {loss_s.item():.3f} has {loss_h.item():.3f} lr {sched.get_last_lr()[0]:.2e} elapsed {time.time()-t1:.1f}s', flush=True)
        print(f'EPOCH {ep} loss {tot/max(1,n):.4f} time {time.time()-t1:.1f}s', flush=True)
        torch.save(model.state_dict(), os.path.join(OUT, f'{M.TAG}_ep{ep}.pt'))
        recs = M.infer_split(model, tok, vadf, cand_maps['val'])
        with open(os.path.join(OUT, f'{M.TAG}_val_ep{ep}.pkl'), 'wb') as f:
            pickle.dump(recs, f, protocol=4)
        P = T = C = 0
        for r in recs:
            pred = 'NONE'
            if r['top'] and r['top'][0][1] > 0:
                pred = r['top'][0][0]
            t = r['target']
            P += pred != 'NONE'
            T += t != 'NONE'
            C += pred != 'NONE' and t != 'NONE' and pred == t
        print(f'VAL QA-only ep{ep} top1 F1 {2*C/(P+T) if P+T else 0:.4f} C/P/T {C}/{P}/{T}', flush=True)
        print(f'EPOCH {ep} DONE', flush=True)
    calib_df = trdf[trdf.chat_id.isin(calib_ids)].reset_index(drop=True)
    for split, df in [('calib', calib_df), ('val', vadf), ('test', tedf)]:
        cm = cand_maps['train'] if split == 'calib' else cand_maps[split]
        recs = M.infer_split(model, tok, df, cm)
        with open(os.path.join(OUT, f'{M.TAG}_{split}.pkl'), 'wb') as f:
            pickle.dump(recs, f, protocol=4)
        print('saved', split, len(recs), flush=True)
    print('DONE QA', M.TAG, 'total', round(time.time() - t0, 1), flush=True)

if __name__ == '__main__':
    main()

import json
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

MODEL_NAME = os.environ['MODEL_NAME']
TAG = os.environ['TAG']
FOLD = int(os.environ['FOLD'])
COMBINED = os.environ.get('COMBINED', os.path.join(ROOT, 'data', 'combined_v2_val_folds.csv'))
TEST = os.environ.get('TEST', os.path.join(ROOT, 'data', 'test.csv'))
OUT = os.environ.get('OUT', os.path.join(ROOT, 'artifacts'))
EPOCHS = int(os.environ.get('EPOCHS', '1'))
LR = float(os.environ.get('LR', '1.5e-5'))
BATCH = int(os.environ.get('BATCH', '24'))

def main():
    os.makedirs(OUT, exist_ok=True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    t0 = time.time()
    comb = pd.read_csv(COMBINED, dtype={'chat_id': str}, keep_default_na=False)
    trdf = comb[comb.fold != FOLD].reset_index(drop=True)
    fold_df = comb[comb.fold == FOLD].reset_index(drop=True)
    tedf = pd.read_csv(TEST, dtype={'chat_id': str}, keep_default_na=False)
    with open(M.DATA, 'rb') as f:
        dd = pickle.load(f)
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
    cand_comb = {}
    cand_comb.update(cand_maps['train'])
    cand_comb.update(cand_maps['val'])

    print('loading tokenizer', MODEL_NAME, 'fold', FOLD, 'train rows', len(trdf), 'holdout', len(fold_df), flush=True)
    tok = M.AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    print('prepping train windows...', flush=True)
    train_ex = []
    skipped = 0
    for i, r in enumerate(trdf.itertuples(index=False)):
        target = str(r.target).strip()
        exs = M.prepare_dialog(r, tok, True, target)
        if target != 'NONE' and not any(e['has'] for e in exs):
            skipped += 1
            continue
        train_ex.extend(exs)
        if (i + 1) % 5000 == 0:
            print(' prep', i + 1, 'examples', len(train_ex), 'time', round(time.time() - t0, 1), flush=True)
    print('train windows', len(train_ex), 'positive windows', sum(e['has'] for e in train_ex), 'skipped', skipped, flush=True)
    rep = {'Services': M.SVC_REPEAT, 'Realty': M.REALTY_REPEAT, 'Goods': 1, 'Transport': 1}
    order = []
    for i, ex in enumerate(train_ex):
        vert = M.VERTICALS[ex['vert']]
        order.extend([i] * rep.get(vert, 1))
    print('epoch examples', len(order), flush=True)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    model = M.QAModel(MODEL_NAME).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = math.ceil(len(order) / BATCH) * EPOCHS
    warmup = max(1, int(0.05 * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return max(0.05, step / max(1, warmup))
        prog = (step - warmup) / max(1, total_steps - warmup)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler('cuda')

    for ep in range(1, EPOCHS + 1):
        ds = M.TrainDS(train_ex, order)
        loader = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=2,
                            pin_memory=True, collate_fn=lambda b: M.collate_train(b, pad_id))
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
                print(f'fold{FOLD} ep{ep} step {step}/{len(loader)} loss {tot/n:.4f} '
                      f'lr {sched.get_last_lr()[0]:.2e} elapsed {time.time()-t1:.1f}s', flush=True)
        print(f'FOLD {FOLD} EPOCH {ep} loss {tot/max(1,n):.4f} time {time.time()-t1:.1f}s', flush=True)
        torch.save(model.state_dict(), os.path.join(OUT, f'qa_oof_{TAG}_fold{FOLD}_ep{ep}.pt'))
        recs = M.infer_split(model, tok, fold_df, cand_comb)
        with open(os.path.join(OUT, f'qa_oof_{TAG}_fold{FOLD}_ep{ep}.pkl'), 'wb') as f:
            pickle.dump(recs, f, protocol=4)
        print('saved heldout', TAG, FOLD, ep, len(recs), flush=True)
        recs_t = M.infer_split(model, tok, tedf, cand_maps['test'])
        with open(os.path.join(OUT, f'qa_oof_{TAG}_fold{FOLD}_test_ep{ep}.pkl'), 'wb') as f:
            pickle.dump(recs_t, f, protocol=4)
        print('saved test', TAG, FOLD, ep, len(recs_t), flush=True)
    print('DONE QA OOF', TAG, FOLD, round(time.time() - t0, 1), flush=True)

if __name__ == '__main__':
    main()

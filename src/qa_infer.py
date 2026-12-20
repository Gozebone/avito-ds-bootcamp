import os
import pickle
import sys
import time
import warnings

warnings.filterwarnings('ignore')
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import qa_windows as M

TRAIN = os.environ.get('TRAIN', os.path.join(ROOT, 'data', 'train_clean_v2.csv'))
VAL = os.environ.get('VAL', os.path.join(ROOT, 'data', 'val.csv'))
TEST = os.environ.get('TEST', os.path.join(ROOT, 'data', 'test.csv'))
CALIB = os.environ.get('CALIB', os.path.join(HERE, 'calib_ids_v2.csv'))
TAG = os.environ['TAG']
CKPT = os.environ['CKPT']
OUT = M.OUT

def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    with open(M.DATA, 'rb') as f:
        dd = pickle.load(f)
    trdf = pd.read_csv(TRAIN, dtype={'chat_id': str}, keep_default_na=False)
    vadf = pd.read_csv(VAL, dtype={'chat_id': str}, keep_default_na=False)
    tedf = pd.read_csv(TEST, dtype={'chat_id': str}, keep_default_na=False)
    calib_ids = set(pd.read_csv(CALIB, dtype={'chat_id': str}, keep_default_na=False).chat_id.astype(str).tolist())
    calib_df = trdf[trdf.chat_id.isin(calib_ids)].reset_index(drop=True)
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
    tok = M.AutoTokenizer.from_pretrained(M.MODEL_NAME, use_fast=True)
    model = M.QAModel(M.MODEL_NAME).cuda()
    sd = torch.load(CKPT, map_location='cuda')
    model.load_state_dict(sd)
    model.eval()
    for split, df in [('calib', calib_df), ('val', vadf), ('test', tedf)]:
        cm = cand_maps['train'] if split == 'calib' else cand_maps[split]
        recs = M.infer_split(model, tok, df, cm)
        with open(os.path.join(OUT, f'{TAG}_{split}.pkl'), 'wb') as f:
            pickle.dump(recs, f, protocol=4)
        print('saved', TAG, split, len(recs), flush=True)
    print('DONE INFER', TAG, round(time.time() - t0, 1), flush=True)

if __name__ == '__main__':
    main()

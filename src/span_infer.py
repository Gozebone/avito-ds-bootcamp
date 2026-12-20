import os
import pickle
import sys
import time

import pandas as pd
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import span_train as S

MODEL_NAME = os.environ.get('MODEL_NAME', 'ai-forever/ruRoberta-large')
DATA = os.environ.get('DATA', os.path.join(ROOT, 'data', 'neural_data_refined_clean_v2.pkl'))
TEST = os.environ.get('TEST', os.path.join(ROOT, 'data', 'test.csv'))
CKPT = os.environ.get('CKPT', os.path.join(ROOT, 'artifacts', 'span_roberta_large_ep3.pt'))
OUT = os.environ.get('SPAN_OUT', os.path.join(ROOT, 'artifacts', 'span_roberta_large_test_ep3.pkl'))
BATCH = int(os.environ.get('EVAL_BATCH', '16'))

def main():
    t0 = time.time()
    with open(DATA, 'rb') as f:
        dd = pickle.load(f)
    cand_map = {}
    for cid, vert, target, entries, msgs in dd['test']['dialogs']:
        seen = set()
        cs = []
        for t, val, idx in entries:
            if t not in seen:
                seen.add(t)
                cs.append(t)
        cand_map[str(cid)] = cs
    df = pd.read_csv(TEST, dtype={'chat_id': str}, keep_default_na=False)
    df['target'] = ''
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    ex = []
    for r in df.itertuples(index=False):
        e = S.build_example(r, tok, cand_map.get(str(r.chat_id), []), False)
        if e is not None:
            ex.append(e)
    print('preprocessed', len(ex), round(time.time() - t0, 1), flush=True)
    cfg = AutoConfig.from_pretrained(MODEL_NAME)
    orig_auto = S.AutoModel
    class _AutoModel:
        @staticmethod
        def from_pretrained(*a, **k):
            return AutoModel.from_config(cfg, add_pooling_layer=False)
    S.AutoModel = _AutoModel
    try:
        model = S.SpanModel('config')
    finally:
        S.AutoModel = orig_auto
    sd = torch.load(CKPT, map_location='cpu')
    model.load_state_dict(sd)
    model = model.half().cuda()
    recs = S.score_val(model, tok, ex, S.VERTICALS, batch=BATCH)
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    with open(OUT, 'wb') as f:
        pickle.dump(recs, f, protocol=4)
    print('saved', OUT, len(recs), round(time.time() - t0, 1), flush=True)

if __name__ == '__main__':
    main()

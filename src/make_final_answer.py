import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, 'data')
ART = os.path.join(ROOT, 'artifacts')
PROBS = sys.argv[3] if len(sys.argv) > 3 else os.path.join(ART, 'model_probs_val_test.pkl')
SPAN_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ART, 'span_roberta_large_test_ep3.pkl')
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'answer.csv')

for path, name in [(PROBS, 'model_probs_val_test.pkl'), (SPAN_PATH, 'span_roberta_large_test_ep3.pkl')]:
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f'Missing required artifact {name}: {path}')
with open(PROBS, 'rb') as f:
    d = pickle.load(f)
Mt12, Mt_f = d['Mt12'], d['Mt_final']
tedf = pd.read_csv(os.path.join(DATA, 'test.csv'), dtype={'chat_id': str}, keep_default_na=False)
Ad = {str(cid): {str(r.cand): float(r.p12) for r in g.itertuples(index=False)}
      for cid, g in Mt12.groupby('cid')}
Bd = {str(cid): {str(r.cand): float(r.p_final) for r in g.itertuples(index=False)}
      for cid, g in Mt_f.groupby('cid')}
with open(SPAN_PATH, 'rb') as f:
    recs = pickle.load(f)
span = {str(r['cid']): r for r in recs}
BASE_THR = {'Goods': 0.92, 'Realty': 0.90, 'Services': 0.64, 'Transport': 0.88}
ALPHA = {'Goods': 0.3, 'Realty': 0.3, 'Services': 0.3, 'Transport': 0.3}
BETA = {'Goods': 0.2, 'Realty': 0.2, 'Services': 0.0, 'Transport': 0.2}

def span_probs(cid, opts):
    r = span.get(cid)
    if r is None:
        return {c: 0.0 for c in opts}
    scores = {str(c): float(s) for c, s in r.get('cand_spans', [])}
    vals = np.array([scores.get(c, -10.0) for c in opts] + [float(r.get('none_score', -10.0))])
    vals = vals - vals.max()
    ez = np.exp(vals)
    p = ez / ez.sum()
    return {c: float(p[i]) for i, c in enumerate(opts)}

rows = []
for r in tedf.itertuples(index=False):
    cid = str(r.chat_id)
    vert = r.vertical
    da = Ad.get(cid, {})
    db = Bd.get(cid, {})
    opts = list(set(da) | set(db))
    if span:
        rr = span.get(cid)
        if rr and rr.get('best_cand') and rr.get('best_cand') != 'NONE':
            if rr['best_cand'] not in opts:
                opts.append(rr['best_cand'])
    if not opts:
        pred = 'NONE'
    else:
        sp = span_probs(cid, opts) if span else {}
        scores = {c: ALPHA[vert] * da.get(c, 0.0) + (1 - ALPHA[vert]) * db.get(c, 0.0)
                  + BETA[vert] * sp.get(c, 0.0) for c in opts}
        c = max(opts, key=lambda x: scores[x])
        pred = c if scores[c] >= BASE_THR[vert] else 'NONE'
    rows.append({'chat_id': cid, 'target_price': pred})

out = pd.DataFrame(rows)
out.to_csv(OUT_PATH, index=False)
bad = 0
nonnone = 0
pmap = {r['chat_id']: r['target_price'] for r in rows}
for r in tedf.itertuples(index=False):
    tp = pmap[str(r.chat_id)]
    if tp == 'NONE':
        continue
    nonnone += 1
    b = ' || '.join(str(m.get('text', '') or '') for m in json.loads(r.payload) if not m.get('side', False))
    if tp not in b:
        bad += 1
print('saved', OUT_PATH, 'rows', len(out), 'nonNONE', nonnone, 'bad_substr', bad)

import json
import os
import pickle
import sys
import time
import warnings

warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import meta_features as MF

DATA = os.path.join(ROOT, 'data')
ART = os.path.join(ROOT, 'artifacts')
os.makedirs(ART, exist_ok=True)
COMB = os.path.join(DATA, 'combined_v2_val_folds.csv')
CACHE = os.path.join(ART, 'ens_oof_qa2.pkl')
VERTICALS = ['Goods', 'Realty', 'Services', 'Transport']

def build_table():
    comb = pd.read_csv(COMB, dtype={'chat_id': str}, keep_default_na=False)
    qa_maps = {}
    for model in ['roberta', 'bert']:
        recs = {}
        for f in range(5):
            p = os.path.join(ART, f'qa_oof_{model}_fold{f}_ep1.pkl')
            with open(p, 'rb') as fh:
                rr = pickle.load(fh)
            for r in rr:
                recs[str(r['cid'])] = r
        qa_maps[model] = recs
        print('loaded QA OOF', model, len(recs), flush=True)

    n_train = len(comb[comb.source == 'train_v2'])
    loc = pickle.load(open(os.path.join(ART, 'local_v11_oof.pkl'), 'rb'))
    tr_probs = loc['probs'][:loc['offset']]
    va_probs = loc['probs'][loc['offset']:]
    local_map = {}
    for d in loc['per_dialog'][:n_train]:
        cid, vert, target, entries = d
        local_map[str(cid)] = (vert, str(target), [(t, float(val), float(tr_probs[idx])) for t, val, idx in entries])
    for d in loc['val_dialogs']:
        cid, vert, target, entries = d
        local_map[str(cid)] = (vert, str(target), [(t, float(val), float(va_probs[idx])) for t, val, idx in entries])
    assert len(local_map) == len(comb)

    raw_map = {}
    for r in comb.itertuples(index=False):
        msgs = json.loads(r.payload)
        b = ' || '.join(str(m.get('text', '') or '').replace('\n', ' ') for m in msgs if not m.get('side', False))
        s = ' || '.join(str(m.get('text', '') or '').replace('\n', ' ') for m in msgs if m.get('side', False))
        raw_map[str(r.chat_id)] = (b, s)

    cids = [str(c) for c in comb.chat_id]
    print('building combined meta rows...', flush=True)
    t0 = time.time()
    X, M, feat_names = MF.build_rows(local_map, qa_maps, raw_map, cids)
    print('built', len(M), 'rows', len(feat_names), 'features in', round(time.time() - t0, 1), 's', flush=True)
    M['fold'] = M.cid.map(dict(zip(comb.chat_id.astype(str), comb.fold))).astype(int)
    M['y'] = ((M.cand.values == M.target.values) & (M.target.values != 'NONE')).astype(int)
    with open(CACHE, 'wb') as f:
        pickle.dump((X, M, feat_names, None), f, protocol=4)
    return comb, X, M, feat_names

def make_model(kind):
    if kind == 'cat':
        return CatBoostClassifier(iterations=350, learning_rate=0.05, depth=4, l2_leaf_reg=8,
                                  random_seed=42, verbose=False, thread_count=-1,
                                  auto_class_weights='Balanced')
    if kind == 'hgb':
        return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.04, max_leaf_nodes=7,
                                               min_samples_leaf=30, l2_regularization=5.0,
                                               max_features=0.8, random_state=42)
    if kind == 'lr':
        return LogisticRegression(max_iter=400, C=0.5, class_weight='balanced')
    raise ValueError(kind)

def fit_predict(kind, Xtr, ytr, Xte):
    if kind == 'lr':
        sc = StandardScaler()
        Xtr = sc.fit_transform(Xtr)
        Xte = sc.transform(Xte)
        m = make_model(kind)
        m.fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1]
    m = make_model(kind)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]

def main():
    if os.path.exists(CACHE):
        with open(CACHE, 'rb') as f:
            X, M, feat_names, _ = pickle.load(f)
        comb = pd.read_csv(COMB, dtype={'chat_id': str}, keep_default_na=False)
        if 'fold' not in M.columns:
            M['fold'] = M.cid.map(dict(zip(comb.chat_id.astype(str), comb.fold))).astype(int)
            M['y'] = ((M.cand.values == M.target.values) & (M.target.values != 'NONE')).astype(int)
        print('loaded cached rows', len(M), flush=True)
    else:
        comb, X, M, feat_names = build_table()

    for c in feat_names:
        if X[c].dtype == object:
            X[c] = pd.to_numeric(X[c], errors='coerce')
    X = X.fillna(0.0)
    folds = M.fold.values
    y = M.y.values

    oof = {k: np.full(len(M), np.nan, dtype=np.float32) for k in ['cat', 'hgb', 'lr']}
    t0 = time.time()
    for f in range(5):
        for vert in VERTICALS:
            tr = np.where((folds != f) & (M.vertical.values == vert))[0]
            va = np.where((folds == f) & (M.vertical.values == vert))[0]
            if len(va) == 0 or len(tr) == 0:
                continue
            Xtr = X.iloc[tr][feat_names].values.astype(np.float32)
            ytr = y[tr]
            Xva = X.iloc[va][feat_names].values.astype(np.float32)
            for kind in ['cat', 'hgb', 'lr']:
                oof[kind][va] = fit_predict(kind, Xtr, ytr, Xva)
            print('fold', f, vert, 'done', round(time.time() - t0, 1), flush=True)

    prob = 0.4 * oof['cat'] + 0.3 * oof['hgb'] + 0.3 * oof['lr']
    all_targets = comb.set_index(comb.chat_id.astype(str))['target'].astype(str).to_dict()
    all_vert = comb.set_index(comb.chat_id.astype(str))['vertical'].to_dict()
    all_source = comb.set_index(comb.chat_id.astype(str))['source'].to_dict()

    def eval_thr(meta, probs, thr, vert=None, cids_subset=None):
        tmp = meta[['cid', 'target', 'cand']].copy()
        tmp['p'] = probs
        if vert is not None:
            tmp = tmp[meta.vertical.values == vert]
        best = tmp.sort_values(['cid', 'p'], ascending=[True, False]).groupby('cid', as_index=False).first()
        bestmap = dict(zip(best.cid.astype(str), zip(best.cand.astype(str), best.p.astype(float))))
        cids = list(all_targets.keys()) if vert is None else [c for c in all_targets if all_vert[c] == vert]
        if cids_subset is not None:
            cids = [c for c in cids if c in cids_subset]
        P = T = C = 0
        for cid in cids:
            t = str(all_targets[cid])
            if cid in bestmap:
                cand, p = bestmap[cid]
                pred = cand if p >= thr else 'NONE'
            else:
                pred = 'NONE'
            P += pred != 'NONE'
            T += t != 'NONE'
            C += pred != 'NONE' and t != 'NONE' and pred == t
        return (2 * C / (P + T) if P + T else 0.0), C, P, T

    thr = {}
    res = {}
    for vert in VERTICALS:
        best = (-1, 0.5, None)
        for k in range(1, 100):
            t = k / 100
            f1, C, P, T = eval_thr(M, prob, t, vert=vert)
            if f1 > best[0]:
                best = (f1, t, (C, P, T))
        thr[vert] = best[1]
        C, P, T = best[2]
        res[vert] = (best[0], C, P, T, best[1])
        print('OOF', vert, 'F1', round(best[0], 5), 'C/P/T', (C, P, T), 'thr', best[1], flush=True)
    macro = np.mean([res[v][0] for v in res])
    print('OOF MACRO', round(macro, 5), flush=True)

    train_cids = set(comb[comb.source == 'train_v2'].chat_id.astype(str))
    val_cids = set(comb[comb.source == 'val'].chat_id.astype(str))
    for subset_name, subset in [('train_v2', train_cids), ('val', val_cids)]:
        vals = []
        for vert in VERTICALS:
            f1, C, P, T = eval_thr(M, prob, thr[vert], vert=vert, cids_subset=subset)
            vals.append(f1)
            print('OOF subset', subset_name, vert, round(f1, 4), (C, P, T), flush=True)
        print('OOF subset', subset_name, 'MACRO', round(np.mean(vals), 5), flush=True)

    tmp = M[['cid', 'vertical', 'target', 'cand']].copy()
    tmp['p'] = prob
    best = tmp.sort_values(['cid', 'p'], ascending=[True, False]).groupby('cid', as_index=False).first()
    best['pred'] = [r.cand if r.p >= thr[r.vertical] else 'NONE' for r in best.itertuples(index=False)]
    best['source'] = best.cid.astype(str).map(all_source)
    best.to_csv(os.path.join(ART, 'oof_full_dialog_preds.csv'), index=False)

    with open(os.path.join(ART, 'oof_full_results.pkl'), 'wb') as f:
        pickle.dump({'thr': thr, 'res': res, 'macro': macro, 'oof_prob': prob,
                     'M_fold': M.fold.values, 'M_y': y}, f, protocol=4)
    print('Saved artifacts/oof_full_results.pkl', flush=True)

if __name__ == '__main__':
    main()

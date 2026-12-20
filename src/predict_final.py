import json
import os
import pickle
import sys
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
VERTICALS = ['Goods', 'Realty', 'Services', 'Transport']

def aggregate_test_qa(model, tedf):
    per = {}
    for f in range(5):
        p = os.path.join(ART, f'qa_oof_{model}_fold{f}_test_ep1.pkl')
        with open(p, 'rb') as fh:
            recs = pickle.load(fh)
        for r in recs:
            cid = str(r['cid'])
            if cid not in per:
                per[cid] = {'top': {}, 'cand_scores': {}, 'has_prob': [], 'has_logit': [],
                            'none_score': [], 'vertical': r['vertical'], 'target': r.get('target', '')}
            d = per[cid]
            for t, sc in r.get('top', []):
                d['top'].setdefault(t, []).append(float(sc))
            for t, sc in r.get('cand_scores', {}).items():
                d['cand_scores'].setdefault(t, []).append(float(sc))
            d['has_prob'].append(float(r.get('has_prob', 0.0)))
            d['has_logit'].append(float(r.get('has_logit', 0.0)))
            d['none_score'].append(float(r.get('none_score', 0.0)))
    out = {}
    nf = 5
    for cid, d in per.items():
        top_avg = {t: sum(v + [-10.0] * (nf - len(v))) / nf for t, v in d['top'].items()}
        cs_avg = {t: sum(v + [-10.0] * (nf - len(v))) / nf for t, v in d['cand_scores'].items()}
        top = sorted(top_avg.items(), key=lambda x: -x[1])[:8]
        out[cid] = {'cid': cid, 'vertical': d['vertical'], 'target': d.get('target', ''),
                    'top': top, 'cand_scores': cs_avg,
                    'has_prob': float(np.mean(d['has_prob'])),
                    'has_logit': float(np.mean(d['has_logit'])),
                    'none_score': float(np.mean(d['none_score']))}
    return out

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

def main():
    with open(os.path.join(ART, 'ens_oof_qa2.pkl'), 'rb') as f:
        Xc, Mc, feat_names, _ = pickle.load(f)
    with open(os.path.join(ART, 'oof_full_results.pkl'), 'rb') as f:
        res = pickle.load(f)
    THR = res['thr']
    print('OOF macro', res['macro'], 'thresholds', THR, flush=True)
    Xc = Xc.fillna(0.0)

    testloc = pickle.load(open(os.path.join(ART, 'local_v11_test.pkl'), 'rb'))
    test_dialogs = testloc['dialogs']
    test_probs = testloc['probs']
    test_local = {str(cid): (vert, target, [(t, float(val), float(test_probs[idx])) for t, val, idx in entries])
                  for cid, vert, target, entries in test_dialogs}

    tedf = pd.read_csv(os.path.join(DATA, 'test.csv'), dtype={'chat_id': str}, keep_default_na=False)
    raw_test = {}
    for r in tedf.itertuples(index=False):
        msgs = json.loads(r.payload)
        b = ' || '.join(str(m.get('text', '') or '').replace('\n', ' ') for m in msgs if not m.get('side', False))
        s = ' || '.join(str(m.get('text', '') or '').replace('\n', ' ') for m in msgs if m.get('side', False))
        raw_test[str(r.chat_id)] = (b, s)

    qa_test = {}
    for model in ['roberta', 'bert']:
        qa_test[model] = aggregate_test_qa(model, tedf)
        print('aggregated test QA', model, len(qa_test[model]), flush=True)

    test_cids = [str(c) for c in tedf.chat_id]
    Xt, Mt, _ = MF.build_rows(test_local, qa_test, raw_test, test_cids)
    Xt = Xt[feat_names].fillna(0.0)

    models = {}
    for vert in VERTICALS:
        idc = np.where(Mc.vertical.values == vert)[0]
        X = Xc.iloc[idc][feat_names].values.astype(np.float32)
        y = Mc.y.values[idc]
        mm = {}
        for kind in ['cat', 'hgb', 'lr']:
            if kind == 'lr':
                sc = StandardScaler()
                m = make_model(kind)
                m.fit(sc.fit_transform(X), y)
                mm[kind] = (m, sc)
            else:
                m = make_model(kind)
                m.fit(X, y)
                mm[kind] = m
        models[vert] = mm
        print('fitted final meta', vert, flush=True)

    all_pred = {}
    for vert in VERTICALS:
        idt = np.where(Mt.vertical.values == vert)[0]
        if len(idt) == 0:
            continue
        Xt2 = Xt.iloc[idt][feat_names].values.astype(np.float32)
        ps = {}
        for kind in ['cat', 'hgb', 'lr']:
            if kind == 'lr':
                m, sc = models[vert][kind]
                ps[kind] = m.predict_proba(sc.transform(Xt2))[:, 1]
            else:
                ps[kind] = models[vert][kind].predict_proba(Xt2)[:, 1]
        p = 0.4 * ps['cat'] + 0.3 * ps['hgb'] + 0.3 * ps['lr']
        tmp = Mt.iloc[idt][['cid', 'cand']].copy()
        tmp['p'] = p
        best = tmp.sort_values(['cid', 'p'], ascending=[True, False]).groupby('cid', as_index=False).first()
        for r in best.itertuples(index=False):
            all_pred[str(r.cid)] = r.cand if r.p >= THR[vert] else 'NONE'

    rows = [{'chat_id': cid, 'target_price': all_pred.get(cid, 'NONE')} for cid in tedf.chat_id.astype(str)]
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, 'answer.csv'), index=False)

    bad = 0
    nonnone = 0
    for r in tedf.itertuples(index=False):
        tp = all_pred.get(str(r.chat_id), 'NONE')
        if tp == 'NONE':
            continue
        nonnone += 1
        buyer = ' || '.join(str(m.get('text', '') or '') for m in json.loads(r.payload) if not m.get('side', False))
        if tp not in buyer:
            bad += 1
    print('rows', len(out), 'unique', out.chat_id.nunique(), 'nonNONE', nonnone, 'not_buyer', bad)
    with open(os.path.join(ART, 'final_oof_models.pkl'), 'wb') as f:
        pickle.dump({'models': models, 'thr': THR, 'feature_names': feat_names}, f, protocol=4)
    print('Saved answer.csv')

if __name__ == '__main__':
    main()

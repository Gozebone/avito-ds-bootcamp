import argparse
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
THR12 = {'Goods': 0.65, 'Realty': 0.86, 'Services': 0.59, 'Transport': 0.72}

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

def aggregate_test_qa(model):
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
    for cid, d in per.items():
        top_avg = {t: sum(v + [-10.0] * (5 - len(v))) / 5 for t, v in d['top'].items()}
        cs_avg = {t: sum(v + [-10.0] * (5 - len(v))) / 5 for t, v in d['cand_scores'].items()}
        out[cid] = {'cid': cid, 'vertical': d['vertical'], 'target': d.get('target', ''),
                    'top': sorted(top_avg.items(), key=lambda x: -x[1])[:8],
                    'cand_scores': cs_avg,
                    'has_prob': float(np.mean(d['has_prob'])),
                    'has_logit': float(np.mean(d['has_logit'])),
                    'none_score': float(np.mean(d['none_score']))}
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--final-models', default=os.path.join(ART, 'final_oof_models.pkl'))
    ap.add_argument('--output', default=os.path.join(ART, 'model_probs_val_test.pkl'))
    args = ap.parse_args()
    with open(os.path.join(ART, 'ens_tables_4qa.pkl'), 'rb') as f:
        Xc, Mc, Xv, Mv, Xt, Mt, feats, _ = pickle.load(f)
    Mv = Mv.copy()
    Mt = Mt.copy()
    for vert in VERTICALS:
        idc = np.where(Mc.vertical.values == vert)[0]
        X = Xc.iloc[idc][feats].values.astype(np.float32)
        y = Mc.y.values[idc]
        idv = np.where(Mv.vertical.values == vert)[0]
        Xv2 = Xv.iloc[idv][feats].values.astype(np.float32)
        idt = np.where(Mt.vertical.values == vert)[0]
        Xt2 = Xt.iloc[idt][feats].values.astype(np.float32)
        pv = {}
        pt = {}
        for kind in ['cat', 'hgb', 'lr']:
            if kind == 'lr':
                sc = StandardScaler()
                m = make_model(kind)
                m.fit(sc.fit_transform(X), y)
                pv[kind] = m.predict_proba(sc.transform(Xv2))[:, 1]
                pt[kind] = m.predict_proba(sc.transform(Xt2))[:, 1]
            else:
                m = make_model(kind)
                m.fit(X, y)
                pv[kind] = m.predict_proba(Xv2)[:, 1]
                pt[kind] = m.predict_proba(Xt2)[:, 1]
        Mv.loc[idv, 'p12'] = 0.4 * pv['cat'] + 0.3 * pv['hgb'] + 0.3 * pv['lr']
        Mt.loc[idt, 'p12'] = 0.4 * pt['cat'] + 0.3 * pt['hgb'] + 0.3 * pt['lr']
        print('v12', vert, 'done', flush=True)
    with open(os.path.join(ART, 'ens_oof_qa2.pkl'), 'rb') as f:
        Xo, Mo, foo, _ = pickle.load(f)
    with open(os.path.join(ART, 'oof_full_results.pkl'), 'rb') as f:
        res = pickle.load(f)
    Mo = Mo.copy()
    Mo['p_final'] = res['oof_prob']
    comb = pd.read_csv(os.path.join(DATA, 'combined_v2_val_folds.csv'), dtype={'chat_id': str}, keep_default_na=False)
    srcmap = dict(zip(comb.chat_id.astype(str), comb.source))
    Mo['source'] = Mo.cid.astype(str).map(srcmap)
    Mv_fin = Mo[Mo.source == 'val'][['cid', 'vertical', 'target', 'cand', 'p_final']].reset_index(drop=True)
    with open(args.final_models, 'rb') as f:
        fm = pickle.load(f)
    models = fm['models']
    THR = fm['thr']
    feats_final = fm['feature_names']
    with open(os.path.join(ART, 'local_v11_test.pkl'), 'rb') as f:
        tl = pickle.load(f)
    test_local = {}
    for cid, vert, target, entries in tl['dialogs']:
        test_local[str(cid)] = (vert, target, [(t, float(val), float(tl['probs'][idx])) for t, val, idx in entries])
    tedf = pd.read_csv(os.path.join(DATA, 'test.csv'), dtype={'chat_id': str}, keep_default_na=False)
    raw_test = {}
    for r in tedf.itertuples(index=False):
        msgs = json.loads(r.payload)
        b = ' || '.join(str(m.get('text', '') or '').replace('\n', ' ') for m in msgs if not m.get('side', False))
        s = ' || '.join(str(m.get('text', '') or '').replace('\n', ' ') for m in msgs if m.get('side', False))
        raw_test[str(r.chat_id)] = (b, s)
    qa_test = {m: aggregate_test_qa(m) for m in ['roberta', 'bert']}
    Xt_oof, Mt_oof, _ = MF.build_rows(test_local, qa_test, raw_test, [str(c) for c in tedf.chat_id])
    Xt_oof = Xt_oof[feats_final].fillna(0.0)
    Mt_oof['p_final'] = np.nan
    for vert in VERTICALS:
        idt = np.where(Mt_oof.vertical.values == vert)[0]
        X2 = Xt_oof.iloc[idt][feats_final].values.astype(np.float32)
        ps = {}
        for kind in ['cat', 'hgb', 'lr']:
            if kind == 'lr':
                m, sc = models[vert][kind]
                ps[kind] = m.predict_proba(sc.transform(X2))[:, 1]
            else:
                ps[kind] = models[vert][kind].predict_proba(X2)[:, 1]
        Mt_oof.loc[idt, 'p_final'] = 0.4 * ps['cat'] + 0.3 * ps['hgb'] + 0.3 * ps['lr']
        print('final test', vert, 'done', flush=True)
    Mv12 = Mv[['cid', 'vertical', 'target', 'cand', 'p12']].reset_index(drop=True)
    Mt12 = Mt[['cid', 'vertical', 'target', 'cand', 'p12']].reset_index(drop=True)
    Mt_oof = Mt_oof[['cid', 'vertical', 'target', 'cand', 'p_final']].reset_index(drop=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'wb') as f:
        pickle.dump({'Mv12': Mv12, 'Mv_final': Mv_fin, 'Mt12': Mt12, 'Mt_final': Mt_oof,
                     'THR12': THR12, 'THR_final': THR}, f, protocol=4)
    print('saved', args.output, len(Mv12), len(Mv_fin), len(Mt12), len(Mt_oof), flush=True)

if __name__ == '__main__':
    main()

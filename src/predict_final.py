import os
import pickle
import sys
import warnings

warnings.filterwarnings('ignore')
import numpy as np
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ART = os.path.join(ROOT, 'artifacts')
VERTICALS = ['Goods', 'Realty', 'Services', 'Transport']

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
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ART, 'final_oof_models.pkl')
    with open(os.path.join(ART, 'ens_oof_qa2.pkl'), 'rb') as f:
        Xc, Mc, feat_names, _ = pickle.load(f)
    with open(os.path.join(ART, 'oof_full_results.pkl'), 'rb') as f:
        res = pickle.load(f)
    THR = res['thr']
    print('OOF macro', res['macro'], 'thresholds', THR, flush=True)
    Xc = Xc.fillna(0.0)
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
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'wb') as f:
        pickle.dump({'models': models, 'thr': THR, 'feature_names': feat_names}, f, protocol=4)
    print('Saved', out_path)

if __name__ == '__main__':
    main()

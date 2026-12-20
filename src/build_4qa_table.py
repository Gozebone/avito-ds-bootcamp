import argparse
import json
import os
import pickle
import sys
import time
import warnings

warnings.filterwarnings('ignore')
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import meta_features as MF

DATA = os.path.join(ROOT, 'data')
ART = os.path.join(ROOT, 'artifacts')
EXCLUDED = {'pos_ratio', 'pos_from_end', 'is_last_num_mention', 'num_mentions_after'}

def raw_maps(df):
    out = {}
    for r in df.itertuples(index=False):
        msgs = json.loads(r.payload)
        b = ' || '.join(str(m.get('text', '') or '').replace('\n', ' ') for m in msgs if not m.get('side', False))
        s = ' || '.join(str(m.get('text', '') or '').replace('\n', ' ') for m in msgs if m.get('side', False))
        out[str(r.chat_id)] = (b, s)
    return out

def load_qa(split):
    files = {
        'rob1': f'qa_win_roberta_ep1_{split}.pkl',
        'rob2': f'qa_win_roberta_{split}.pkl',
        'bert1': f'qa_win_bert_ep1_{split}.pkl',
        'bert2': f'qa_win_bert_{split}.pkl',
    }
    out = {}
    for k, name in files.items():
        with open(os.path.join(ART, name), 'rb') as f:
            recs = pickle.load(f)
        out[k] = {str(r['cid']): r for r in recs}
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', default=os.path.join(ART, 'ens_tables_4qa.pkl'))
    args = ap.parse_args()
    t0 = time.time()
    trdf = pd.read_csv(os.path.join(DATA, 'train_clean_v2.csv'), dtype={'chat_id': str}, keep_default_na=False)
    vadf = pd.read_csv(os.path.join(DATA, 'val.csv'), dtype={'chat_id': str}, keep_default_na=False)
    tedf = pd.read_csv(os.path.join(DATA, 'test.csv'), dtype={'chat_id': str}, keep_default_na=False)
    calib_ids = set(pd.read_csv(os.path.join(HERE, 'calib_ids_v2.csv'), dtype={'chat_id': str}, keep_default_na=False).chat_id.astype(str).tolist())
    with open(os.path.join(ART, 'local_v11_oof.pkl'), 'rb') as f:
        local = pickle.load(f)
    with open(os.path.join(ART, 'local_v11_test.pkl'), 'rb') as f:
        testloc = pickle.load(f)
    train_probs = local['probs'][:local['offset']]
    val_probs = local['probs'][local['offset']:]
    train_local = {}
    for d in local['per_dialog'][:len(trdf)]:
        cid, vert, target, entries = d
        train_local[str(cid)] = (vert, str(target), [(t, float(val), float(train_probs[idx])) for t, val, idx in entries])
    val_local = {}
    for d in local['val_dialogs']:
        cid, vert, target, entries = d
        val_local[str(cid)] = (vert, str(target), [(t, float(val), float(val_probs[idx])) for t, val, idx in entries])
    test_local = {}
    for d in testloc['dialogs']:
        cid, vert, target, entries = d
        test_local[str(cid)] = (vert, str(target), [(t, float(val), float(testloc['probs'][idx])) for t, val, idx in entries])
    raw_train = raw_maps(trdf)
    raw_val = raw_maps(vadf)
    raw_test = raw_maps(tedf)
    qa_calib = load_qa('calib')
    qa_val = load_qa('val')
    qa_test = load_qa('test')
    calib_cids = [str(c) for c in trdf.chat_id if str(c) in calib_ids]
    val_cids = [str(c) for c in vadf.chat_id]
    test_cids = [str(c) for c in tedf.chat_id]
    print('building 4qa tables...', flush=True)
    Xc, Mc, feat_names = MF.build_rows(train_local, qa_calib, raw_train, calib_cids)
    Xv, Mv, _ = MF.build_rows(val_local, qa_val, raw_val, val_cids)
    Xt, Mt, _ = MF.build_rows(test_local, qa_test, raw_test, test_cids)
    feat_names = [c for c in feat_names if c not in EXCLUDED]
    Xc = Xc[feat_names]
    Xv = Xv[feat_names]
    Xt = Xt[feat_names]
    Mc['y'] = ((Mc.cand.values == Mc.target.values) & (Mc.target.values != 'NONE')).astype(int)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'wb') as f:
        pickle.dump((Xc, Mc, Xv, Mv, Xt, Mt, feat_names, None), f, protocol=4)
    print('saved', args.output, len(Mc), len(Mv), len(Mt), len(feat_names), 'time', round(time.time() - t0, 1), flush=True)

if __name__ == '__main__':
    main()

import argparse
import importlib.util
import json
import os
import pickle
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_hybrid():
    path = os.path.join(os.path.dirname(__file__), 'hybrid.py')
    spec = importlib.util.spec_from_file_location('hybrid', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default=os.path.join(ROOT, 'data'))
    ap.add_argument('--output', default=os.path.join(ROOT, 'data', 'neural_data_refined_clean_v2.pkl'))
    args = ap.parse_args()
    h = load_hybrid()
    out = {}
    for split in ['train', 'val', 'test']:
        t0 = time.time()
        fname = 'train_clean_v2.csv' if split == 'train' else f'{split}.csv'
        df = pd.read_csv(os.path.join(args.data_dir, fname), dtype={'chat_id': str}, keep_default_na=False)
        texts, ys, verts, dialogs = [], [], [], []
        for row in df.itertuples(index=False):
            payload = row.payload
            msgs = json.loads(payload)
            cands = h.extract_candidates(row.chat_id, row.vertical, payload)
            target = '' if split == 'test' else str(row.target).strip()
            entries = []
            for c in cands:
                parts = []
                for j in range(max(0, c.msg_idx - 2), min(len(msgs), c.msg_idx + 3)):
                    m = msgs[j]
                    role = 'Покупатель' if not m.get('side', False) else 'Продавец'
                    txt = str(m.get('text', '') or '').replace('\n', ' ')
                    lim = 700 if j == c.msg_idx else 180
                    parts.append(f'{role}: {txt[:lim]}')
                text = f'Раздел: {row.vertical}. Цена-кандидат: {c.text}. ' + ' '.join(parts)
                idx = len(texts)
                texts.append(text)
                ys.append(1 if (split != 'test' and target and target != 'NONE' and c.text == target) else 0)
                verts.append(row.vertical)
                entries.append((c.text, float(c.value), idx))
            dialogs.append((row.chat_id, row.vertical, target, entries, [m.get('side', False) for m in msgs]))
        out[split] = {'texts': texts, 'y': ys, 'verts': verts, 'dialogs': dialogs}
        print(split, 'dialogs', len(df), 'candidates', len(texts), 'time', round(time.time() - t0, 1))
    with open(args.output, 'wb') as f:
        pickle.dump(out, f, protocol=4)
    print('Saved', args.output)

if __name__ == '__main__':
    main()

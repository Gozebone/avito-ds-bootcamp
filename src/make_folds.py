import argparse
import hashlib
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default=os.path.join(ROOT, 'data'))
    ap.add_argument('--output', default=os.path.join(ROOT, 'data', 'combined_v2_val_folds.csv'))
    args = ap.parse_args()
    tr = pd.read_csv(os.path.join(args.data_dir, 'train_clean_v2.csv'), dtype={'chat_id': str}, keep_default_na=False)
    tr['source'] = 'train_v2'
    va = pd.read_csv(os.path.join(args.data_dir, 'val.csv'), dtype={'chat_id': str}, keep_default_na=False)
    va['source'] = 'val'
    comb = pd.concat([tr, va], ignore_index=True)
    comb['fold'] = comb.chat_id.map(lambda s: int(hashlib.md5(str(s).encode()).hexdigest()[:8], 16) % 5)
    comb.to_csv(args.output, index=False)
    print('Wrote', args.output, 'rows', len(comb))
    print(comb.groupby(['fold', 'vertical']).size().to_string())

if __name__ == '__main__':
    main()

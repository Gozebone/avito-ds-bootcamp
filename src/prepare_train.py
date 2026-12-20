import argparse
import json
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', default=os.path.join(ROOT, 'data', 'train.csv'))
    ap.add_argument('--output', default=os.path.join(ROOT, 'data', 'train_clean_v2.csv'))
    ap.add_argument('--edits', default=os.path.join(os.path.dirname(__file__), 'train_clean_v2_edits.json'))
    args = ap.parse_args()

    df = pd.read_csv(args.input, dtype={'chat_id': str}, keep_default_na=False)
    with open(args.edits, encoding='utf-8') as f:
        edits = json.load(f)
    dropped = set(edits['dropped_chat_ids'])
    relabel = edits['relabel']
    swap = set(edits['swap_sides'])

    chosen = {}
    for idx, r in enumerate(df.itertuples(index=False)):
        cid = str(r.chat_id)
        if cid not in chosen:
            chosen[cid] = (idx, r)
        else:
            pi, pr = chosen[cid]
            if str(pr.target).strip() == 'NONE' and str(r.target).strip() != 'NONE':
                chosen[cid] = (idx, r)

    keep_indices = sorted(idx for cid, (idx, r) in chosen.items() if cid not in dropped)
    out = df.loc[keep_indices].copy().reset_index(drop=True)

    for cid, new_target in relabel.items():
        mask = out.chat_id.astype(str) == cid
        if not mask.any():
            raise KeyError(cid)
        out.loc[mask, 'target'] = new_target

    for cid in swap:
        mask = out.chat_id.astype(str) == cid
        if not mask.any():
            raise KeyError(cid)
        msgs = json.loads(out.loc[mask, 'payload'].iloc[0])
        for m in msgs:
            m['side'] = not bool(m.get('side', False))
        out.loc[mask, 'payload'] = json.dumps(msgs, ensure_ascii=False)

    out.to_csv(args.output, index=False)
    print(f'Wrote {args.output}: {len(out)} rows '
          f'({len(dropped)} dropped chat_ids, {len(relabel)} relabels, {len(swap)} side swaps)')

if __name__ == '__main__':
    main()

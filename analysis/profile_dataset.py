"""Read-only profiling of the supplied competition files."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'ssu-data-science-amazon-top-k-recommendation'
OUT = Path(__file__).resolve().parent


def distribution(values):
    s = pd.Series(values)
    return {str(k): float(v) for k, v in s.describe(percentiles=[.1, .25, .5, .75, .9, .95, .99]).items()}


def empty(value):
    return value is None or value == '' or value == [] or value == {}


def main():
    train = pd.read_csv(DATA / 'train.csv')
    test = pd.read_csv(DATA / 'test.csv')
    sample = pd.read_csv(DATA / 'sample_submission.csv')
    uc = train.groupby('user_id').size()
    ic = train.groupby('item_id').size()
    pairs = pd.MultiIndex.from_frame(train[['user_id', 'item_id']])
    times = pd.to_datetime(train.timestamp, unit='ms', utc=True)
    report = {
        'train_rows': len(train), 'users': len(uc), 'items': len(ic),
        'train_columns': train.columns.tolist(), 'nulls': train.isna().sum().to_dict(),
        'duplicate_rows': int(train.duplicated().sum()),
        'duplicate_pairs': int(pairs.duplicated().sum()),
        'user_id_range': [int(uc.index.min()), int(uc.index.max())],
        'item_id_range': [int(ic.index.min()), int(ic.index.max())],
        'density': len(pairs.unique()) / (len(uc) * len(ic)),
        'user_interactions': distribution(uc), 'item_interactions': distribution(ic),
        'users_at_most_10': int((uc <= 10).sum()),
        'items_at_most_10': int((ic <= 10).sum()),
        'items_at_most_20': int((ic <= 20).sum()),
        'top_1pct_items_interaction_share': float(ic.nlargest(int(np.ceil(len(ic)*.01))).sum()/len(train)),
        'top_20_items_interaction_share': float(ic.nlargest(20).sum()/len(train)),
        'rating_counts': train.rating.value_counts().sort_index().to_dict(),
        'time_range_utc': [str(times.min()), str(times.max())],
        'year_counts': times.dt.year.value_counts().sort_index().to_dict(),
        'test_rows': len(test), 'test_unique_users': int(test.user_id.nunique()),
        'test_users_missing_train': len(set(test.user_id)-set(uc.index)),
        'sample_rows': len(sample), 'sample_columns': sample.columns.tolist(),
        'sample_test_order_match': bool(sample.user_id.equals(test.user_id)),
        'sample_list_lengths': sample.item_id.str.split().str.len().value_counts().to_dict(),
    }
    print('CSV profiling completed', flush=True)
    with (DATA / 'item_meta.jsonl').open(encoding='utf-8') as f:
        meta = [json.loads(line) for line in f]
    fields = sorted(set().union(*(m.keys() for m in meta)))
    categories = Counter()
    depth1 = Counter()
    leaf = Counter()
    for m in meta:
        cats = m.get('categories') or []
        categories.update(cats)
        if len(cats)>1:
            depth1[cats[1]] += 1
        if cats:
            leaf[cats[-1]] += 1
    prices = pd.to_numeric(pd.Series([m.get('price') for m in meta]), errors='coerce')
    mids = [m['item_id'] for m in meta]
    report['metadata'] = {
        'rows': len(meta), 'unique_ids': len(set(mids)),
        'missing_train_items': len(set(ic.index)-set(mids)),
        'nonempty_counts': {key: sum(not empty(m.get(key)) for m in meta) for key in fields},
        'main_categories': Counter(m.get('main_category') for m in meta),
        'category_depth1_top': depth1.most_common(15),
        'leaf_categories_top': leaf.most_common(15),
        'unique_leaf_categories': len(leaf),
        'unique_stores': len({m.get('store') for m in meta if m.get('store')}),
        'numeric_price_count': int(prices.notna().sum()),
        'price_distribution': distribution(prices.dropna()),
        'images_with_any_url': sum(any(x.get('hi_res') or x.get('large') or x.get('thumb') for x in m.get('images', [])) for m in meta),
    }
    print('Metadata profiling completed', flush=True)
    review_pairs = []
    nonempty = Counter()
    verified = Counter()
    text_lengths = []
    helpful = []
    with (DATA / 'train_reviews.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            review_pairs.append((r['user_id'], r['item_id']))
            nonempty.update(k for k,v in r.items() if not empty(v))
            verified[str(r.get('verified_purchase'))] += 1
            text_lengths.append(len(r.get('text') or ''))
            helpful.append(r.get('helpful_vote') or 0)
    rp = pd.MultiIndex.from_tuples(review_pairs, names=['user_id','item_id'])
    n = min(len(rp),len(pairs))
    report['reviews'] = {
        'rows':len(rp), 'duplicate_pairs': int(rp.duplicated().sum()),
        'same_row_pair_matches':int(np.sum(rp[:n] == pairs[:n])),
        'review_pairs_not_train':len(rp.difference(pairs)),
        'train_pairs_without_review':len(pairs.difference(rp)),
        'nonempty_counts':dict(nonempty), 'verified_purchase_counts':dict(verified),
        'text_characters':distribution(text_lengths),
        'helpful_vote':distribution(helpful),
        'first_train_pair':[int(train.iloc[0].user_id),int(train.iloc[0].item_id)],
        'first_review_pair':list(review_pairs[0]),
    }
    output = OUT / 'dataset_profile.json'
    output.write_text(json.dumps(report, indent=2, ensure_ascii=True),encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()

"""Train-only transforms and auditable, text-group-disjoint splits."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

NUMERIC = ['area', 'bedrooms', 'toilets', 'floors', 'street_frontage', 'road_width']
CATEGORICAL = ['property_type', 'district', 'ward', 'legal', 'interior', 'house_direction', 'balcony']
# No ID, target-derived flags, redundant house_type, or crawl metadata in X.


def read_data(root):
    root = Path(root)
    candidates = list(root.glob('Hanoi_Clean_Tabular*.csv'))
    if len(candidates) != 1:
        raise ValueError('Expected exactly one Hanoi_Clean_Tabular*.csv')
    d = pd.read_csv(candidates[0], dtype={'id': str})
    if d.id.duplicated().any():
        raise ValueError('Duplicate tabular IDs')
    text = pd.read_csv(root / 'Hanoi_Clean_Text.csv', dtype={'id': str})
    if text.id.duplicated().any() or set(d.id) != set(text.id):
        raise ValueError('Text and tabular IDs must match one-to-one')
    t = text.set_index('id').loc[d.id]
    groups = t.text_ablation_raw.fillna('').map(lambda s: hashlib.sha256(' '.join(s.lower().split()).encode()).hexdigest())
    # Missing text must not join unrelated records into one group.
    d['group'] = [g if str(s).strip() else 'id:' + i for g, s, i in zip(groups, t.text_ablation_raw.fillna(''), d.id)]
    audit = {'raw_rows': len(d), 'text_rows': len(text), 'audit_rows': len(pd.read_csv(root / 'leakage_audit.csv')),
             'missing_full_csv': not (root / 'Hanoi_Clean_Full.csv').exists(),
             'numeric_and_price_area_text_identical_fraction': float((t.text_ablation_numeric == t.text_ablation_price_area).mean()),
             'condo_nonzero_floors': int(((d.property_type == 'condo') & (d.floors != 0)).sum()),
             'near_duplicate_rows': int(d.is_near_dup.astype(str).str.lower().eq('true').sum()),
             'precleaned_input_warning': 'Original raw numeric fields unavailable; prior full-data imputation cannot be undone.',
             'masking_warning': 'Masked text is not certified leakage-free; manual audit still required. KAN does not consume text.'}
    valid = np.isfinite(d.price_vnd) & (d.price_vnd > 0) & np.isfinite(d.area) & (d.area > 0)
    audit['invalid_rows'] = int((~valid).sum())
    near = d.is_near_dup.astype(str).str.lower().eq('true')
    d = d.loc[valid & ~near].copy().reset_index(drop=True)
    audit['log_price_max_difference'] = float(np.max(np.abs(np.log(d.price_vnd) - d.log_price)))
    d['log_price'] = np.log(d.price_vnd)
    # Follow the supplied preprocessing specification for apartment floors.
    d.loc[d.property_type == 'condo', ['floors', 'street_frontage', 'road_width']] = 0.
    audit['retained_rows'] = len(d)
    audit['exact_text_duplicate_rows_retained_in_same_split'] = int(d.group.duplicated().sum())
    return d, audit


def split_data(d, mode='random', seed=42, holdout='central'):
    rng = np.random.default_rng(seed)
    groups = d.groupby('group', sort=True).agg(property_type=('property_type', 'first'),
                                              week=('crawl_week', 'max'))
    labels = {}
    if mode == 'random':
        for _, sub in groups.groupby('property_type'):
            keys = rng.permutation(sub.index.to_numpy())
            a, b = int(.8 * len(keys)), int(.9 * len(keys))
            labels.update({k: 'train' if i < a else 'val' if i < b else 'test' for i, k in enumerate(keys)})
    elif mode == 'temporal':
        # Week only is valid for this supplied single-year dataset.
        weeks = sorted(d.crawl_week.unique())
        if len(weeks) < 3:
            raise ValueError('Temporal split needs at least 3 weeks')
        # Groups crossing cutoffs go entirely into their latest period.
        labels = {g: 'test' if r.week == weeks[-1] else 'val' if r.week == weeks[-2] else 'train'
                  for g, r in groups.iterrows()}
    elif mode == 'geographic':
        test_groups = set(d.loc[d.geo_group == holdout, 'group'])
        rest = rng.permutation([g for g in groups.index if g not in test_groups])
        n = max(1, int(len(rest) / 9))
        labels = {g: 'val' if i < n else 'train' for i, g in enumerate(rest)}
        labels.update({g: 'test' for g in test_groups})
    else:
        raise ValueError(mode)
    result = d.group.map(labels).to_numpy()
    for name in ['train', 'val', 'test']:
        if not (result == name).any():
            raise ValueError(f'Empty {name} split')
    # Temporal crossing groups are excluded from earlier periods rather than
    # assigning old rows to future evaluation dates.
    if mode == 'temporal':
        weeks = sorted(d.crawl_week.unique())
        result[(result == 'test') & (d.crawl_week.to_numpy() != weeks[-1])] = 'excluded'
        result[(result == 'val') & (d.crawl_week.to_numpy() != weeks[-2])] = 'excluded'
    if mode == 'geographic':
        result[(result == 'test') & (d.geo_group.to_numpy() != holdout)] = 'excluded'
    return result


class Preprocessor:
    def fit(self, d):
        x = d[NUMERIC].replace([np.inf, -np.inf], np.nan)
        self.median = x.median().fillna(0).to_numpy()
        x = np.log1p(np.maximum(x.fillna(dict(zip(NUMERIC, self.median))).to_numpy(), 0))
        self.center = np.median(x, axis=0)
        self.scale = np.maximum(np.quantile(x, .75, axis=0) - np.quantile(x, .25, axis=0), .1)
        self.vocabs = [{s: i + 1 for i, s in enumerate(sorted(d[c].fillna('Không rõ').astype(str).unique()))} for c in CATEGORICAL]
        return self

    def transform(self, d):
        x = d[NUMERIC].apply(pd.to_numeric, errors='raise').to_numpy(dtype=float)
        x = np.where(np.isfinite(x), x, self.median)
        x = np.tanh((np.log1p(np.maximum(x, 0)) - self.center) / (2 * self.scale)).astype('float32')
        c = np.column_stack([d[col].fillna('Không rõ').astype(str).map(v).fillna(0).to_numpy(dtype='int64')
                             for col, v in zip(CATEGORICAL, self.vocabs)])
        return x, c

    def state(self):
        return {'numeric': NUMERIC, 'categorical': CATEGORICAL, 'median': self.median.tolist(),
                'center': self.center.tolist(), 'scale': self.scale.tolist(), 'vocabs': self.vocabs}

    @classmethod
    def restore(cls, state):
        obj = cls()
        for key in ['median', 'center', 'scale']:
            setattr(obj, key, np.array(state[key]))
        obj.vocabs = state['vocabs']
        return obj

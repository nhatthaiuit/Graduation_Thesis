"""Shared evaluation against the immutable KAN split manifests."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/'kan_hanoi'))
from data import read_data, NUMERIC, CATEGORICAL
from train import metrics

SEEDS = [42, 52, 62, 72, 82]
DATA_DIR = ROOT.parent / 'Data'
SPLITS = ('Train', 'Val', 'Test')
EXPERIMENTS = ['repository', 'random', 'temporal', 'central', 'near_central', 'new_urban', 'suburban']


def read_repository_splits(kind, usecols=None):
    frames = []
    seen = set()
    for split in SPLITS:
        path = DATA_DIR / f'Hanoi_{kind}_{split}.csv'
        frame = pd.read_csv(path, dtype={'id': str}, usecols=usecols)
        if frame.empty or frame.id.isna().any() or not frame.id.is_unique or seen.intersection(frame.id):
            raise ValueError(f'Empty split, missing ID or repeated ID in {path}')
        seen.update(frame.id)
        frames.append(frame)
    return frames


def load_experiment(name='repository'):
    if name == 'repository':
        frames = read_repository_splits('Tabular')
        text_ids = read_repository_splits('Text', usecols=['id'])
        digest = hashlib.sha256()
        for split, frame, text in zip(SPLITS, frames, text_ids):
            if set(frame.id) != set(text.id):
                raise ValueError(f'Tabular and text IDs differ in {split}')
            digest.update(frame.id.to_csv(index=False, header=False, lineterminator='\n').encode())
            digest.update(b'\0')
        return frames, {'experiment': name, 'split_sha256': digest.hexdigest(),
                        'counts': {s.lower(): len(f) for s, f in zip(SPLITS, frames)}}

    d, audit = read_data(ROOT)
    path = ROOT/'kan_hanoi/results'/name/'splits.csv'
    split = pd.read_csv(path, dtype={'id': str})
    if set(split.id) != set(d.id):
        raise ValueError('Current data IDs differ from the saved KAN experiment')
    d = d.set_index('id').loc[split.id].reset_index()
    if not np.array_equal(d.group.to_numpy(), split.group.to_numpy()):
        raise ValueError('Text grouping changed since KAN run')
    frames = [d.loc[split.split.to_numpy() == s].copy() for s in ['train', 'val', 'test']]
    groups = [set(f.group) for f in frames]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    return frames, {'experiment': name, 'split_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'counts': dict(zip(['train', 'val', 'test'], map(len, frames))), 'data_audit': audit}


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def evaluate_and_save(folder, seed, train, val, test, val_pred, pred, extra=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pred = np.asarray(pred, dtype='float64')
    val_pred = np.asarray(val_pred, dtype='float64')
    if not np.isfinite(pred).all() or not np.isfinite(val_pred).all():
        raise ValueError('Non-finite model predictions')
    row = {'seed': seed, **metrics(test.log_price.to_numpy(), pred),
           'val_rmse_log': metrics(val.log_price.to_numpy(), val_pred)['rmse_log'], **(extra or {})}
    frame = test[['id', 'property_type', 'district', 'geo_group']].copy()
    frame['actual_log_price'] = test.log_price.to_numpy()
    frame['predicted_log_price'] = pred
    frame['actual_price_vnd'] = test.price_vnd.to_numpy()
    frame['predicted_price_vnd'] = np.exp(pred)
    frame.to_csv(folder/f'predictions_seed_{seed}.csv', index=False)
    thresholds = train.groupby('property_type').price_vnd.apply(lambda v: v.quantile(.75)+3*(v.quantile(.75)-v.quantile(.25)))
    frame['price_segment'] = np.where(frame.actual_price_vnd > frame.property_type.map(thresholds), 'luxury', 'non_luxury')
    segments = []
    for col in ['property_type', 'district', 'geo_group', 'price_segment']:
        for label, sub in frame.groupby(col):
            segments.append({'seed': seed, 'dimension': col, 'segment': label, 'n': len(sub),
                             **metrics(sub.actual_log_price.to_numpy(), sub.predicted_log_price.to_numpy())})
    pd.DataFrame(segments).to_csv(folder/f'segments_seed_{seed}.csv', index=False)
    save_json(folder/f'metrics_seed_{seed}.json', row)
    return row


def summarize(folder, rows):
    folder = Path(folder)
    frame = pd.DataFrame(rows)
    frame.to_csv(folder/'metrics_by_seed.csv', index=False)
    names = ['rmse_log', 'mae_log', 'r2_log', 'rmse_vnd', 'mae_vnd', 'r2_vnd', 'mdape_pct', 'val_rmse_log']
    frame[names].agg(['mean', 'std']).T.to_csv(folder/'metrics_summary.csv')
    chosen = min(rows, key=lambda r: (r['val_rmse_log'], r['seed']))
    save_json(folder/'selected_model.json', {'seed': chosen['seed'], 'selection': 'lowest validation RMSE_log; test never used'})

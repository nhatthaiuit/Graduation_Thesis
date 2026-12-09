"""Matched H1 ablation. Run from the thesis workspace with the project's Python."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from train_multimodal import OUTPUT, ROOT, neural
from common import load_experiment, evaluate_and_save, summarize, save_json, metrics

source = OUTPUT / 'random' / 'kan_phobert_full'
folder = ROOT / 'thesis_pipeline/results/h1_matched/random'
folder.mkdir(parents=True, exist_ok=True)
config = json.loads((source / 'run_config.json').read_text(encoding='utf-8'))
frames, manifest = load_experiment('random')
assert manifest['split_sha256'] == config['split_sha256']
width = torch.load(source / 'model_seed_42.pt', map_location='cpu', weights_only=True)['text_width']
vectors = [np.zeros((len(frame), width), dtype=np.float32) for frame in frames]
save_json(folder / 'run_config.json', {**config, 'text_input': 'constant zero vector for every listing', 'reference': source.name})
torch.set_num_threads(4)
rows, comparisons = [], []
for seed in config['seeds']:
    metric_file = folder / f'metrics_seed_{seed}.json'
    if not metric_file.exists():
        val, pred, details = neural(frames, vectors, 'kan_phobert', seed, SimpleNamespace(**config), folder)
        evaluate_and_save(folder, seed, *frames, val, pred, details)
    row = json.loads(metric_file.read_text(encoding='utf-8'))
    comparison = {'seed': seed}
    for name, directory in [('without_text', folder), ('with_text', source)]:
        data = pd.read_csv(directory / f'predictions_seed_{seed}.csv', dtype={'id': str})
        assert data.id.tolist() == frames[2].id.tolist()
        np.testing.assert_allclose(data.actual_log_price, frames[2].log_price, rtol=0, atol=1e-10)
        values = metrics(data.actual_log_price.to_numpy(), data.predicted_log_price.to_numpy())
        saved = json.loads((directory / f'metrics_seed_{seed}.json').read_text(encoding='utf-8'))
        for key, value in values.items():
            np.testing.assert_allclose(saved[key], value, rtol=1e-10, atol=1e-10)
            comparison[f'{key}_{name}'] = value
    rows.append(row)
    comparisons.append(comparison)
    print(seed, row['rmse_log'], comparison['rmse_log_with_text'], flush=True)
summarize(folder, rows)
table = pd.DataFrame(comparisons)
table.to_csv(folder / 'paired_metrics.csv', index=False)
print(table.drop(columns='seed').mean().to_string())

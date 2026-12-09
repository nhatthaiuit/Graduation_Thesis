"""Supplementary frozen fusion comparison. Default mode is preflight only."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn

import train_multimodal as fusion
from common import evaluate_and_save, load_experiment, save_json


def count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class MatchedMLP(fusion.TextRegressor):
    def __init__(self, text_width, config):
        super().__init__(text_width, config)
        target = count(self)
        input_width = config['n_numeric'] + sum(e.embedding_dim for e in self.tabular.embeddings)
        output_width = config['hidden'][-1]
        other = target - count(self.tabular.layers)
        per_hidden = input_width + 1 + output_width
        width = max(1, round((target - other - output_width) / per_hidden))
        self.tabular.layers = nn.ModuleList([
            nn.Linear(input_width, width), nn.Linear(width, output_width), nn.Identity()
        ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-approved', action='store_true')
    args = parser.parse_args()
    reference = fusion.OUTPUT / 'random' / 'kan_phobert_full'
    config = json.loads((reference / 'run_config.json').read_text(encoding='utf-8'))
    cache = fusion.ROOT / 'thesis_pipeline/results/embeddings/ov_gpu_96_v2'
    with (cache / 'full.npz').open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == config['embedding_sha256']
    frames, manifest = load_experiment('random')
    assert manifest['split_sha256'] == config['split_sha256']
    assert config['seeds'] == [42, 52, 62, 72, 82]
    model_state = torch.load(reference / 'model_seed_42.pt', map_location='cpu', weights_only=True)
    width = model_state['text_width']
    model_config = model_state['config']
    kan = fusion.TextRegressor(width, model_config)
    kan.load_state_dict(model_state['state_dict'])
    mlp = MatchedMLP(width, model_config)
    details = {'kan_parameters': count(kan), 'mlp_parameters': count(mlp),
               'mlp_width': mlp.tabular.layers[0].out_features, 'text_width': width,
               'epochs': config['epochs'], 'patience': config['patience'],
               'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
    print(json.dumps(details))
    assert abs(count(mlp) / count(kan) - 1) < .01
    x = torch.zeros(2, model_config['n_numeric'])
    c = torch.zeros(2, len(model_config['category_sizes']), dtype=torch.long)
    assert mlp(x, c, torch.zeros(2, width)).shape == (2,)
    with np.load(cache / 'full.npz', allow_pickle=False) as artifact:
        positions = pd.Index(artifact['ids'].astype(str))
        assert positions.is_unique
        indices = [positions.get_indexer(frame.id.astype(str)) for frame in frames]
        assert all((index >= 0).all() for index in indices)
        matrix = artifact['vectors']
        vectors = [matrix[index] for index in indices]
        assert matrix.shape[1] == width and np.isfinite(matrix).all()
    for seed in config['seeds']:
        saved = pd.read_csv(reference / f'predictions_seed_{seed}.csv', dtype={'id': str})
        assert saved.id.tolist() == frames[2].id.astype(str).tolist()
    print('Cache coverage and all five reference test ID sequences verified.')
    if not args.train_approved:
        return
    folder = fusion.ROOT / 'thesis_pipeline/results/supplementary/mlp_phobert_matched_random'
    folder.mkdir(parents=True, exist_ok=False)
    save_json(folder / 'run_config.json', {**config, **details, 'family': 'mlp_phobert_matched', 'scope': 'supplementary exploratory'})
    torch.set_num_threads(4)
    paired = []
    with patch.object(fusion, 'TextRegressor', MatchedMLP):
        for seed in config['seeds']:
            val, test, training = fusion.neural(frames, vectors, 'kan_phobert', seed,
                                                SimpleNamespace(**config), folder)
            evaluate_and_save(folder, seed, *frames, val, test, training)
            a = json.loads((reference / f'metrics_seed_{seed}.json').read_text(encoding='utf-8'))
            b = json.loads((folder / f'metrics_seed_{seed}.json').read_text(encoding='utf-8'))
            metrics = ('rmse_log', 'rmse_vnd', 'mae_vnd', 'mdape_pct')
            paired.append({'seed': seed, **{f'mlp_minus_kan_{m}': b[m]-a[m] for m in metrics}})
    differences = pd.DataFrame(paired)
    differences.to_csv(folder / 'paired_differences.csv', index=False)
    differences.drop(columns='seed').agg(['mean','std']).to_csv(folder / 'paired_summary.csv')


if __name__ == '__main__':
    main()

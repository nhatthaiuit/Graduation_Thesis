"""Verify saved evaluation IDs, finite outputs and checkpoint reload parity."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from data import NUMERIC, CATEGORICAL
from predict import infer


def verify():
    base = Path(__file__).resolve().parent
    experiments = ['random', 'temporal', 'central', 'near_central', 'new_urban', 'suburban']
    checked = 0
    for name in experiments:
        folder = base/'results'/name
        splits = pd.read_csv(folder/'splits.csv', dtype={'id': str})
        group_sets = [set(splits.loc[splits.split == s, 'group']) for s in ['train', 'val', 'test']]
        assert not (group_sets[0] & group_sets[1] or group_sets[0] & group_sets[2] or group_sets[1] & group_sets[2]), name
        test_ids = set(splits.loc[splits.split == 'test', 'id'])
        runs = pd.read_csv(folder/'metrics_by_seed.csv')
        assert len(runs) == (5 if name == 'random' else 1), name
        for seed in runs.seed.astype(int):
            predictions = pd.read_csv(folder/f'predictions_seed_{seed}.csv', dtype={'id': str})
            assert set(predictions.id) == test_ids and not predictions.id.duplicated().any(), name
            values = predictions[['actual_log_price', 'predicted_log_price', 'actual_price_vnd', 'predicted_price_vnd']].to_numpy()
            assert np.isfinite(values).all() and (values[:, 2:] > 0).all(), name
            np.testing.assert_allclose(np.log(values[:, 2]), values[:, 0], atol=1e-6)
            np.testing.assert_allclose(np.log(values[:, 3]), values[:, 1], atol=1e-6)
            assert (folder/f'kan_seed_{seed}.pt').is_file(), name
            checked += 1
    folder = base/'results/random'
    choice = json.loads((folder/'selected_model.json').read_text())
    saved = pd.read_csv(folder/f"predictions_seed_{choice['seed']}.csv", dtype={'id': str}).head(40)
    source_path = next(base.parent.glob('Hanoi_Clean_Tabular*.csv'))
    raw = pd.read_csv(source_path, dtype={'id': str}).set_index('id')
    input_frame = raw.loc[saved.id].reset_index()[['id'] + NUMERIC + CATEGORICAL]
    fresh = infer(folder, input_frame)
    diff = float(np.max(np.abs(fresh.predicted_log_price.to_numpy() - saved.predicted_log_price.to_numpy())))
    assert diff < 1e-5, diff
    result = {'status': 'passed', 'experiments': len(experiments), 'checkpoints_and_test_prediction_files': checked,
              'selected_seed': choice['seed'], 'checkpoint_reload_max_abs_log_difference': diff,
              'inference_does_not_require_targets': True, 'group_disjointness': True}
    (base/'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    torch.set_num_threads(4)
    verify()

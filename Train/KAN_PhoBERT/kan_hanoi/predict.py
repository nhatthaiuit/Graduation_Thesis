"""Run inference on clean tabular features; price and log_price are not required."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from data import Preprocessor
from model import HanoiKAN
from train import predict


def infer(checkpoint_path, frame):
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.is_dir():
        selection = json.loads((checkpoint_path/'selected_model.json').read_text(encoding='utf-8'))
        checkpoint_path = checkpoint_path / selection['checkpoint']
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model = HanoiKAN(**state['config'])
    model.load_state_dict(state['state_dict'])
    pre = Preprocessor.restore(state['preprocessor'])
    frame = frame.copy()
    frame.loc[frame.property_type == 'condo', ['floors', 'street_frontage', 'road_width']] = 0.
    pred = predict(model, *pre.transform(frame), torch.device('cpu'))
    log_price = pred * state['target_std'] + state['target_mean']
    if not np.isfinite(log_price).all():
        raise ValueError('Non-finite predictions')
    out = pd.DataFrame({'predicted_log_price': log_price, 'predicted_price_vnd': np.exp(log_price)})
    if 'id' in frame:
        out.insert(0, 'id', frame.id.to_numpy())
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--input', required=True)
    p.add_argument('--output', default='kan_hanoi/predictions_new.csv')
    a = p.parse_args()
    torch.set_num_threads(4)
    result = infer(a.checkpoint, pd.read_csv(a.input, dtype={'id': str}))
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(a.output, index=False)
    print(f'Saved {len(result)} predictions to {a.output}')

"""Inference from locally generated, trusted joblib baseline artifacts."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from common import NUMERIC, CATEGORICAL


def predict_bundle(path, frame):
    path = Path(path)
    if path.is_dir():
        selection = json.loads((path/'selected_model.json').read_text(encoding='utf-8'))
        path = path/f'model_seed_{selection["seed"]}.joblib'
    bundle = joblib.load(path)
    x = frame[bundle['features']].copy()
    x.loc[x.property_type == 'condo', ['floors','street_frontage','road_width']] = 0.
    x[NUMERIC] = x[NUMERIC].replace([np.inf,-np.inf],np.nan)
    x[CATEGORICAL] = x[CATEGORICAL].fillna('Không rõ').astype(str)
    if bundle['preprocessor'] is not None:
        x = bundle['preprocessor'].transform(x)
    else:
        x[NUMERIC] = x[NUMERIC].fillna(bundle['numeric_medians'])
    pred = bundle['model'].predict(x)
    if not np.isfinite(pred).all():
        raise ValueError('Non-finite prediction')
    result = pd.DataFrame({'predicted_log_price':pred,'predicted_price_vnd':np.exp(pred)})
    if 'id' in frame:
        result.insert(0,'id',frame.id.to_numpy())
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True,help='Trusted local joblib file or completed model result directory')
    p.add_argument('--input',required=True)
    p.add_argument('--output',default='thesis_pipeline/predictions_new.csv')
    args=p.parse_args()
    result=predict_bundle(args.model,pd.read_csv(args.input,dtype={'id':str}))
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(args.output,index=False)
    print(f'Saved {len(result)} predictions')

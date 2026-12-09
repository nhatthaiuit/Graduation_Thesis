"""Verify completed text experiments against the saved split and checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
import torch
from common import ROOT, EXPERIMENTS, SEEDS, load_experiment, metrics, save_json
from data import Preprocessor
from baselines import features
from train_multimodal import TextRegressor, OUTPUT
from text_data import OUTPUT as AUDIT


def run(cache):
    torch.set_num_threads(2)
    text = pd.read_csv(AUDIT/'text_variants.csv',dtype={'id':str}).fillna('').set_index('id')
    vectors = {}
    checked = []
    for experiment in EXPERIMENTS:
        root = OUTPUT/experiment
        if not root.exists():
            continue
        (_,_,test),manifest = load_experiment(experiment)
        for folder in sorted(root.iterdir()):
            results = folder/'metrics_by_seed.csv'
            if not results.is_file():
                continue
            config = json.loads((folder/'run_config.json').read_text(encoding='utf-8'))
            if config['split_sha256'] != manifest['split_sha256']:
                raise ValueError(f'Split fingerprint differs for {folder}')
            summary = pd.read_csv(results)
            planned_seeds = config.get('seeds',SEEDS if experiment=='random' else [42])
            if set(summary.seed.astype(int)) != set(planned_seeds):
                raise ValueError(f'Unexpected seeds in {folder}')
            choice = json.loads((folder/'selected_model.json').read_text(encoding='utf-8'))
            expected = int(summary.sort_values(['val_rmse_log','seed']).iloc[0].seed)
            if choice['seed'] != expected:
                raise ValueError(f'Invalid validation-selected seed in {folder}')
            for row in summary.itertuples(index=False):
                seed = int(row.seed)
                frame = pd.read_csv(folder/f'predictions_seed_{seed}.csv',dtype={'id':str})
                if frame.id.tolist()!=test.id.tolist():
                    raise ValueError(f'Test IDs differ in {folder}')
                np.testing.assert_allclose(frame.actual_log_price,test.log_price,rtol=0,atol=1e-10)
                calculated = metrics(frame.actual_log_price.to_numpy(),frame.predicted_log_price.to_numpy())
                for name,value in calculated.items():
                    np.testing.assert_allclose(value,getattr(row,name),rtol=1e-10,atol=1e-10)
                sample = test.head(12)
                family = config.get('family',folder.name)
                if folder.name.startswith('kan_phobert_finetuned'):
                    path = folder/f'model_seed_{seed}.pt'
                    artifact = torch.load(path,map_location='cpu',weights_only=True)
                    if artifact.get('encoder')!='fine_tuned' or not artifact.get('encoder_state'):
                        raise ValueError(f'Missing fine-tuned encoder weights in {path}')
                    model = TextRegressor(artifact['text_width'],artifact['config'])
                    model.load_state_dict(artifact['state_dict'])
                    del artifact,model
                    checked.append({'experiment':experiment,'model':folder.name,'seed':seed,'metrics_verified':True,
                                    'checkpoint_loaded':True,'checkpoint_forward_verified':False})
                    continue
                if family.startswith('tfidf'):
                    bundle = joblib.load(folder/f'model_seed_{seed}.joblib')
                    x = bundle['vectorizer'].transform(text.loc[sample.id,'full'])
                    prediction = bundle['model'].predict(x)
                else:
                    variant = config['variant']
                    path = cache/f'{variant}.npz'
                    if variant not in vectors:
                        digest = hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
                        with np.load(path,allow_pickle=False) as z:
                            vectors[variant] = digest,pd.Index(z['ids']),z['vectors']
                    digest,ids,values = vectors[variant]
                    if digest != config['embedding_sha256']:
                        raise ValueError(f'Embedding fingerprint differs for {folder}')
                    indexes = ids.get_indexer(sample.id)
                    if (indexes<0).any():
                        raise ValueError('Missing test embedding')
                    x = values[indexes]
                    if family=='lightgbm_phobert':
                        bundle = joblib.load(folder/f'model_seed_{seed}.joblib')
                        raw = bundle['preprocessor'].transform(features(sample))
                        prediction = bundle['model'].predict(hstack([raw,csr_matrix(x)],format='csr'))
                    else:
                        bundle = torch.load(folder/f'model_seed_{seed}.pt',map_location='cpu',weights_only=True)
                        model = TextRegressor(bundle['text_width'],bundle['config'])
                        model.load_state_dict(bundle['state_dict'])
                        model.eval()
                        numeric,categorical = Preprocessor.restore(bundle['preprocessor']).transform(sample)
                        text_vector = (torch.from_numpy(x)-bundle['text_center'])/bundle['text_scale']
                        with torch.inference_mode():
                            values = model(torch.from_numpy(numeric),torch.from_numpy(categorical),text_vector).numpy()
                        prediction = values.astype('float64')*bundle['ystd']+bundle['ymean']
                delta = float(np.max(np.abs(prediction-frame.predicted_log_price.head(len(sample)).to_numpy())))
                if delta>1e-5:
                    raise ValueError(f'Saved prediction mismatch {folder} {seed}: {delta}')
                checked.append({'experiment':experiment,'model':folder.name,'seed':seed,'metrics_verified':True,
                                'checkpoint_forward_verified':True,'max_log_delta':delta})
        print(experiment,len(checked),'verified runs so far',flush=True)
    save_json(ROOT/'thesis_pipeline/report/text_verification.json',{'verified_runs':checked})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,default=Path('thesis_pipeline/results/embeddings/ov_gpu_96_v2'))
    run(parser.parse_args().cache)

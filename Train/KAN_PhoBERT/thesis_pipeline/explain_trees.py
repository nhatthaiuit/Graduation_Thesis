"""Exact native TreeSHAP for the selected tabular tree models."""
import argparse
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from catboost import Pool
from xgboost import DMatrix
from baselines import features
from common import EXPERIMENTS, ROOT, NUMERIC, CATEGORICAL, load_experiment, save_json


def explain(experiment):
    (_,_,test),metadata = load_experiment(experiment)
    sample = test.sample(n=min(512,len(test)),random_state=42)
    folder = ROOT/'thesis_pipeline/results/shap'
    if experiment != 'random':
        folder = folder / experiment
    folder.mkdir(parents=True,exist_ok=True)
    raw = features(sample)
    checks = {}
    for name in ['lightgbm','xgboost','catboost']:
        source = ROOT/'thesis_pipeline/results/baselines'/experiment/name
        seed = json.loads((source/'selected_model.json').read_text())['seed']
        bundle = joblib.load(source/f'model_seed_{seed}.joblib')
        model = bundle['model']
        prep = bundle['preprocessor']
        if prep is None:
            x = raw.copy()
            x[NUMERIC] = x[NUMERIC].fillna(bundle['numeric_medians'])
            shap = model.get_feature_importance(Pool(x,cat_features=CATEGORICAL),type='ShapValues')
            owners = NUMERIC+CATEGORICAL
        else:
            x = prep.transform(raw)
            categories = prep.named_transformers_['cat'].categories_
            owners = NUMERIC+[column for column,levels in zip(CATEGORICAL,categories) for _ in levels]
            if name=='lightgbm':
                shap = model.predict(x,pred_contrib=True)
                if hasattr(shap,'toarray'):
                    shap = shap.toarray()
            else:
                shap = model.get_booster().predict(DMatrix(x),pred_contribs=True,
                                                   iteration_range=(0,model.best_iteration+1))
        prediction = model.predict(x)
        error = float(np.max(np.abs(shap.sum(axis=1)-prediction)))
        if error > 2e-3 or shap.shape[1] != len(owners)+1:
            raise ValueError(f'{name} SHAP shape/additivity mismatch: {error}')
        grouped = pd.DataFrame({column:shap[:,:-1][:,np.array(owners)==column].sum(1)
                                for column in NUMERIC+CATEGORICAL})
        ranking = grouped.abs().mean().sort_values(ascending=False)
        ranking.rename('mean_abs_shap_log').to_csv(folder/f'{name}_importance.csv')
        grouped.assign(id=sample.id.to_numpy(),base_log=shap[:,-1],predicted_log=prediction).to_csv(
            folder/f'{name}_local.csv',index=False)
        fig,ax = plt.subplots(figsize=(7,4.5),layout='constrained')
        ranking.sort_values().plot.barh(ax=ax,color='#23538d')
        ax.set_xlabel('Mean absolute grouped SHAP (log price)')
        ax.set_title(f'{name} | {len(sample)} held-out listings')
        fig.savefig(folder/f'{name}.png',dpi=180)
        plt.close(fig)
        checks[name]={'seed':seed,'rows':len(sample),'max_additivity_error':error,'top_feature':ranking.index[0]}
        print(name,checks[name],flush=True)
    save_json(folder/'verification.json',{**metadata,'models':checks,'scale':'natural log price'})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=EXPERIMENTS, default='random')
    explain(parser.parse_args().experiment)

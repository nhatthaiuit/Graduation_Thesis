"""Apply one common, train-fitted three-tier analysis to stored predictions."""
import numpy as np
import pandas as pd
from common import ROOT, EXPERIMENTS, load_experiment, metrics


def build():
    rows, thresholds = [],[]
    for experiment in (name for name in EXPERIMENTS if name != 'repository'):
        (train,_,test),_ = load_experiment(experiment)
        quartiles = train.groupby('property_type').price_vnd.quantile([.25,.75]).unstack()
        cutoff = pd.DataFrame({'budget_upper':quartiles[.25],
                               'luxury_lower':quartiles[.75]+3*(quartiles[.75]-quartiles[.25])})
        cutoff = cutoff.reindex(test.property_type.unique()).fillna({
            'budget_upper':train.price_vnd.quantile(.25),
            'luxury_lower':train.price_vnd.quantile(.75)+3*(train.price_vnd.quantile(.75)-train.price_vnd.quantile(.25))})
        thresholds.append(cutoff.reset_index().assign(experiment=experiment))
        tier = np.select([test.price_vnd<=test.property_type.map(cutoff.budget_upper),
                          test.price_vnd>test.property_type.map(cutoff.luxury_lower)],
                         ['budget','luxury'],default='mid-tier')
        labels = test[['id','log_price']].assign(tier=tier).set_index('id')
        folders = {'kan':ROOT/'kan_hanoi/results'/experiment}
        for category in ['baselines','text_models']:
            base = ROOT/'thesis_pipeline/results'/category/experiment
            folders.update({path.name:path for path in base.iterdir()} if base.is_dir() else {})
        for name,folder in folders.items():
            for path in sorted(folder.glob('predictions_seed_*.csv')):
                seed = int(path.stem.split('_')[-1])
                if 'text_models' in folder.parts and not (folder/f'metrics_seed_{seed}.json').exists():
                    continue
                preds = pd.read_csv(path,dtype={'id':str}).set_index('id')
                if not preds.index.is_unique or set(labels.index)!=set(preds.index):
                    raise ValueError(f'Prediction IDs differ from the test split: {path}')
                data = labels.join(preds['predicted_log_price'])
                for group,part in data.groupby('tier'):
                    rows.append({'experiment':experiment,'model':name,'seed':seed,
                                 'tier':group,'n':len(part),**metrics(part.log_price.to_numpy(),
                                                                     part.predicted_log_price.to_numpy())})
    output = ROOT/'thesis_pipeline/report'
    output.mkdir(exist_ok=True)
    pd.concat(thresholds,ignore_index=True).to_csv(output/'price_tier_thresholds.csv',index=False)
    frame = pd.DataFrame(rows)
    frame.to_csv(output/'price_tier_metrics.csv',index=False)
    summary = frame.groupby(['experiment','model','tier'])[['n','rmse_log','mae_vnd','mdape_pct']].agg(['mean','std'])
    summary.columns = ['_'.join(name) for name in summary.columns]
    summary.to_csv(output/'price_tier_summary.csv')
    print(f'Price tier analysis saved for {len(frame)} model/seed/tier records',flush=True)


if __name__=='__main__':
    build()

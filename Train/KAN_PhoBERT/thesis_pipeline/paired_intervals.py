"""Paired bootstrap by held-out listing group, conditional on fitted seeds."""
import numpy as np
import pandas as pd
from common import ROOT, SEEDS


def compare(candidate, baseline, resamples=2000):
    manifest = pd.read_csv(ROOT/'kan_hanoi/results/random/splits.csv',dtype={'id':str})
    test = manifest.loc[manifest.split=='test'].set_index('id')
    group,unique = pd.factorize(test.group,sort=True)
    count = np.bincount(group)
    statistics = np.empty((len(unique),len(SEEDS),4))
    for index,seed in enumerate(SEEDS):
        a,b = [pd.read_csv(folder/f'predictions_seed_{seed}.csv',dtype={'id':str}).set_index('id')
               for folder in [candidate,baseline]]
        if any(not frame.index.is_unique or set(frame.index)!=set(test.index) for frame in [a,b]):
            raise ValueError('Bootstrap prediction IDs differ from the saved test split')
        a,b = a.loc[test.index],b.loc[test.index]
        np.testing.assert_allclose(a.actual_log_price,b.actual_log_price,atol=1e-10,rtol=0)
        da = a.predicted_log_price.to_numpy()-a.actual_log_price.to_numpy()
        db = b.predicted_log_price.to_numpy()-b.actual_log_price.to_numpy()
        for col,values in enumerate([da**2,db**2,np.abs(da),np.abs(db)]):
            statistics[:,index,col] = np.bincount(group,weights=values,minlength=len(unique))
    rng = np.random.default_rng(2026)
    sample = []
    for offset in range(0,resamples,64):
        chosen = rng.integers(0,len(unique),size=(min(64,resamples-offset),len(unique)))
        averaged = statistics[chosen].sum(axis=1)/count[chosen].sum(axis=1)[:,None,None]
        sample.append(np.column_stack([(np.sqrt(averaged[:,:,0])-np.sqrt(averaged[:,:,1])).mean(axis=1),
                                       (averaged[:,:,2]-averaged[:,:,3]).mean(axis=1)]))
    interval = np.quantile(np.concatenate(sample),[.025,.975],axis=0)
    return {'rmse_log_low':interval[0,0],'rmse_log_high':interval[1,0],
            'mae_log_low':interval[0,1],'mae_log_high':interval[1,1],'test_groups':len(unique),
            'bootstrap_replicates':resamples}

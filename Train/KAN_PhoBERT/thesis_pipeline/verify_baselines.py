"""Check persisted splits, metrics and reload predictions for every baseline."""
import json
import joblib
import numpy as np
import pandas as pd
from common import ROOT, SEEDS, EXPERIMENTS, load_experiment, save_json
from predict_baseline import predict_bundle
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def verify():
    report=[]
    for experiment in (name for name in EXPERIMENTS if name != 'repository'):
        (train,val,test),manifest=load_experiment(experiment)
        for model in ['linear','lightgbm','catboost','xgboost']:
            folder=ROOT/'thesis_pipeline/results/baselines'/experiment/model
            config=json.loads((folder/'run_config.json').read_text(encoding='utf-8'))
            assert config['split_sha256']==manifest['split_sha256']
            table=pd.read_csv(folder/'metrics_by_seed.csv')
            seeds=SEEDS if experiment=='random' else [42]
            assert set(table.seed.astype(int))==set(seeds)
            for seed in seeds:
                p=pd.read_csv(folder/f'predictions_seed_{seed}.csv',dtype={'id':str})
                assert p.id.tolist()==test.id.tolist()
                np.testing.assert_allclose(p.actual_price_vnd,test.price_vnd,rtol=1e-12)
                np.testing.assert_allclose(p.actual_log_price,test.log_price,atol=1e-12)
                values=p[['predicted_log_price','predicted_price_vnd']].to_numpy()
                assert np.isfinite(values).all() and (values[:,1]>0).all()
                row=table.loc[table.seed==seed].iloc[0]
                y,pred=p.actual_log_price.to_numpy(),p.predicted_log_price.to_numpy()
                np.testing.assert_allclose(row.rmse_log,np.sqrt(mean_squared_error(y,pred)),rtol=1e-10)
                np.testing.assert_allclose(row.mae_log,mean_absolute_error(y,pred),rtol=1e-10)
                np.testing.assert_allclose(row.r2_log,r2_score(y,pred),rtol=1e-10)
                np.testing.assert_allclose(row.mae_vnd,mean_absolute_error(p.actual_price_vnd,p.predicted_price_vnd),rtol=1e-10)
                np.testing.assert_allclose(row.rmse_vnd,np.sqrt(mean_squared_error(p.actual_price_vnd,p.predicted_price_vnd)),rtol=1e-10)
                np.testing.assert_allclose(row.r2_vnd,r2_score(p.actual_price_vnd,p.predicted_price_vnd),rtol=1e-10)
                direct_mdape=np.median(np.abs(p.predicted_price_vnd-p.actual_price_vnd)/p.actual_price_vnd)*100
                np.testing.assert_allclose(row.mdape_pct,direct_mdape,rtol=1e-10)
                # Remove every price/target/audit column before testing serialization.
                sample=test.head(12)[['id']+config['input_columns']]
                fresh=predict_bundle(folder/f'model_seed_{seed}.joblib',sample)
                difference=float(np.max(np.abs(fresh.predicted_log_price.to_numpy()-pred[:len(sample)])))
                assert difference<1e-7,(experiment,model,seed,difference)
                bundle=joblib.load(folder/f'model_seed_{seed}.joblib')
                save_json(folder/f'params_seed_{seed}.json',{'estimator_class':type(bundle['model']).__name__,
                    'parameters':bundle['model'].get_params(), 'best_iteration':None if pd.isna(row.best_iteration) else int(row.best_iteration),
                    'numeric_medians':bundle['numeric_medians'], 'input_columns':bundle['features'],
                    'preprocessing': 'native categorical' if bundle['preprocessor'] is None else 'train-only ColumnTransformer'})
                report.append({'experiment':experiment,'model':model,'seed':seed,'reload_max_abs_log_difference':difference})
            selected=json.loads((folder/'selected_model.json').read_text())
            expected=int(table.sort_values(['val_rmse_log','seed']).iloc[0].seed)
            assert selected['seed']==expected
    out=ROOT/'thesis_pipeline/verification.json'
    save_json(out,{'status':'passed','experiments':len(EXPERIMENTS),'baseline_artifacts':len(report),
                   'checks':'exact KAN split IDs/hash, targets, independent sklearn metrics, inference without labels, validation-only seed choice',
                   'artifacts':report})
    print(f'PASS: {len(report)} saved baseline artifacts across {len(EXPERIMENTS)} experiments',flush=True)


if __name__=='__main__':
    verify()

"""Linear Regression / LightGBM / CatBoost / XGBoost on saved KAN splits."""
import argparse
import importlib.metadata
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.linear_model import LinearRegression
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from common import ROOT, NUMERIC, CATEGORICAL, SEEDS, EXPERIMENTS, load_experiment, save_json, evaluate_and_save, summarize


def features(frame):
    x = frame[NUMERIC+CATEGORICAL].copy()
    x[NUMERIC] = x[NUMERIC].replace([np.inf, -np.inf], np.nan)
    x[CATEGORICAL] = x[CATEGORICAL].fillna('Không rõ').astype(str)
    return x


def fit_encoding(train):
    # Same information as KAN; trees retain raw numeric scale, linear uses log1p/scaling.
    tree = ColumnTransformer([('num', SimpleImputer(strategy='median'), NUMERIC),
                              ('cat', OneHotEncoder(handle_unknown='ignore'), CATEGORICAL)], sparse_threshold=1.)
    linear = ColumnTransformer([('num', make_pipeline(SimpleImputer(strategy='median'),
                               FunctionTransformer(np.log1p), StandardScaler()), NUMERIC),
                               ('cat', OneHotEncoder(handle_unknown='ignore', drop='first'), CATEGORICAL)], sparse_threshold=1.)
    return tree.fit(train), linear.fit(train)


def run(args):
    output = ROOT/'thesis_pipeline/results/baselines'
    for experiment in args.experiments:
        (train, val, test), manifest = load_experiment(experiment)
        tx, vx, sx = map(features, [train, val, test])
        tree_encoding, linear_encoding = fit_encoding(tx)
        tree_x = [tree_encoding.transform(x) for x in [tx, vx, sx]]
        linear_x = [linear_encoding.transform(x) for x in [tx, vx, sx]]
        # CatBoost gets native categories, numeric imputation still uses train only.
        medians = tx[NUMERIC].median().fillna(0)
        native_x = [x.assign(**{c: x[c].fillna(medians[c]) for c in NUMERIC}) for x in [tx, vx, sx]]
        seeds = args.seeds if experiment == 'random' else [42]
        for name in args.models:
            folder = output/experiment/name
            folder.mkdir(parents=True, exist_ok=True)
            save_json(folder/'run_config.json', {**manifest, 'models': name, 'seeds': seeds,
                'target': 'ln(total listing price in VND)', 'input_columns': NUMERIC+CATEGORICAL,
                'selection': 'fixed initial hyperparameters; early stopping on validation only',
                'versions': {p: importlib.metadata.version(p) for p in ['scikit-learn','lightgbm','catboost','xgboost','numpy','pandas']}})
            rows = []
            for seed in seeds:
                cache = folder/f'metrics_seed_{seed}.json'
                if args.resume and cache.exists() and (folder/f'model_seed_{seed}.joblib').exists():
                    import json
                    rows.append(json.loads(cache.read_text(encoding='utf-8')))
                    continue
                started = time.perf_counter()
                if name == 'linear':
                    model = LinearRegression(tol=1e-7)
                    x = linear_x
                    encoding = linear_encoding
                    model.fit(x[0], train.log_price)
                    best = None
                elif name == 'lightgbm':
                    model = LGBMRegressor(n_estimators=2000, learning_rate=.03, num_leaves=31,
                        min_child_samples=25, subsample=.8, subsample_freq=1, colsample_bytree=.8,
                        reg_lambda=1., random_state=seed, n_jobs=args.threads, verbosity=-1,
                        deterministic=True, force_col_wise=True)
                    x, encoding = tree_x, tree_encoding
                    model.fit(x[0], train.log_price, eval_set=[(x[1],val.log_price)],
                              callbacks=[early_stopping(80, verbose=False), log_evaluation(0)])
                    best = int(model.best_iteration_)
                elif name == 'xgboost':
                    model = XGBRegressor(n_estimators=2000, learning_rate=.03, max_depth=6,
                        min_child_weight=5., subsample=.8, colsample_bytree=.8, reg_lambda=1.,
                        objective='reg:squarederror', eval_metric='rmse', tree_method='hist',
                        random_state=seed, n_jobs=args.threads, early_stopping_rounds=80)
                    x, encoding = tree_x, tree_encoding
                    model.fit(x[0],train.log_price,eval_set=[(x[1],val.log_price)],verbose=False)
                    best = int(model.best_iteration)+1
                elif name == 'catboost':
                    model = CatBoostRegressor(iterations=2000, learning_rate=.04, depth=6,
                        loss_function='RMSE', eval_metric='RMSE', l2_leaf_reg=3., random_seed=seed,
                        thread_count=args.threads, bootstrap_type='Bernoulli', subsample=.8,
                        allow_writing_files=False, verbose=False)
                    x, encoding = native_x, None
                    model.fit(x[0],train.log_price,cat_features=CATEGORICAL,
                              eval_set=(x[1],val.log_price),early_stopping_rounds=80,use_best_model=True)
                    best = int(model.get_best_iteration())+1
                else:
                    raise ValueError(name)
                elapsed = time.perf_counter()-started
                vp, pred = model.predict(x[1]), model.predict(x[2])
                joblib.dump({'model':model,'preprocessor':encoding,'numeric_medians':medians.to_dict(),
                             'features':NUMERIC+CATEGORICAL,'model_name':name,'target':'ln_price_vnd'},
                            folder/f'model_seed_{seed}.joblib', compress=3)
                row = evaluate_and_save(folder,seed,train,val,test,vp,pred,
                                        {'best_iteration':best,'fit_seconds':elapsed})
                rows.append(row)
                print(f'{experiment}/{name} seed={seed} RMSE_log={row["rmse_log"]:.5f} MdAPE={row["mdape_pct"]:.2f}% fit={elapsed:.1f}s',flush=True)
            summarize(folder,rows)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--experiments',nargs='+',choices=EXPERIMENTS,default=['random'])
    p.add_argument('--models',nargs='+',choices=['linear','lightgbm','catboost','xgboost'],default=['linear','lightgbm','catboost','xgboost'])
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--resume',action='store_true')
    run(p.parse_args())

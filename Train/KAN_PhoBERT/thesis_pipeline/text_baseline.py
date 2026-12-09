"""TF-IDF + LightGBM, fitted only on the saved training split."""
import argparse
import joblib
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.feature_extraction.text import TfidfVectorizer
from common import ROOT, SEEDS, load_experiment, evaluate_and_save, save_json, summarize
from text_data import OUTPUT


def run(args):
    frames, metadata = load_experiment(args.experiment)
    train, val, test = frames
    text = pd.read_csv(OUTPUT/'text_variants.csv', dtype={'id':str}).fillna('').set_index('id')
    vectorizer = TfidfVectorizer(ngram_range=(1,2),min_df=5,max_features=12000,
                                sublinear_tf=True,token_pattern=r'(?u)\b\w+\b')
    documents = [text.loc[frame.id,'full'] for frame in frames]
    vectors = [vectorizer.fit_transform(documents[0]), *(vectorizer.transform(t) for t in documents[1:])]
    folder = ROOT/'thesis_pipeline/results/text_models'/args.experiment/'tfidf_lightgbm_full'
    folder.mkdir(parents=True,exist_ok=True)
    save_json(folder/'run_config.json',{**metadata,'variant':'full','seeds':args.seeds,
                                       'vectorizer':vectorizer.get_params()})
    rows = []
    for seed in args.seeds:
        model = LGBMRegressor(n_estimators=600,learning_rate=.05,num_leaves=31,min_child_samples=30,
                             subsample=.8,subsample_freq=1,colsample_bytree=.75,n_jobs=args.threads,
                             deterministic=True,force_col_wise=True,random_state=seed,verbosity=-1)
        model.fit(vectors[0],train.log_price,eval_set=[(vectors[1],val.log_price)],
                  callbacks=[early_stopping(40,verbose=False),log_evaluation(0)])
        joblib.dump({'model':model,'vectorizer':vectorizer},folder/f'model_seed_{seed}.joblib',compress=3)
        row = evaluate_and_save(folder,seed,train,val,test,model.predict(vectors[1]),model.predict(vectors[2]),
                                {'best_iteration':int(model.best_iteration_)})
        rows.append(row)
        print('TF-IDF seed',seed,'test RMSE log',row['rmse_log'],flush=True)
    summarize(folder,rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--experiment',default='random')
    parser.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    parser.add_argument('--threads',type=int,default=4)
    run(parser.parse_args())

"""Train text-only and late-fusion models on a frozen PhoBERT cache."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from common import ROOT, EXPERIMENTS, SEEDS, load_experiment, save_json, evaluate_and_save, summarize
from baselines import features, fit_encoding
from data import Preprocessor
from model import HanoiKAN

OUTPUT = ROOT/'thesis_pipeline/results/text_models'


class TextRegressor(nn.Module):
    def __init__(self, text_width, config=None):
        super().__init__()
        self.tabular = HanoiKAN(**config) if config is not None else None
        if self.tabular is not None:
            self.tabular.layers[-1] = nn.Identity()
        self.text = nn.Sequential(nn.Linear(text_width,96),nn.LayerNorm(96),nn.GELU(),nn.Dropout(.15))
        self.output = nn.Sequential(nn.Linear(96+(config['hidden'][-1] if config else 0),64),
                                    nn.GELU(),nn.Dropout(.15),nn.Linear(64,1))

    def forward(self,numeric,categorical,text):
        representation = self.text(text)
        if self.tabular is not None:
            representation = torch.cat([self.tabular.represent(numeric,categorical),representation],dim=1)
        return self.output(representation).squeeze(-1)


def neural(frames, vectors, family, seed, args, folder):
    train,val,_ = frames
    torch.manual_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pre = Preprocessor().fit(train)
    text_center = vectors[0].mean(axis=0)
    text_scale = vectors[0].std(axis=0).clip(min=.01)
    ymean,ystd = float(train.log_price.mean()),float(train.log_price.std())
    datasets = []
    for frame,vector in zip(frames,vectors):
        x,c = pre.transform(frame)
        datasets.append(TensorDataset(torch.from_numpy(x),torch.from_numpy(c),
                        torch.from_numpy(((vector-text_center)/text_scale).astype('float32')),
                        torch.tensor((frame.log_price.to_numpy()-ymean)/ystd,dtype=torch.float32)))
    config = {'n_numeric':datasets[0].tensors[0].shape[1],
              'category_sizes':[len(v)+1 for v in pre.vocabs],'hidden':[32,16],'grid_size':5} if family=='kan_phobert' else None
    model = TextRegressor(vectors[0].shape[1],config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.01)
    loader = DataLoader(datasets[0],batch_size=256,shuffle=True,generator=torch.Generator().manual_seed(seed))

    def predict(dataset):
        model.eval()
        with torch.inference_mode():
            values = [model(x.to(device),c.to(device),t.to(device)).cpu().numpy()
                      for x,c,t,_ in DataLoader(dataset,batch_size=512)]
        return np.concatenate(values).astype('float64')*ystd+ymean

    best, stale, history = float('inf'),0,[]
    for epoch in range(1,args.epochs+1):
        model.train()
        for x,c,t,y in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x.to(device),c.to(device),t.to(device))
            loss = torch.nn.functional.mse_loss(prediction,y.to(device))
            if not torch.isfinite(loss):
                raise ValueError('Frozen-head training loss is non-finite')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step()
        rmse = float(np.sqrt(np.mean((predict(datasets[1])-val.log_price.to_numpy())**2)))
        history.append({'epoch':epoch,'val_rmse_log':rmse})
        if rmse < best-1e-5:
            best,stale,best_epoch = rmse,0,epoch
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale>=args.patience:
            break
    model.load_state_dict(best_state)
    destination = folder/f'model_seed_{seed}.pt'
    temporary = destination.with_suffix('.tmp')
    torch.save({'state_dict':{k:v.cpu() for k,v in model.state_dict().items()},'config':config,
                'text_width':vectors[0].shape[1],'text_center':torch.from_numpy(text_center),
                'text_scale':torch.from_numpy(text_scale),'ymean':ymean,'ystd':ystd,
                'preprocessor':pre.state(),'encoder':'frozen'},temporary)
    temporary.replace(destination)
    pd.DataFrame(history).to_csv(folder/f'history_seed_{seed}.csv',index=False)
    return predict(datasets[1]),predict(datasets[2]),{'best_epoch':best_epoch}


def boosting(frames,vectors,seed,args,folder):
    train,val,_ = frames
    raw = [features(frame) for frame in frames]
    encoder,_ = fit_encoding(raw[0])
    inputs = [hstack([encoder.transform(x),csr_matrix(v)],format='csr') for x,v in zip(raw,vectors)]
    model = LGBMRegressor(n_estimators=1000,learning_rate=.04,num_leaves=31,min_child_samples=30,
                         subsample=.8,subsample_freq=1,colsample_bytree=.75,n_jobs=args.threads,
                         deterministic=True,force_col_wise=True,random_state=seed,verbosity=-1)
    model.fit(inputs[0],train.log_price,eval_set=[(inputs[1],val.log_price)],
              callbacks=[early_stopping(50,verbose=False),log_evaluation(0)])
    destination = folder/f'model_seed_{seed}.joblib'
    temporary = destination.with_suffix('.tmp')
    joblib.dump({'model':model,'preprocessor':encoder},temporary,compress=3)
    temporary.replace(destination)
    return model.predict(inputs[1]),model.predict(inputs[2]),{'best_iteration':int(model.best_iteration_)}


def run(args):
    torch.set_num_threads(args.threads)
    cache = Path(args.cache).resolve()
    frames,metadata = load_experiment(args.experiment)
    for variant in args.variants:
        path = cache/f'{variant}.npz'
        with np.load(path,allow_pickle=False) as artifact:
            ids = pd.Index(artifact['ids'])
            if not ids.is_unique:
                raise ValueError('Duplicate embedding IDs')
            positions = [ids.get_indexer(frame.id) for frame in frames]
            if any((index<0).any() for index in positions):
                raise ValueError('Embedding cache does not cover the split')
            vectors = [artifact['vectors'][index] for index in positions]
        for family in args.families:
            folder = OUTPUT/args.experiment/f'{family}_{variant}'
            folder.mkdir(parents=True,exist_ok=True)
            config = {**metadata,'family':family,'variant':variant,
                'encoder':json.loads((cache/'encoder.json').read_text(encoding='utf-8')),
                'embedding_sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),
                'epochs':args.epochs,'patience':args.patience,'seeds':args.seeds}
            config_path = folder/'run_config.json'
            if args.resume and config_path.exists() and json.loads(config_path.read_text(encoding='utf-8')) != config:
                raise ValueError(f'Resume configuration differs in {folder}')
            save_json(config_path,config)
            rows = []
            for seed in args.seeds:
                suffix = 'joblib' if family=='lightgbm_phobert' else 'pt'
                metric_path = folder/f'metrics_seed_{seed}.json'
                if args.resume and all(path.exists() for path in [metric_path,
                    folder/f'model_seed_{seed}.{suffix}',folder/f'predictions_seed_{seed}.csv']):
                    rows.append(json.loads(metric_path.read_text(encoding='utf-8')))
                    continue
                if family=='lightgbm_phobert':
                    vp,pred,details = boosting(frames,vectors,seed,args,folder)
                else:
                    vp,pred,details = neural(frames,vectors,family,seed,args,folder)
                row = evaluate_and_save(folder,seed,*frames,vp,pred,details)
                rows.append(row)
                print(args.experiment,family,variant,seed,'test RMSE log',row['rmse_log'],flush=True)
            summarize(folder,rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',default='thesis_pipeline/results/embeddings/int8_96_v2')
    p.add_argument('--experiment',choices=EXPERIMENTS,default='repository')
    p.add_argument('--families',nargs='+',choices=['phobert_mlp','kan_phobert','lightgbm_phobert'],
                   default=['phobert_mlp','kan_phobert','lightgbm_phobert'])
    p.add_argument('--variants',nargs='+',choices=['full','raw','numeric','price_area'],default=['full'])
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--epochs',type=int,default=65)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--resume',action='store_true')
    run(p.parse_args())

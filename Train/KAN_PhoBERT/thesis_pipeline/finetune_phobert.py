"""Fine-tune PhoBERT end-to-end after the cached frozen-head stage."""
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer
from common import EXPERIMENTS, load_experiment, save_json, evaluate_and_save, summarize
from data import Preprocessor
from encode_text import ASSETS, segmenter
from text_data import OUTPUT as TEXT_DATA
from train_multimodal import OUTPUT, TextRegressor


def run(args):
    if min(args.batch_size,args.epochs,args.accumulation)<1:
        raise ValueError('Batch size, epochs and accumulation must be positive')
    torch.set_num_threads(args.threads)
    detected = 'cuda' if torch.cuda.is_available() else 'xpu' if torch.xpu.is_available() else 'cpu'
    device = torch.device(detected if args.device=='auto' else args.device)
    mixed = device.type=='xpu' or (device.type=='cuda' and torch.cuda.is_bf16_supported())
    frames, metadata = load_experiment(args.experiment)
    train,val,_ = frames
    source = OUTPUT/args.experiment/f'kan_phobert_{args.variant}'
    config = json.loads((source/'run_config.json').read_text(encoding='utf-8'))
    max_length = config['encoder']['max_length']
    folder = OUTPUT/args.experiment/f'kan_phobert_finetuned_{args.variant}'
    folder.mkdir(parents=True,exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(ASSETS/'phobert-base',local_files_only=True,use_fast=False)
    segment = segmenter()
    text = pd.read_csv(TEXT_DATA/'text_variants.csv',dtype={'id':str}).fillna('').set_index('id')
    encoded = [tokenizer([' '.join(segment.word_segment(value[:2500])) if value else ''
                         for value in text.loc[frame.id,args.variant]],max_length=max_length,
                         truncation=True,padding='max_length',return_tensors='pt') for frame in frames]
    settings = {**metadata,'variant':args.variant,'source_frozen_config':config['encoder'],
        'backbone_lr':1e-5,'head_lr':1e-4,'batch_size':args.batch_size,'device':str(device),'seeds':args.seeds,
        'max_epochs':args.epochs,'mixed_bfloat16':mixed,'accumulation':args.accumulation,
        'fused_adamw':args.fused_adamw,'torch_version':torch.__version__,'patience':args.patience,
        'validation_steps':args.validation_steps}
    config_path = folder/'run_config.json'
    if args.resume and config_path.exists() and json.loads(config_path.read_text(encoding='utf-8'))!=settings:
        raise ValueError('Fine-tuning resume configuration differs')
    save_json(config_path,settings)
    rows = []
    for seed in args.seeds:
        metric_path = folder/f'metrics_seed_{seed}.json'
        if args.resume and all(path.exists() for path in [metric_path,folder/f'model_seed_{seed}.pt',
                                                          folder/f'predictions_seed_{seed}.csv']):
            rows.append(json.loads(metric_path.read_text(encoding='utf-8')))
            continue
        torch.manual_seed(seed)
        previous = torch.load(source/f'model_seed_{seed}.pt',map_location='cpu',weights_only=True)
        head = TextRegressor(previous['text_width'],previous['config']).to(device)
        head.load_state_dict(previous['state_dict'])
        encoder = AutoModel.from_pretrained(ASSETS/'phobert-base',local_files_only=True).to(device)
        if args.gradient_checkpointing:
            encoder.gradient_checkpointing_enable()
        pre = Preprocessor.restore(previous['preprocessor'])
        center,scale = [previous[key].to(device) for key in ['text_center','text_scale']]
        datasets=[]
        for frame,tokens in zip(frames,encoded):
            x,c=pre.transform(frame)
            y=torch.tensor((frame.log_price.to_numpy()-previous['ymean'])/previous['ystd'],dtype=torch.float32)
            datasets.append(TensorDataset(torch.from_numpy(x),torch.from_numpy(c),
                                          tokens['input_ids'],tokens['attention_mask'],y))
        optimizer=torch.optim.AdamW([{'params':encoder.parameters(),'lr':1e-5},
                                     {'params':head.parameters(),'lr':1e-4}],weight_decay=.01,
                                    fused=args.fused_adamw)

        def forward(x,c,ids,mask):
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=mixed):
                hidden=encoder(input_ids=ids,attention_mask=mask).last_hidden_state
                weights=mask.unsqueeze(-1)
                pooled=(hidden.float()*weights).sum(1)/weights.sum(1).clamp_min(1)
                return head(x,c,(pooled-center)/scale).float()

        def predict(dataset):
            head.eval()
            encoder.eval()
            with torch.inference_mode():
                values=[forward(*(t.to(device) for t in batch[:-1])).cpu().numpy()
                        for batch in DataLoader(dataset,batch_size=args.batch_size)]
            return np.concatenate(values).astype('float64')*previous['ystd']+previous['ymean']

        best,stale,history=float('inf'),0,[]
        destination=folder/f'model_seed_{seed}.pt'
        loader=DataLoader(datasets[0],batch_size=args.batch_size,shuffle=True,
                          generator=torch.Generator().manual_seed(seed))
        started = time.monotonic()

        def validate(epoch,step):
            nonlocal best,stale,best_epoch,best_step
            rmse=float(np.sqrt(np.mean((predict(datasets[1])-val.log_price.to_numpy())**2)))
            history.append({'epoch':epoch,'step':step,'val_rmse_log':rmse})
            print(seed,epoch,step,'validation RMSE',rmse,flush=True)
            if rmse < best-1e-5:
                best,stale,best_epoch,best_step=rmse,0,epoch,step
                artifact={**previous,'state_dict':{k:v.cpu() for k,v in head.state_dict().items()},
                          'encoder_state':{k:v.cpu() for k,v in encoder.state_dict().items()},
                          'encoder':'fine_tuned','max_length':max_length}
                temporary=destination.with_suffix('.tmp')
                torch.save(artifact,temporary)
                temporary.replace(destination)
            else:
                stale+=1
            encoder.train()
            head.train()

        best_epoch,best_step=0,0
        for epoch in range(1,args.epochs+1):
            encoder.train()
            head.train()
            optimizer.zero_grad(set_to_none=True)
            for step,batch in enumerate(loader):
                x,c,ids,mask,y=[t.to(device) for t in batch]
                loss=torch.nn.functional.mse_loss(forward(x,c,ids,mask),y)
                if not torch.isfinite(loss):
                    raise ValueError('Fine-tuning loss is non-finite')
                group_start = (step//args.accumulation)*args.accumulation
                microbatches = min(args.accumulation,len(loader)-group_start)
                (loss/microbatches).backward()
                if (step-group_start+1)==microbatches:
                    torch.nn.utils.clip_grad_norm_(list(encoder.parameters())+list(head.parameters()),1.)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    boundary = args.validation_steps and (step+1)%args.validation_steps==0
                    if boundary or step+1==len(loader):
                        validate(epoch,step+1)
                        if stale>=args.patience:
                            break
                if (step+1)%100==0:
                    print(f'Fine-tune seed {seed} epoch {epoch}: {step+1}/{len(loader)} in {time.monotonic()-started:.1f}s',flush=True)
            if stale>=args.patience:
                break
        state=torch.load(destination,map_location='cpu',weights_only=True)
        head.load_state_dict(state['state_dict'])
        encoder.load_state_dict(state['encoder_state'])
        del state
        pd.DataFrame(history).to_csv(folder/f'history_seed_{seed}.csv',index=False)
        row = evaluate_and_save(folder,seed,*frames,predict(datasets[1]),predict(datasets[2]),
                                {'best_epoch':best_epoch,'best_step':best_step})
        rows.append(row)
        summarize(folder,rows)
        print(f'Fine-tune seed {seed} test RMSE log {row["rmse_log"]:.5f}',flush=True)
    summarize(folder,rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--experiment',choices=EXPERIMENTS,default='repository')
    p.add_argument('--variant',choices=['full','raw','numeric','price_area'],default='full')
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--patience',type=int,default=2)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--device',choices=['auto','cpu','cuda','xpu'],default='auto')
    p.add_argument('--accumulation',type=int,default=1)
    p.add_argument('--gradient-checkpointing',action='store_true')
    p.add_argument('--fused-adamw',action='store_true')
    p.add_argument('--validation-steps',type=int,default=0)
    p.add_argument('--resume',action='store_true')
    run(p.parse_args())

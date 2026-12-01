"""Cache frozen PhoBERT mean-pooled embeddings by listing ID."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from common import ROOT, save_json
from text_data import OUTPUT, VARIANTS

ASSETS = ROOT/'thesis_pipeline/assets'
CACHE = ROOT/'thesis_pipeline/results/embeddings'


def segmenter():
    java = next((ASSETS/'java').glob('*win_x64/bin/server/jvm.dll'), None)
    if java:
        os.environ['JAVA_HOME'] = str(java.parents[2])
        os.environ['PATH'] = str(java.parents[1])+os.pathsep+os.environ['PATH']
    from py_vncorenlp import VnCoreNLP
    cwd = Path.cwd()
    try:
        return VnCoreNLP(annotators=['wseg'], save_dir=str(ASSETS/'vncorenlp'))
    finally:
        os.chdir(cwd)


def run(args):
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_path = ASSETS/'phobert-base'
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, local_files_only=True)
    if args.openvino_device:
        from ov_encoder import compile_encoder, infer_batches
        compiled = compile_encoder(ASSETS,args.max_length,args.openvino_device)
        width = compiled.output(0).partial_shape[-1].get_length()
        mode = f'ov_{args.openvino_device.lower()}'
    else:
        model = AutoModel.from_pretrained(model_path, local_files_only=True).eval()
        mode = 'fp32' if args.fp32 or device=='cuda' else 'int8'
        if mode=='int8':
            model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        model.to(device)
        width = model.config.hidden_size
    rdr = segmenter()
    frame = pd.read_csv(OUTPUT/'text_variants.csv', dtype={'id':str}).fillna('')
    frame = frame.set_index('id').loc[pd.read_csv(ROOT/'kan_hanoi/results/random/splits.csv',dtype={'id':str}).id].reset_index()
    source_hash = hashlib.file_digest((OUTPUT/'text_variants.csv').open('rb'),'sha256').hexdigest()
    folder = Path(args.output).resolve() if args.output else CACHE/f'{mode}_{args.max_length}_v2'
    folder.mkdir(parents=True, exist_ok=True)
    signature = {'source_sha256':source_hash,'max_length':args.max_length,'mode':mode,
                 'model':'vinai/phobert-base','pooling':'attention-masked mean','segmenter':'VnCoreNLP 1.2'}
    manifest = folder/'encoder.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != signature:
            raise ValueError('Embedding inputs changed; use a fresh cache directory')
    else:
        save_json(manifest,signature)
    old_frame = None
    reuse_cache = Path(args.reuse_cache).resolve() if args.reuse_cache else None
    if reuse_cache:
        old_path = Path(args.reuse_text).resolve()
        old_signature = {**signature,'source_sha256':hashlib.file_digest(old_path.open('rb'),'sha256').hexdigest()}
        if json.loads((reuse_cache/'encoder.json').read_text(encoding='utf-8')) != old_signature:
            raise ValueError('Previous encoder settings do not match')
        old_frame = pd.read_csv(old_path,dtype={'id':str}).fillna('').set_index('id').loc[frame.id].reset_index()
    known = {}
    for variant in args.variants:
        destination = folder/f'{variant}.npz'
        if destination.exists() and not args.smoke:
            continue
        selected = frame.head(512) if args.smoke else frame
        started = time.perf_counter()
        batches = []
        work = folder/variant
        work.mkdir(exist_ok=True)
        for start in range(0,len(selected),512):
            part = selected.iloc[start:start+512]
            checkpoint = work/f'{start:06d}.npy'
            if checkpoint.exists() and not args.smoke:
                batches.append(np.load(checkpoint))
                continue
            embeddings = np.empty((len(part),width),dtype='float32')
            needed = np.ones(len(part),dtype=bool)
            if old_frame is not None:
                old_chunk = reuse_cache/variant/checkpoint.name
                if old_chunk.exists():
                    unchanged = part[variant].to_numpy()==old_frame.iloc[start:start+len(part)][variant].to_numpy()
                    embeddings[unchanged] = np.load(old_chunk)[unchanged]
                    needed[unchanged] = False
            # Identical truncated token sequences have the same frozen representation.
            docs,groups = {},{}
            for i,value in enumerate(part[variant]):
                if not needed[i]:
                    continue
                tokens = tokenizer.encode(' '.join(rdr.word_segment(value[:2500])) if value else '',
                                          truncation=True,max_length=args.max_length)
                key = np.asarray(tokens,dtype='<u4').tobytes()
                if key in known:
                    embeddings[i] = known[key]
                else:
                    docs[key] = tokens
                    groups.setdefault(key,[]).append(i)
            order = sorted(docs,key=lambda key:len(docs[key]))
            key_batches = [order[offset:offset+args.batch_size] for offset in range(0,len(order),args.batch_size)]
            if args.openvino_device:
                padded = [tokenizer.pad({'input_ids':[docs[key] for key in keys]},return_tensors='pt',
                                       padding='max_length',max_length=args.max_length) for keys in key_batches]
                arrays = infer_batches(compiled,padded)
            else:
                arrays = []
                for keys in key_batches:
                    tokens = tokenizer.pad({'input_ids':[docs[key] for key in keys]},return_tensors='pt')
                    tokens = {key:value.to(device) for key,value in tokens.items()}
                    with torch.inference_mode():
                        hidden = model(**tokens).last_hidden_state
                        valid = tokens['attention_mask'].unsqueeze(-1)
                        vectors = (hidden*valid).sum(1)/valid.sum(1).clamp_min(1)
                    arrays.append(vectors.float().cpu().numpy())
            for keys,array in zip(key_batches,arrays):
                for key,vector in zip(keys,array):
                    known[key] = vector
                    embeddings[groups[key]] = vector
            if not np.isfinite(embeddings).all():
                raise ValueError('Non-finite embeddings')
            if not args.smoke:
                temporary = checkpoint.with_suffix('.tmp')
                with temporary.open('wb') as output:
                    np.save(output,embeddings)
                temporary.replace(checkpoint)
            batches.append(embeddings)
            print(f'{variant}: {start+len(part)}/{len(selected)} in {time.perf_counter()-started:.1f}s',flush=True)
        if not args.smoke:
            temporary = destination.with_suffix('.tmp')
            with temporary.open('wb') as output:
                np.savez(output,ids=selected.id.to_numpy(dtype=str),vectors=np.concatenate(batches))
            temporary.replace(destination)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--variants',nargs='+',choices=VARIANTS,default=['full','raw','numeric','price_area'])
    p.add_argument('--max-length',type=int,choices=range(16,257),default=96)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--fp32',action='store_true')
    p.add_argument('--openvino-device',choices=['CPU','GPU'])
    p.add_argument('--output')
    p.add_argument('--reuse-cache')
    p.add_argument('--reuse-text')
    p.add_argument('--smoke',action='store_true')
    run(p.parse_args())

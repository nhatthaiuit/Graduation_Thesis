"""Replay the first test batch of each fine-tuned checkpoint on the training device."""
import json
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer
from common import load_experiment, EXPERIMENTS, save_json
from data import Preprocessor
from encode_text import ASSETS, segmenter
from train_multimodal import OUTPUT, TextRegressor
from text_data import OUTPUT as AUDIT

torch.set_num_threads(2)
tokenizer = AutoTokenizer.from_pretrained(ASSETS/'phobert-base', use_fast=False, local_files_only=True)
encoder = AutoModel.from_pretrained(ASSETS/'phobert-base', local_files_only=True).eval().to('xpu')
rdr = segmenter()
texts = pd.read_csv(AUDIT/'text_variants.csv', dtype={'id':str}).fillna('').set_index('id')
rows = []
for experiment in (name for name in EXPERIMENTS if name != 'repository'):
    folder = OUTPUT/experiment/'kan_phobert_finetuned_full'
    config = json.loads((folder/'run_config.json').read_text(encoding='utf8'))
    frames, manifest = load_experiment(experiment)
    assert config['split_sha256'] == manifest['split_sha256']
    sample = frames[2].head(config['batch_size'])
    strings = [' '.join(rdr.word_segment(v[:2500])) if v else '' for v in texts.loc[sample.id,'full']]
    tokens = tokenizer(strings, padding='max_length', truncation=True, max_length=config['source_frozen_config']['max_length'], return_tensors='pt').to('xpu')
    for seed in config['seeds']:
        state = torch.load(folder/f'model_seed_{seed}.pt', map_location='cpu', weights_only=True)
        head = TextRegressor(state['text_width'],state['config']).eval().to('xpu')
        head.load_state_dict(state['state_dict'])
        encoder.load_state_dict(state['encoder_state'])
        x,c = Preprocessor.restore(state['preprocessor']).transform(sample)
        with torch.inference_mode(), torch.autocast('xpu', dtype=torch.bfloat16):
            hidden = encoder(**tokens).last_hidden_state.float()
            mask = tokens.attention_mask.unsqueeze(-1)
            pooled = (hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
            embedded = (pooled-state['text_center'].to('xpu'))/state['text_scale'].to('xpu')
            pred = head(torch.from_numpy(x).to('xpu'),torch.from_numpy(c).to('xpu'),embedded).float().cpu().numpy().astype('float64')*state['ystd']+state['ymean']
        saved = pd.read_csv(folder/f'predictions_seed_{seed}.csv',dtype={'id':str}).head(len(sample))
        assert sample.id.tolist() == saved.id.tolist()
        delta = float(np.max(abs(saved.predicted_log_price.to_numpy()-pred)))
        rows.append(dict(experiment=experiment,seed=seed,rows=len(sample),max_abs_log_delta=delta,passed=delta<1e-5))
        print(rows[-1],flush=True)
        del state
save_json(OUTPUT.parent/'checkpoint_replay.json', rows)
assert all(row['passed'] for row in rows)

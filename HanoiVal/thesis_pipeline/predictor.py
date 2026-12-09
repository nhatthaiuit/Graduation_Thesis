"""Load HanoiVal checkpoints and compute predictions and TreeSHAP."""
from functools import cached_property
import json
import math
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from xgboost import DMatrix
from common import ROOT, NUMERIC, CATEGORICAL
from baselines import features
from data import Preprocessor
from encode_text import ASSETS, segmenter
from text_data import normalize, mask, RULES
from train_multimodal import OUTPUT, TextRegressor

HERE = Path(__file__).resolve().parent


class Predictor:
    @cached_property
    def baseline(self):
        folder = HERE/'results/baselines/random/xgboost'
        seed = json.loads((folder/'selected_model.json').read_text())['seed']
        return joblib.load(folder/f'model_seed_{seed}.joblib')

    @cached_property
    def hybrid(self):
        candidates = []
        for name in ['kan_phobert_finetuned_full','kan_phobert_full']:
            folder = OUTPUT/'random'/name
            if (folder/'selected_model.json').exists():
                seed = json.loads((folder/'selected_model.json').read_text())['seed']
                if not (folder/f'model_seed_{seed}.pt').exists():
                    continue
                scores = pd.read_csv(folder/'metrics_by_seed.csv')
                value = float(scores.loc[scores.seed==seed,'val_rmse_log'].iloc[0])
                candidates.append((value,name,folder,seed))
        if not candidates:
            return None
        _,name,folder,seed = min(candidates)
        artifact = torch.load(folder/f'model_seed_{seed}.pt',map_location='cpu',weights_only=True)
        config = json.loads((folder/'run_config.json').read_text(encoding='utf-8'))
        encoder = config.get('source_frozen_config') or config['encoder']
        model = TextRegressor(artifact['text_width'],artifact['config'])
        model.load_state_dict(artifact['state_dict'])
        return name,artifact,encoder,model.eval()

    @cached_property
    def text_encoder(self):
        from transformers import AutoModel, AutoTokenizer
        _,artifact,config,_ = self.hybrid
        tokenizer = AutoTokenizer.from_pretrained(ASSETS/'phobert-base',local_files_only=True,use_fast=False)
        if config['mode'].startswith('ov_') and artifact['encoder']=='frozen':
            from ov_encoder import compile_encoder
            model = compile_encoder(ASSETS,config['max_length'],config['mode'].split('_')[1].upper())
            return tokenizer,model,segmenter()
        model = AutoModel.from_pretrained(ASSETS/'phobert-base',local_files_only=True).eval()
        if artifact['encoder']=='fine_tuned':
            model.load_state_dict(artifact['encoder_state'])
        elif config['mode']=='int8':
            model = torch.ao.quantization.quantize_dynamic(model,{torch.nn.Linear},dtype=torch.qint8)
        return tokenizer,model,segmenter()

    def setup(self):
        demo = pd.read_csv(ROOT/'kan_hanoi/example_input.csv').iloc[0]
        categories = self.baseline['preprocessor'].named_transformers_['cat'].categories_
        table = pd.read_csv(HERE/'report/benchmark_summary.csv')
        benchmark = table[['model','rmse_log_mean','mdape_pct_mean']].to_dict('records')
        for family in ['tfidf_lightgbm_full','phobert_mlp_full','kan_phobert_full',
                       'lightgbm_phobert_full','kan_phobert_finetuned_full']:
            path = OUTPUT/'random'/family/'metrics_by_seed.csv'
            if path.exists():
                rows = pd.read_csv(path)
                benchmark.append({'model':path.parent.name,'rmse_log_mean':rows.rmse_log.mean(),
                                  'mdape_pct_mean':rows.mdape_pct.mean()})
        return {'numeric':NUMERIC,'categories':dict(zip(CATEGORICAL,[list(c) for c in categories])),
                'defaults':{key:demo[key].item() if isinstance(demo[key],np.generic) else demo[key]
                            for key in NUMERIC+CATEGORICAL},
                'benchmark':benchmark,'hybrid_available':self.hybrid is not None}

    def predict(self, payload):
        values = {key:float(payload[key]) for key in NUMERIC}
        if any(not math.isfinite(value) or value<0 or value>1e6 for value in values.values()) or values['area']<=0:
            raise ValueError('Diện tích phải lớn hơn 0. Các số đo còn lại phải hữu hạn và không âm.')
        for key in CATEGORICAL:
            values[key] = str(payload[key]).strip()[:120]
        if values['property_type']=='condo':
            values.update(floors=0.,street_frontage=0.,road_width=0.)
        raw = pd.DataFrame([values])
        bundle = self.baseline
        prep,model = bundle['preprocessor'],bundle['model']
        matrix = prep.transform(features(raw))
        baseline_log = float(model.predict(matrix)[0])
        contrib = model.get_booster().predict(DMatrix(matrix),pred_contribs=True,
                                               iteration_range=(0,model.best_iteration+1))[0]
        owners = np.array(NUMERIC+[key for key,levels in zip(CATEGORICAL,prep.named_transformers_['cat'].categories_)
                                    for _ in levels])
        explanation = {key:float(contrib[:-1][owners==key].sum()) for key in NUMERIC+CATEGORICAL}
        response = {'xgboost_vnd':math.exp(baseline_log),'base_log':float(contrib[-1]),
                    'shap':sorted(explanation.items(),key=lambda pair:abs(pair[1]),reverse=True)}
        description = str(payload.get('description','')).strip()[:2500]
        if description and self.hybrid:
            name,artifact,config,head = self.hybrid
            tokenizer,encoder,rdr = self.text_encoder
            cleaned = mask(normalize(description),RULES)
            openvino = config['mode'].startswith('ov_') and artifact['encoder']=='frozen'
            tokens = tokenizer(' '.join(rdr.word_segment(cleaned[:2500])),max_length=config['max_length'],
                               truncation=True,padding='max_length' if openvino else False,return_tensors='pt')
            x,c = Preprocessor.restore(artifact['preprocessor']).transform(raw)
            with torch.inference_mode():
                if openvino:
                    from ov_encoder import infer
                    pooled = torch.from_numpy(infer(encoder,tokens))
                else:
                    hidden = encoder(**tokens).last_hidden_state
                    weights = tokens['attention_mask'].unsqueeze(-1)
                    pooled = (hidden*weights).sum(1)/weights.sum(1).clamp_min(1)
                scaled = (pooled-artifact['text_center'])/artifact['text_scale']
                y = float(head(torch.from_numpy(x),torch.from_numpy(c),scaled)[0])
            response.update(hybrid_model=name,hybrid_vnd=math.exp(y*artifact['ystd']+artifact['ymean']))
        return response

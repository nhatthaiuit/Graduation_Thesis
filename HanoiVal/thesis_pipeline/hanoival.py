"""Local HanoiVal interface. The legacy dashboard remains a separate entry point."""
import argparse
from functools import cached_property, lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd
import torch

from predictor import CATEGORICAL, HERE, NUMERIC, ROOT, Predictor

UI = HERE / 'hanoival_ui'
METRICS = ['rmse_log', 'rmse_vnd', 'mae_vnd', 'mdape_pct', 'r2_log']
MODELS = ['linear', 'xgboost', 'lightgbm', 'catboost', 'kan', 'kan_phobert_full',
          'kan_phobert_finetuned_full', 'mlp_phobert_matched']
HOLDOUTS = ['temporal', 'central', 'near_central', 'new_urban', 'suburban']
SAFE_FIELDS = ['property_type', 'district', 'area', 'bedrooms', 'price_vnd']


def records(frame):
    return json.loads(frame.to_json(orient='records'))


class Research:
    @cached_property
    def listings(self):
        df = pd.read_csv(ROOT / 'Hanoi_Clean_Tabular (1).csv', usecols=SAFE_FIELDS + ['is_near_dup'])
        return df.loc[~df.is_near_dup.astype(bool), SAFE_FIELDS].dropna(subset=['price_vnd', 'area'])

    @cached_property
    def evidence(self):
        report = HERE / 'report'
        runs = pd.read_csv(report / 'text_experiments.csv')
        summary = runs[runs.experiment.eq('random') & runs.model.isin(MODELS)][['model', 'seed', *METRICS]]
        extra = HERE / 'results/supplementary/mlp_phobert_matched_random'
        mlp = pd.read_csv(extra / 'publication_metrics.csv').query("model == 'MLP'")
        summary = pd.concat([summary, mlp.assign(model='mlp_phobert_matched')[summary.columns]], ignore_index=True)
        if summary.duplicated(['model', 'seed']).any() or set(summary.model) != set(MODELS):
            raise ValueError('Benchmark không khớp danh sách mô hình.')
        h1 = pd.read_csv(HERE / 'results/h1_matched/random/paired_metrics.csv')
        paired = pd.read_csv(extra / 'publication_summary.csv').query("metric == 'rmse_log'").iloc[0].to_dict()
        holds = []
        for split in HOLDOUTS:
            path = HERE / 'results/text_models' / split / 'kan_phobert_finetuned_full'
            metric = json.loads((path / 'metrics_seed_42.json').read_text())
            cfg = json.loads((path / 'run_config.json').read_text())
            holds.append({'split': split, 'n': cfg['counts']['test'], **{m: metric[m] for m in METRICS}})
        replay = json.loads((HERE / 'results/checkpoint_replay.json').read_text())
        importance = pd.read_csv(HERE / 'results/shap/xgboost_importance.csv', index_col=0)
        split = pd.read_csv(ROOT / 'kan_hanoi/results/random/splits.csv', usecols=['split'])
        return {'runs': records(summary), 'h1': records(h1), 'batch_a': paired,
                'holdouts': holds, 'replay': {'checkpoints': sum(r['passed'] for r in replay), 'rows': sum(r['rows'] for r in replay)},
                'importance': records(importance.rename_axis('feature').reset_index()),
                'splits': {k: int(v) for k, v in split.split.value_counts().items()},
                'districts': sorted(self.listings.district.dropna().unique().tolist()),
                'types': sorted(self.listings.property_type.unique().tolist()), 'count': len(self.listings)}

    def filter(self, q):
        df = self.listings
        for key in ['district', 'property_type']:
            if q.get(key):
                df = df[df[key].eq(q[key])]
        for field, column, multiplier in [('price', 'price_vnd', 1e9), ('area', 'area', 1)]:
            for suffix, compare in [('min', pd.Series.ge), ('max', pd.Series.le)]:
                value = q.get(f'{field}_{suffix}')
                if value:
                    bound = float(value) * multiplier
                    if not math.isfinite(bound) or bound < 0:
                        raise ValueError('Khoảng lọc phải hữu hạn và không âm.')
                    df = df[compare(df[column], bound)]
        if q.get('q'):
            needle = q['q'][:80]
            df = df[df.district.str.contains(needle, case=False, regex=False, na=False) |
                    df.property_type.str.contains(needle, case=False, regex=False, na=False)]
        return df

    def explore(self, q):
        df = self.filter(q)
        page = max(1, min(3000, int(q.get('page', 1))))
        sort = q.get('sort', 'price_vnd')
        if sort not in SAFE_FIELDS:
            raise ValueError('Trường sắp xếp không hợp lệ.')
        page_size = 15
        df = df.sort_values(sort, ascending=q.get('dir') == 'asc', kind='stable')
        return {'rows': records(df.iloc[(page-1)*page_size:page*page_size]),
                'total': len(df), 'page': page, 'page_size': page_size}

    def analytics(self, q):
        df = self.filter(q)
        price = df.price_vnd / 1e9
        def histogram(values, bins, labels):
            counts, _ = np.histogram(values, bins=bins)
            return [{'label': label, 'value': int(n)} for label, n in zip(labels, counts)]
        groups = df.groupby('district').price_vnd.agg(['size', 'median']).sort_values('size', ascending=False)
        return {'count': len(df), 'median_price': float(price.median()) if len(df) else None,
                'median_area': float(df.area.median()) if len(df) else None,
                'price_hist': histogram(price, [0, 3, 5, 10, 20, 40, np.inf], ['<3', '3–5', '5–10', '10–20', '20–40', '40+']),
                'area_hist': histogram(df.area, [0, 40, 60, 80, 120, 200, np.inf], ['<40', '40–60', '60–80', '80–120', '120–200', '200+']),
                'district': records(groups.reset_index()),
                'types': [{'label': k, 'value': int(v)} for k,v in df.property_type.value_counts().items()]}


def serve(port=8766):
    torch.set_num_threads(2)
    predictor, research = Predictor(), Research()
    lock = Lock()
    setup = lru_cache(maxsize=1)(predictor.setup)
    def available():
        return {'baseline_ready': 'baseline' in predictor.__dict__,
                'text_ready': 'text_encoder' in predictor.__dict__, 'busy': lock.locked()}

    class Handler(BaseHTTPRequestHandler):
        def send(self, body, kind, status=200):
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(body)

        def reply(self, value, status=200):
            self.send(json.dumps(value, ensure_ascii=False, allow_nan=False).encode(), 'application/json; charset=utf-8', status)

        def do_GET(self):
            url = urlsplit(self.path)
            q = {k: v[-1] for k, v in parse_qs(url.query).items()}
            static = {'/': ('index.html','text/html'), '/style.css': ('style.css','text/css'),
                      **{f'/{p.name}': (p.name,'text/javascript') for p in UI.glob('*.js')}}
            try:
                if url.path in static:
                    name, kind = static[url.path]
                    return self.send((UI / name).read_bytes(), kind+'; charset=utf-8')
                if url.path == '/api/status':
                    return self.reply(available())
                if url.path == '/api/setup':
                    with lock:
                        value = setup()
                    demo = json.loads((ROOT / 'output/defense/DASHBOARD_DEMO_INPUTS.json').read_text(encoding='utf-8'))
                    return self.reply({**value, 'demo': demo})
                if url.path == '/api/research':
                    return self.reply(research.evidence)
                if url.path == '/api/analytics':
                    return self.reply(research.analytics(q))
                if url.path == '/api/listings':
                    return self.reply(research.explore(q))
                self.reply({'error':'Không tìm thấy đường dẫn.'},404)
            except (ValueError, TypeError) as error:
                self.reply({'error':str(error)},400)
            except Exception:
                self.log_error('Không đọc được tài nguyên của endpoint %s', url.path)
                self.reply({'error':'Không đọc được dữ liệu hoặc tài nguyên mô hình.'},503)

        def do_POST(self):
            if self.path not in ['/api/predict','/api/warmup']:
                return self.reply({'error':'Không tìm thấy API.'},404)
            try:
                if self.path == '/api/warmup':
                    with lock:
                        if not predictor.hybrid:
                            return self.reply({'error':'Không có checkpoint cho nhánh văn bản.'},503)
                        _ = predictor.text_encoder
                    return self.reply(available())
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 18000:
                    raise ValueError('Dữ liệu nhập phải nằm trong giới hạn 18 KB.')
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError('Dữ liệu nhập phải là một đối tượng JSON.')
                for field in NUMERIC+CATEGORICAL:
                    if field not in payload or payload[field] is None or str(payload[field]).strip()=='':
                        raise ValueError(f'Thiếu trường {field}.')
                if any(not isinstance(payload[k],str) for k in CATEGORICAL+['description'] if k in payload):
                    raise ValueError('Trường danh mục và mô tả phải là văn bản.')
                with lock:
                    result = predictor.predict(payload)
                self.reply(result)
            except (ValueError, TypeError, KeyError, OverflowError) as error:
                self.reply({'error':str(error)},400)
            except Exception:
                self.log_error('Không thực hiện được %s', self.path)
                self.reply({'error':'Không thực hiện được suy luận. Kiểm tra checkpoint và tài nguyên encoder.'},503)

    with ThreadingHTTPServer(('127.0.0.1', port), Handler) as server:
        print(f'HanoiVal AI · http://127.0.0.1:{server.server_port}', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8766)
    serve(parser.parse_args().port)

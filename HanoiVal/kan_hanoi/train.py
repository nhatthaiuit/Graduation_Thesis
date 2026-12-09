import argparse
import copy
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from data import read_data, split_data, Preprocessor
from model import HanoiKAN


def metrics(y, pred):
    out = {}
    for suffix, a, b in [('log', y, pred), ('vnd', np.exp(y), np.exp(pred))]:
        out['rmse_' + suffix] = float(np.sqrt(np.mean((a-b)**2)))
        out['mae_' + suffix] = float(np.mean(np.abs(a-b)))
        den = np.sum((a-a.mean())**2)
        out['r2_' + suffix] = float(1 - np.sum((a-b)**2) / den) if den > 0 else None
    out['mdape_pct'] = float(np.median(np.abs(np.expm1(pred-y))) * 100)
    return out


def predict(model, x, c, device):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(x[i:i+1024]).to(device),
                                     torch.from_numpy(c[i:i+1024]).to(device)).cpu().numpy()
                               for i in range(0, len(x), 1024)])


def run(args):
    torch.set_num_threads(args.threads)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    d, audit = read_data(args.data_dir)
    splits = split_data(d, args.split, 42, args.holdout)
    d[['id', 'group', 'property_type', 'geo_group', 'crawl_week']].assign(split=splits).to_csv(out/'splits.csv', index=False)
    audit['split_counts'] = pd.Series(splits).value_counts().to_dict()
    (out/'data_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    train, val, test = [d.loc[splits == s].copy() for s in ['train', 'val', 'test']]
    pre = Preprocessor().fit(train)
    (out/'preprocessor.json').write_text(json.dumps(pre.state(), ensure_ascii=False, indent=2), encoding='utf-8')
    arrays = [pre.transform(frame) for frame in [train, val, test]]
    ys = [frame.log_price.to_numpy(dtype='float64') for frame in [train, val, test]]
    mean, std = float(ys[0].mean()), float(ys[0].std())
    std = max(std, 1e-6)
    (out/'constant_baseline.json').write_text(json.dumps(metrics(ys[2], np.full_like(ys[2], np.median(ys[0]))), indent=2), encoding='utf-8')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = {'n_numeric': arrays[0][0].shape[1], 'category_sizes': [len(v)+1 for v in pre.vocabs],
              'hidden': args.hidden, 'grid_size': args.grid_size}
    all_metrics, all_segments, validation = [], [], []
    for seed in args.seeds:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        model = HanoiKAN(**config).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
        dataset = TensorDataset(torch.from_numpy(arrays[0][0]), torch.from_numpy(arrays[0][1]),
                                torch.tensor((ys[0]-mean)/std, dtype=torch.float32))
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(seed))
        best, best_state, stale, history = float('inf'), None, 0, []
        for epoch in range(1, args.epochs+1):
            model.train()
            losses = []
            for x, c, y in loader:
                optimizer.zero_grad(set_to_none=True)
                p = model(x.to(device), c.to(device))
                loss = torch.mean((p-y.to(device))**2) + args.spline_l1 * model.regularization()
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
                losses.append(loss.item())
            vp = predict(model, *arrays[1], device) * std + mean
            score = metrics(ys[1], vp)['rmse_log']
            history.append({'epoch': epoch, 'train_loss': float(np.mean(losses)), 'val_rmse_log': score})
            if score < best - 1e-5:
                best, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
                best_epoch = epoch
            else:
                stale += 1
            if epoch == 1 or epoch % 10 == 0:
                print(f'seed={seed} epoch={epoch} val_RMSE_log={score:.5f}', flush=True)
            if stale >= args.patience:
                break
        model.load_state_dict(best_state)
        checkpoint = {'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
                      'config': config, 'preprocessor': pre.state(), 'target_mean': mean, 'target_std': std,
                      'seed': seed, 'best_epoch': best_epoch, 'val_rmse_log': best}
        torch.save(checkpoint, out/f'kan_seed_{seed}.pt')
        pd.DataFrame(history).to_csv(out/f'history_seed_{seed}.csv', index=False)
        pred = predict(model.to(device), *arrays[2], device) * std + mean
        if not np.isfinite(pred).all():
            raise RuntimeError('Non-finite predictions')
        result = metrics(ys[2], pred)
        result.update(seed=seed, best_epoch=best_epoch, val_rmse_log=best)
        all_metrics.append(result)
        validation.append((best, seed))
        frame = test[['id', 'property_type', 'district', 'geo_group']].copy()
        frame['actual_log_price'] = ys[2]
        frame['predicted_log_price'] = pred
        frame['actual_price_vnd'] = np.exp(ys[2])
        frame['predicted_price_vnd'] = np.exp(pred)
        frame.to_csv(out/f'predictions_seed_{seed}.csv', index=False)
        # Compute luxury threshold from training targets, independently by property type.
        thresholds = train.groupby('property_type').price_vnd.apply(lambda a: a.quantile(.75) + 3*(a.quantile(.75)-a.quantile(.25)))
        frame['price_segment'] = np.where(frame.actual_price_vnd.to_numpy() > test.property_type.map(thresholds).to_numpy(), 'luxury', 'non_luxury')
        for col in ['property_type', 'district', 'geo_group', 'price_segment']:
            for name, sub in frame.groupby(col):
                all_segments.append({'seed': seed, 'dimension': col, 'segment': name, 'n': len(sub),
                                     **metrics(sub.actual_log_price.to_numpy(), sub.predicted_log_price.to_numpy())})
        print(json.dumps(result), flush=True)
    pd.DataFrame(all_metrics).to_csv(out/'metrics_by_seed.csv', index=False)
    pd.DataFrame(all_segments).to_csv(out/'segment_metrics.csv', index=False)
    summary = pd.DataFrame(all_metrics).drop(columns=['seed', 'best_epoch']).agg(['mean', 'std']).T
    summary.to_csv(out/'metrics_summary.csv')
    selected = min(validation)[1]
    (out/'selected_model.json').write_text(json.dumps({'seed': selected, 'checkpoint': f'kan_seed_{selected}.pt',
                                                       'selection': 'lowest validation RMSE_log, never test metrics'}, indent=2), encoding='utf-8')
    metadata = {'arguments': vars(args), 'device': str(device), 'torch': torch.__version__,
                'numpy': np.__version__, 'pandas': pd.__version__, 'parameters': sum(p.numel() for p in model.parameters()),
                'split_seed': 42, 'note': 'Five initialization/training seeds share a fixed test set.'}
    (out/'run_config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Selected by validation:', selected, '\n', summary.to_string(), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', default='.')
    p.add_argument('--output', default='kan_hanoi/results/random')
    p.add_argument('--split', choices=['random', 'temporal', 'geographic'], default='random')
    p.add_argument('--holdout', default='central', choices=['central', 'near_central', 'new_urban', 'suburban'])
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 52, 62, 72, 82])
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--hidden', nargs='+', type=int, default=[32, 16])
    p.add_argument('--grid-size', type=int, default=8)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--spline-l1', type=float, default=1e-5)
    p.add_argument('--threads', type=int, default=4)
    run(p.parse_args())

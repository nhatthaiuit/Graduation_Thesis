"""Run the stored-split text experiment matrix after embedding generation."""
import argparse
import subprocess
import sys
import time
from pathlib import Path
from common import ROOT, SEEDS, EXPERIMENTS


def run(script,*options):
    subprocess.run([sys.executable,str(ROOT/'thesis_pipeline'/script),*map(str,options)],cwd=ROOT,check=True)


def main(args):
    def wait_for(variants):
        deadline = time.monotonic()+args.wait_seconds
        cache = Path(args.cache)
        while missing := [variant for variant in variants if not (cache/f'{variant}.npz').exists()]:
            if time.monotonic()>=deadline:
                raise FileNotFoundError(f'Embedding cache unavailable for {missing}')
            time.sleep(10)

    if args.stage in ['all','main']:
        wait_for(['full'])
        run('train_multimodal.py','--cache',args.cache,'--threads',args.threads,'--resume','--experiment','random')
        run('report_thesis.py')
    if args.stage in ['all','heldout']:
        wait_for(['full'])
        for experiment in (name for name in EXPERIMENTS if name not in ('repository', 'random')):
            run('train_multimodal.py','--cache',args.cache,'--threads',args.threads,'--resume',
                '--experiment',experiment,'--families','phobert_mlp','kan_phobert','lightgbm_phobert','--seeds',42)
        run('report_thesis.py')
    if args.stage in ['all','ablation']:
        for variant in ['raw','numeric','price_area']:
            wait_for([variant])
            run('train_multimodal.py','--cache',args.cache,'--threads',args.threads,'--resume',
                '--experiment','random','--families','kan_phobert','--variants',variant,'--seeds',42)
            run('report_thesis.py')
    if args.fine_tune:
        run('finetune_phobert.py','--experiment','random','--threads',args.threads,'--seeds',*SEEDS)
    run('price_segments.py')
    run('report_thesis.py')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',default='thesis_pipeline/results/embeddings/int8_96_v2')
    p.add_argument('--stage',choices=['all','main','ablation','heldout'],default='all')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--wait-seconds',type=int,default=0)
    p.add_argument('--fine-tune',action='store_true')
    main(p.parse_args())

"""Add delayed coupling under the same strong instantaneous mixture used in the null."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from auditar_benchmark_v2 import BAND, FS, WINDOW, simulate_batch
from benchmark_v2 import bandpass_filter
from compare import METHODS, ordinal_scores

MIX = np.array([[.8, .2], [.7, .3]])
CONDITIONS = [('calibration_strong', 0., 1200), ('g0.4', .4, 800),
              ('g0.8', .8, 800), ('g1.2', 1.2, 800), ('g2', 2., 800)]


def generate(job):
    idx, (name, gain, n) = job
    rng = np.random.default_rng(np.random.SeedSequence([6369554, idx]))
    lags = np.arange(1,7)
    scores = []
    signed = []
    for start in range(0,n,80):
        x = simulate_batch(min(80,n-start),gain,rng,'exponential',delay_ms=16.)
        obs = bandpass_filter(MIX @ x,FS,*BAND)
        epochs = obs.reshape(len(x),2,-1,WINDOW).transpose(0,2,1,3)
        mag, direction, _ = ordinal_scores(epochs,lags)
        scores.append(mag[:,0])
        signed.append(direction[:,0])
    return name,(np.concatenate(scores),np.concatenate(signed))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('original_scores',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        groups=dict(pool.map(generate,enumerate(CONDITIONS)))
    with np.load(args.original_scores) as data:
        groups['test_strong_null']=(data['null_strong_mix_score'],data['null_strong_mix_direction'])
        calibration={'transferred':data['calibration_score'],'matched':groups['calibration_strong'][0]}
    args.output.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(33819)
    rows=[]
    for rule,cal in calibration.items():
        thresholds=np.quantile(cal,.95,axis=0)
        cal_ids=rng.integers(len(cal),size=(2000,len(cal)))
        cut=np.quantile(cal[cal_ids],.95,axis=1)
        null=groups['test_strong_null'][0]
        for group,(score,signed) in groups.items():
            if group=='calibration_strong':
                continue
            ids=rng.integers(len(score),size=(2000,len(score)))
            b=(score[ids]>cut[:,None]).mean(axis=1)
            for i,method in enumerate(METHODS):
                r=(score[:,i]>thresholds[i]).mean()
                low,high=np.quantile(b[:,i],[.025,.975])
                dl,dh=np.quantile(b[:,0]-b[:,i],[.025,.975])
                direction = signed[:,i] if i < 3 else None
                auc = roc_auc_score(np.r_[np.zeros(len(null)),np.ones(len(score))],
                                    np.r_[null[:,i],score[:,i]]) if group.startswith('g') else np.nan
                rows.append(dict(rule=rule,group=group,method=method,n=len(score),threshold=thresholds[i],
                                 rejection=r,low=low,high=high,diff_low=dl,diff_high=dh,auc=auc,
                                 correct_unconditional=(direction>0).mean() if direction is not None and group.startswith('g') else np.nan))
    pd.DataFrame(rows).to_csv(args.output/'strong_mixing.csv',index=False)
    archive={name+'_score':v[0] for name,v in groups.items()}
    archive.update({name+'_direction':v[1] for name,v in groups.items()})
    np.savez_compressed(args.output/'strong_mixing_scores.npz',**archive)


if __name__=='__main__':
    main()

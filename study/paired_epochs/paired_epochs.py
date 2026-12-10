"""Paired sensitivity analysis using the published EEGSourceSim inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import eegsourcesim_benchmark as sim

CONDITIONS = [('alpha', -20, [0, 1, 2]), ('beta', -10, [1])]
DESIGNS = ['15x4', '30x2', '15x2']
SEED = 943521

def score_record(x, band, pairs, rep):
    halves = x.reshape(15, 3, 2, 600).transpose(0, 2, 1, 3).reshape(30, 3, 600)
    # Choose one half per parent, alternating across parents and realizations.
    indices = 2*np.arange(15) + ((rep + np.arange(15)) % 2)
    return [sim.metric_scores(piece, band)[:, pairs].mean(axis=1)
            for piece in (x, halves, halves[indices])]

def one_head(args):
    archive, head, head_id, mar, reps = args
    with ZipFile(archive) as z:
        gain, cov, sensors = sim.load_anatomy(z, head)
    chol = np.linalg.cholesky(cov + 1e-8*np.eye(len(cov)))
    rows = []
    for rep in range(reps):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, head_id, rep]))
        src = sim.generate_sources(*mar, rng, 1200)
        randomized = sim.phase_matched_null(src, rng)
        full, null = gain @ src, gain @ randomized
        noise = sim.background_noise(chol, rng, 1200)
        power = sim.mean_power(full)
        null *= np.sqrt(power/sim.mean_power(null))
        noise_power = sim.mean_power(noise)
        for band, snr, pairs in CONDITIONS:
            scale = np.sqrt(10**(snr/10)*noise_power/power)
            a, b = [score_record(scale*signal[:, sensors]+noise[:, sensors], sim.BANDS[band], pairs, rep)
                    for signal in (full, null)]
            for design, pos, neg in zip(DESIGNS, a, b):
                for method, coupled, control in zip(sim.METRICS, pos, neg):
                    rows.append((head, rep, band, snr, design, method, coupled, control))
    return rows

def summarize(df, out):
    rows = []
    for key, group in df.groupby(['head', 'band', 'design', 'metric']):
        a, b = group.coupled.values, group.control.values
        auc = roc_auc_score(np.repeat([1, 0], len(a)), np.r_[a, b])
        rows.append((*key, auc))
    head = pd.DataFrame(rows, columns=['head','band','design','metric','auroc'])
    head.to_csv(out/'by_anatomy.csv', index=False)
    draws = np.random.default_rng(62741).integers(10, size=(20000, 10))
    outputs = []
    for band in ('alpha', 'beta'):
        mat = head[head.band==band].pivot(index='head',columns=['design','metric'],values='auroc')
        def record(label, x):
            lo, hi = np.quantile(x.values[draws].mean(axis=1), [.025,.975])
            outputs.append((band,label,x.mean(),lo,hi))
        def gap(d):
            return mat[d,'M_deb']-mat[d,'dwPLI']
        for design in DESIGNS:
            for method in sim.METRICS:
                record(design+' '+method, mat[design,method])
            record(design+' M_deb minus dwPLI',gap(design))
        for first, second in [('30x2','15x4'),('30x2','15x2')]:
            for method in sim.METRICS:
                record(first+' minus '+second+' '+method,mat[first,method]-mat[second,method])
            record(first+' minus '+second+' relative gap',gap(first)-gap(second))
    pd.DataFrame(outputs,columns=['band','estimate','value','lo','hi']).to_csv(out/'summary.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('signals', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--reps',type=int,default=80)
    p.add_argument('--workers',type=int,default=5)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with ZipFile(args.archive) as z:
        heads=sorted({f.split('/')[2] for f in z.namelist() if f.startswith('Dataset/FwdProject/') and f.endswith(sim.INVERSE)})
    assert len(heads)==10
    model=sim.load_mar(args.signals)['TS_connect']
    sim.test_ordinal_kernel()
    items=[(args.archive,h,j,model,args.reps) for j,h in enumerate(heads)]
    with ProcessPoolExecutor(args.workers) as pool:
        data=[row for batch in pool.map(one_head,items) for row in batch]
    df=pd.DataFrame(data,columns=['head','rep','band','snr','design','metric','coupled','control'])
    assert len(df)==args.reps*10*2*3*len(sim.METRICS) and np.isfinite(df[['coupled','control']]).all().all()
    df.to_csv(args.out/'paired_scores.csv',index=False)
    summarize(df,args.out)

"""Paired comparison of AMS and Rosário et al. (2015), equations 2–5."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.metrics import roc_auc_score

from auditar_benchmark_v2 import FS, F0, BAND, WINDOW, simulate_batch
import eegsourcesim_benchmark as eeg

METHODS = ('AMS', 'MS_Q', 'MS_Q_positive', 'MS_Q_pooled')
DIRECTIONS = ('AMS_signed', 'MS_q', 'MS_q_positive', 'MS_q_epoch_vote')
HOPF = (
    ('calibration', 1200, 0., 16.),
    ('null_matched', 1200, 0., 16.),
    ('null_strong_mix', 1200, 0., 16.),
    ('g0.4', 800, .4, 16.),
    ('g0.8', 800, .8, 16.),
    ('g1.2', 800, 1.2, 16.),
    ('g1.6', 800, 1.6, 16.),
    ('g2', 800, 2., 16.),
    ('g2_delay8ms', 400, 2., 8.),
    ('g2_delay24ms', 400, 2., 24.),
)

def ordinal_scores(epochs, lags):
    """Epoch axis is -3, channel axis -2, and time is the last axis."""
    a, b, c = epochs[..., :-2], epochs[..., 1:-1], epochs[..., 2:]
    if np.any((a == b) | (a == c) | (b == c)):
        raise ValueError('Expected continuous simulation with no tied ordinal samples.')
    m = (a < b).astype(np.uint8) + 2*(b < c) + 4*(a < c)
    n = m.shape[-1]
    i, j = np.triu_indices(m.shape[-2], 1)
    forward, reverse = [], []
    for lag in lags:
        early, late = eeg.bit_planes(m[..., :-lag]), eeg.bit_planes(m[..., lag:])
        f = early[0][..., i, :] ^ late[0][..., j, :]
        r = early[0][..., j, :] ^ late[0][..., i, :]
        for bit in (1, 2):
            f |= early[bit][..., i, :] ^ late[bit][..., j, :]
            r |= early[bit][..., j, :] ^ late[bit][..., i, :]
        forward.append(n - lag - np.bitwise_count(f).sum(axis=-1, dtype=np.int64))
        reverse.append(n - lag - np.bitwise_count(r).sum(axis=-1, dtype=np.int64))
    f, r = np.stack(forward, axis=-1), np.stack(reverse, axis=-1)
    curve = (f-r)/(n-np.asarray(lags))
    k = curve.shape[-3]
    summed = curve.sum(axis=-3)
    energy = ((summed**2-(curve**2).sum(axis=-3))/(k*(k-1))).mean(axis=-1)

    # Original coincidence counts, with all possible motifs as the Q denominator.
    zero = np.count_nonzero(m[..., i, :] == m[..., j, :], axis=-1)[..., None]
    f0, r0 = np.concatenate((zero, f), axis=-1), np.concatenate((zero, r), axis=-1)
    q_strength = np.maximum(f0.max(axis=-1), r0.max(axis=-1)).mean(axis=-2)/n
    q_strength_positive = np.maximum(f.max(axis=-1), r.max(axis=-1)).mean(axis=-2)/n
    pooled_f, pooled_r = f0.sum(axis=-3).max(axis=-1), r0.sum(axis=-3).max(axis=-1)
    q_pooled = np.maximum(pooled_f, pooled_r)/(k*n)
    q_direction_positive = np.sign(f.sum(axis=-3).max(axis=-1)-r.sum(axis=-3).max(axis=-1))
    q_vote = np.sign(np.sign(f0.max(axis=-1)-r0.max(axis=-1)).sum(axis=-2))
    strength = np.stack((energy, q_strength, q_strength_positive, q_pooled), axis=-1)
    direction = np.stack((summed.mean(axis=-1)/k, np.sign(pooled_f-pooled_r),
                          q_direction_positive, q_vote), axis=-1)
    return strength, direction, curve.mean(axis=-3)

def self_check():
    from benchmark_v2 import pair_ordinal_metrics
    from itertools import permutations
    rng = np.random.default_rng(815)
    x = rng.normal(size=(5, 2, 97))
    lags = np.arange(1, 7)
    magn, signed, curve = ordinal_scores(x, lags)
    ref, ref_sign, ref_curve, _ = pair_ordinal_metrics(x, FS, F0, lags=lags)
    np.testing.assert_allclose([magn[0, 0], signed[0, 0]], [ref, ref_sign], atol=1e-15)
    np.testing.assert_allclose(curve[0], ref_curve, atol=1e-15)
    _, rev, rev_curve = ordinal_scores(x[:, ::-1], lags)
    np.testing.assert_allclose(rev, -signed, atol=1e-15)
    np.testing.assert_allclose(rev_curve, -curve, atol=1e-15)

    codes = {order: n for n, order in enumerate(permutations(range(3)))}
    names = [[[codes[tuple(np.argsort(s[t:t+3]))] for t in range(len(s)-2)]
              for s in epoch] for epoch in x]
    forward, reverse = np.array([[[sum(y[t] == z[t+lag] for t in range(len(y)-lag))
                                   for lag in range(7)] for y,z in ((a,b),(b,a))]
                                  for a,b in names]).transpose(1, 0, 2)
    expected_q = np.maximum(forward.max(axis=1), reverse.max(axis=1)).mean()/len(names[0][0])
    expected_dir = np.sign(forward.sum(axis=0).max()-reverse.sum(axis=0).max())
    np.testing.assert_allclose(magn[0, 1], expected_q)
    assert signed[0, 1] == expected_dir
    identical = np.repeat(x[:, :1], 2, axis=1)
    amp, direct, _ = ordinal_scores(identical, lags)
    assert amp[0, 0] == 0 and amp[0, 1] == 1 and np.all(direct == 0)

def hopf_job(item):
    from auditar_benchmark_v2 import simulate_batch
    from benchmark_v2 import bandpass_filter
    idx, (name, count, gain, delay_ms) = item
    rng = np.random.default_rng(np.random.SeedSequence([2360481, idx]))
    directions_rng = np.random.default_rng(np.random.SeedSequence([2360482, idx]))
    lags = np.arange(1, 7)
    strength, signed, curves, truth = [], [], [], []
    for start in range(0, count, 80):
        n = min(80, count-start)
        source = simulate_batch(n, gain, rng, 'exponential', delay_ms=delay_ms)
        if name == 'null_strong_mix':
            sensors = np.einsum('ij,bjt->bit', [[.8, .2], [.7, .3]], source)
        else:
            sensors = .85*source + .15*source[:, ::-1]
        swapped = directions_rng.random(n) < .5
        sensors[swapped] = sensors[swapped, ::-1]
        x = bandpass_filter(sensors, FS, *BAND)
        epochs = x.reshape(n, 2, -1, WINDOW).transpose(0, 2, 1, 3)
        a, b, c = ordinal_scores(epochs, lags)
        strength.append(a[:, 0])
        signed.append(b[:, 0])
        curves.append(c[:, 0])
        truth.append(np.where(swapped, -1, 1) if gain > 0 else np.zeros(n, dtype=int))
    result = [np.concatenate(s) for s in (strength, signed, curves, truth)]
    print(name, count, flush=True)
    return name, result

def hopf_summary(out, results):
    rng = np.random.default_rng(123095)
    cal = results['calibration'][0]
    cut = np.quantile(cal, .95, axis=0)
    test = results['null_matched'][0]
    order = 2400
    cal_ids = rng.integers(len(cal), size=(order, len(cal)))
    boot_cut = np.quantile(cal[cal_ids], .95, axis=1)
    records = []
    directions = []
    raw = {}
    for name, (score, signed, curve, sign) in results.items():
        raw.update({f'{name}_score': score, f'{name}_direction': signed,
                    f'{name}_curve': curve, f'{name}_truth': sign})
        if name == 'calibration':
            continue
        ids = rng.integers(len(score), size=(order, len(score)))
        rate = (score > cut).mean(axis=0)
        boot = (score[ids] > boot_cut[:, None]).mean(axis=1)
        for i, method in enumerate(METHODS):
            low, high = np.quantile(boot[:, i], [.025, .975])
            dl, dh = np.quantile(boot[:, 0]-boot[:, i], [.025, .975])
            auc = (roc_auc_score(np.r_[np.zeros(len(test)), np.ones(len(score))],
                                 np.r_[test[:, i], score[:, i]]) if np.any(sign) else None)
            records.append(dict(condition=name, n=len(score), method=method,
                                threshold=cut[i], rejection=rate[i], low=low, high=high,
                                AMS_minus_method=rate[0]-rate[i], diff_low=dl, diff_high=dh, auc=auc))
        observed = np.sign(signed)
        # Ties count as errors in the primary unconditional direction score.
        correct = observed*sign[:, None] == 1
        dboot = correct[ids].mean(axis=1)
        for i, metric in enumerate(DIRECTIONS):
            dif = dboot[:, 0]-dboot[:, i]
            lo, hi = np.quantile(dif, [.025, .975])
            directions.append(dict(condition=name, method=metric, n=len(score),
                                   correct=correct[:, i].mean() if np.any(sign) else None,
                                   wrong=(observed[:, i]*sign == -1).mean() if np.any(sign) else None,
                                   abstain=(observed[:, i] == 0).mean(),
                                   AMS_minus_method=correct[:, 0].mean()-correct[:, i].mean() if np.any(sign) else None,
                                   diff_low=lo if np.any(sign) else None, diff_high=hi if np.any(sign) else None))
    pd.DataFrame(records).to_csv(out/'hopf_detection.csv', index=False)
    pd.DataFrame(directions).to_csv(out/'hopf_direction.csv', index=False)
    np.savez_compressed(out/'hopf_scores.npz', **raw)

def eeg_head(item):
    path, head, index, models, reps = item
    with ZipFile(path) as archive:
        gain, cov, scalp = eeg.load_anatomy(archive, head)
    chol = np.linalg.cholesky(cov + 1e-8*np.eye(len(cov)))
    rows = []
    for duration in (4, 2):
        window = duration*eeg.FS
        for rep in range(reps):
            rng = np.random.default_rng(np.random.SeedSequence([eeg.SEED,index,rep,duration]))
            sources = eeg.generate_sources(*models['TS_connect'], rng, window)
            null_sources = eeg.phase_matched_null(sources, rng)
            connected, null = gain @ sources, gain @ null_sources
            noise = eeg.background_noise(chol, rng, window)
            p = eeg.mean_power(connected)
            null *= np.sqrt(p/eeg.mean_power(null))
            pn = eeg.mean_power(noise)
            for snr in eeg.SNRS:
                g = np.sqrt(10**(snr/10)*pn/p)
                pair = np.stack((g*connected[:, scalp] + noise[:, scalp],
                                 g*null[:, scalp] + noise[:, scalp]))
                pair -= pair.mean(axis=-1, keepdims=True)
                for band, (lo, hi, center) in eeg.BANDS.items():
                    lags = np.arange(max(1, int(np.ceil(.05*eeg.FS/center))),
                                     int(np.floor(.25*eeg.FS/center))+1)
                    filt = signal.sosfiltfilt(signal.butter(4,[lo,hi],fs=eeg.FS,btype='bandpass',output='sos'),
                                               pair, axis=-1)
                    magn = ordinal_scores(filt, lags)[0]
                    select = [0,1,2] if band == 'alpha' else [1]
                    for m, (a,b) in zip(METHODS, magn[:,select,:].mean(axis=1).T):
                        rows.append(dict(head=head, rep=rep, epoch_seconds=duration, snr_db=snr,
                                         band=band, method=m, connected=a, null=b))
    print(head, reps, flush=True)
    return rows

def eeg_summary(out, rows, old):
    scores = pd.DataFrame(rows)
    if old is not None:
        original = pd.read_csv(old)
        select = ((original.band == 'alpha') & (original.target == 'network') |
                  (original.band == 'beta') & (original.target == 'V1d-TO1'))
        original = original[select & (original.metric == 'M_deb')]
        keys = ['head','rep','epoch_seconds','band','snr_db']
        comp = scores[scores.method == 'AMS'].merge(original, on=keys)
        assert len(comp) == sum(scores.method == 'AMS'), 'Missing reference scores'
        np.testing.assert_allclose(comp[['connected_x','null_x']], comp[['connected_y','null_y']], rtol=0, atol=1e-12)
    scores.to_csv(out/'eegsourcesim_scores.csv.gz', index=False, compression='gzip')
    by_head = []
    for key, h in scores.groupby(['band','epoch_seconds','snr_db','head','method']):
        auc = roc_auc_score(np.r_[np.ones(len(h)),np.zeros(len(h))], np.r_[h.connected,h.null])
        by_head.append([*key, auc])
    by_head = pd.DataFrame(by_head, columns=['band','epoch_seconds','snr_db','head','method','auc'])
    by_head.to_csv(out/'eegsourcesim_by_head.csv', index=False)
    out_rows = []
    rng = np.random.default_rng(98012)
    for condition, g in by_head.groupby(['band','epoch_seconds','snr_db']):
        table = g.pivot(index='head',columns='method',values='auc')
        n = len(table)
        ids = rng.integers(n, size=(12000,n))
        for method in METHODS:
            d = (table['AMS']-table[method]).to_numpy()
            low, high = np.quantile(d[ids].mean(axis=1), [.025,.975])
            out_rows.append([*condition, method, n, table[method].mean(), d.mean(), low, high])
    pd.DataFrame(out_rows, columns=['band','epoch_seconds','snr_db','method','heads','auc',
                                    'AMS_minus_method','diff_low','diff_high']).to_csv(out/'eegsourcesim_summary.csv', index=False)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('part', choices=['hopf','eeg'])
    p.add_argument('out', type=Path)
    p.add_argument('--dataset', type=Path)
    p.add_argument('--signals', type=Path)
    p.add_argument('--reference-scores', type=Path)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--reps', type=int, default=40)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    self_check()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.part == 'hopf':
            hopf_summary(args.out, dict(pool.map(hopf_job, enumerate(HOPF))))
        else:
            with ZipFile(args.dataset) as z:
                heads = sorted({f.split('/')[2] for f in z.namelist()
                                if f.startswith('Dataset/FwdProject/') and f.endswith(eeg.INVERSE)})
            assert len(heads) == 10
            models = eeg.load_mar(args.signals)
            tasks = [(args.dataset,h,i,models,args.reps) for i,h in enumerate(heads)]
            eeg_summary(args.out, [row for head in pool.map(eeg_head,tasks) for row in head], args.reference_scores)

if __name__ == '__main__':
    main()

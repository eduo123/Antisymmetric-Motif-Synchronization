"""Independent calibration and preprocessing audit of the project's synthetic benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from benchmark_v2 import (bandpass_filter, pair_ordinal_metrics, pair_spectral_metrics,
                          segment_epochs, simulate_hopf_pair)


FS = 250.0
F0 = 10.0
BAND = (8.0, 13.0)
SAMPLES = int(60 * FS)
WINDOW = int(4 * FS)
G = (0.4, 0.8, 1.2, 1.6, 2.0)
METHODS = ('M_deb', '|imCOH|', 'dwPLI', '|PSI|')
PIPELINES = ('v2', 'both_filtered', 'both_broadband', 'v2_strict_lags')
STRICT_LAGS = np.arange(int(np.ceil(.05 * FS / F0)), int(np.floor(.25 * FS / F0)) + 1)
INTEGRATORS = ('euler_v2', 'exponential')


def simulate_batch(count, strength, rng, integrator, samples=SAMPLES, substeps=1, delay_ms=15.):
    """Vectorized replicates of the v2 SDE, with an exact-linear alternative."""
    dt = 1 / (FS * substeps)
    a = -2.5
    drift = a + 2j * np.pi * F0
    delay = round(delay_ms * .001 * FS) * substeps
    burn = int(2 * FS) * substeps
    total = samples * substeps + burn
    if integrator == 'euler_v2':
        update = dt
        noise_scale = np.sqrt(dt)
    else:
        update = np.expm1(drift * dt) / drift
        noise_scale = np.sqrt(np.expm1(2 * a * dt) / (2 * a))
    noise = [noise_scale * (rng.standard_normal((total, count)) +
                            1j * rng.standard_normal((total, count))) for _ in range(2)]
    z0, z1 = [np.zeros((total, count), dtype=np.complex128) for _ in range(2)]
    for step in range(1, total):
        old0, old1 = z0[step - 1], z1[step - 1]
        past0 = z0[step - 1 - delay] if step > delay else 0.0
        z0[step] = old0 + update * (drift * old0 - (old0.real**2 + old0.imag**2) * old0) + noise[0][step]
        z1[step] = old1 + update * (drift * old1 - (old1.real**2 + old1.imag**2) * old1 +
                                    strength * past0) + noise[1][step]
    return np.stack([z0[burn::substeps].real.T, z1[burn::substeps].real.T], axis=1)


def spectral_scores(epochs):
    _, im, wpli, psi = pair_spectral_metrics(epochs, FS, *BAND)
    return im, wpli, abs(psi)


def all_scores(recording):
    raw = segment_epochs(recording, WINDOW)
    filtered = segment_epochs(bandpass_filter(recording, FS, *BAND), WINDOW)
    ordinal_filtered = pair_ordinal_metrics(filtered, FS, F0)[0]
    ordinal_raw = pair_ordinal_metrics(raw, FS, F0)[0]
    ordinal_strict = pair_ordinal_metrics(filtered, FS, F0, lags=STRICT_LAGS)[0]
    spec_raw = spectral_scores(raw)
    spec_filtered = spectral_scores(filtered)
    return np.array([(ordinal_filtered, *spec_raw), (ordinal_filtered, *spec_filtered),
                     (ordinal_raw, *spec_raw), (ordinal_strict, *spec_raw)])


def generate(count, strength, integrator, rng, batch_size):
    scores = np.empty((count, len(PIPELINES), len(METHODS)))
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        source = simulate_batch(stop - start, strength, rng, integrator)
        mixed = .85 * source + .15 * source[:, ::-1]
        scores[start:stop] = np.stack([all_scores(recording) for recording in mixed])
    return scores


def bootstrap_exceedance(calibration, tests, count, rng):
    thresholds = np.quantile(calibration, .95, axis=0)
    point = np.stack([(values > thresholds).mean(axis=0) for values in tests])
    boot = np.empty((count, *point.shape))
    for start in range(0, count, 40):
        width = min(40, count - start)
        idx_cal = rng.integers(len(calibration), size=(width, len(calibration)))
        cutoffs = np.quantile(calibration[idx_cal], .95, axis=1)
        for condition, values in enumerate(tests):
            idx_test = rng.integers(len(values), size=(width, len(values)))
            boot[start:start+width, condition] = (values[idx_test] > cutoffs[:, None]).mean(axis=1)
    return thresholds, point, boot


def interval(point, values):
    return {'estimate': float(point), 'ci95': np.quantile(values, [.025, .975]).tolist()}


def detection(args, integrator, rng):
    groups = {'calibrate': (args.null, 0.0), 'null_test': (args.null, 0.0)}
    groups.update({f'g{strength:g}': (args.alt, strength) for strength in G})
    cache = args.out / f'scores_{integrator}.npz'
    if cache.exists():
        with np.load(cache) as stored:
            if stored['calibrate'].shape[0] == args.null and stored['g0.4'].shape[0] == args.alt:
                return {key: stored[key] for key in groups}
    scores = {}
    for name, (n, strength) in groups.items():
        scores[name] = generate(n, strength, integrator, rng, args.batch)
        print(f'{integrator} {name}: completed {n}', flush=True)
    np.savez_compressed(cache, **scores)
    return scores


def summarize_detection(scores, count, rng):
    conditions = ['null_test', *[f'g{g:g}' for g in G]]
    samples = [scores[key] for key in conditions]
    thresholds, points, resampling = bootstrap_exceedance(scores['calibrate'], samples, count, rng)
    report = {}
    for p, pipeline in enumerate(PIPELINES):
        report[pipeline] = {}
        for i, (condition, values) in enumerate(zip(conditions, samples)):
            entry = report[pipeline][condition] = {}
            for m, label in enumerate(METHODS):
                obs = points[i, p, m]
                entry[label] = interval(obs, resampling[:, i, p, m])
                entry[label]['threshold'] = float(thresholds[p, m])
                if i == 0:
                    exact = binomtest(round(obs * len(values)), len(values)).proportion_ci()
                    entry[label]['fpr_fixed_threshold_ci95'] = [exact.low, exact.high]
                else:
                    ref = scores['null_test'][:, p, m]
                    truth = np.r_[np.zeros(len(ref)), np.ones(len(values))]
                    entry[label]['auc'] = float(roc_auc_score(truth, np.r_[ref, values[:, p, m]]))
            entry['paired_M_deb_minus_each'] = {
                label: interval(points[i, p, 0]-points[i, p, m],
                                resampling[:, i, p, 0]-resampling[:, i, p, m])
                for m, label in enumerate(METHODS) if m > 0}
    return report


def stress(args, rng):
    clean = np.empty((args.stress, len(PIPELINES), len(METHODS)))
    dirty = np.empty_like(clean)
    for start in range(0, args.stress, args.batch):
        size = min(args.batch, args.stress-start)
        simulated = simulate_batch(size, 2.5, rng, 'euler_v2')
        for idx, x in enumerate(simulated, start):
            altered = x.copy()
            altered[0] = np.sinh(3 * x[0] / x[0].std())
            spikes = rng.choice(SAMPLES, size=int(.01*SAMPLES), replace=False)
            altered[1, spikes] += rng.choice([-1., 1.], size=len(spikes)) * 100 * x[1].std()
            clean[idx], dirty[idx] = all_scores(x), all_scores(altered)
    # The original stress test used filtered clean A and broadband contaminated A.
    dirty[:, 0, 0] = dirty[:, 2, 0]
    np.savez_compressed(args.out / 'scores_stress.npz', clean=clean, contaminated=dirty)
    choices = rng.integers(args.stress, size=(args.bootstrap, args.stress))
    ratio = dirty.mean(axis=0) / clean.mean(axis=0)
    boot = dirty[choices].mean(axis=1) / clean[choices].mean(axis=1)
    return {pipeline: {name: {**interval(ratio[p, m], boot[:, p, m]),
                              'clean_score_mean': float(clean[:, p, m].mean()),
                              'contaminated_score_mean': float(dirty[:, p, m].mean())}
                       for m, name in enumerate(METHODS)}
            for p, pipeline in enumerate(PIPELINES[:3])}


def test_generator():
    reference = simulate_hopf_pair(1500, FS, g=.8, rng=np.random.default_rng(88))
    batched = simulate_batch(1, .8, np.random.default_rng(88), 'euler_v2', samples=1500)[0]
    np.testing.assert_allclose(reference, batched, atol=1e-11, rtol=1e-11)


def run(args):
    test_generator()
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = iter(np.random.SeedSequence(503994).spawn(5))
    out = {'design': {'n_calibration': args.null, 'n_null_test': args.null, 'n_per_g': args.alt,
                      'n_stress': args.stress, 'bootstrap': args.bootstrap,
                      'nominal_fpr': .05, 'strict_lags_samples': STRICT_LAGS.tolist(),
                      'euler_linear_radius': abs(1+(-2.5+2j*np.pi*F0)/FS),
                      'exact_linear_radius': float(np.exp(-2.5/FS))}}
    for integrator in INTEGRATORS:
        scores = detection(args, integrator, np.random.default_rng(next(seeds)))
        out[integrator] = summarize_detection(scores, args.bootstrap, np.random.default_rng(next(seeds)))
        (args.out/'audit_partial.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    out['stress_retention'] = stress(args, np.random.default_rng(next(seeds)))
    (args.out/'auditoria_resultados.json').write_text(json.dumps(out, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--null', type=int, default=2000)
    parser.add_argument('--alt', type=int, default=1200)
    parser.add_argument('--stress', type=int, default=400)
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--batch', type=int, default=100)
    run(parser.parse_args())

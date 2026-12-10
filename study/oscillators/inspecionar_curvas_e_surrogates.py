"""Record diagnostics missing from the published v2 summary during faithful replay."""

import argparse
import json
import os
from pathlib import Path

import matplotlib
import numpy as np

import benchmark_v2 as v2

matplotlib.use('Agg')


def run(out):
    abs_lag_curves, surrogate_scores, spectral_errors = [], [], []
    original_ordinal = v2.pair_ordinal_metrics
    original_surrogate = v2.common_phase_surrogate

    def record_lag_curve(*args, **kwargs):
        result = original_ordinal(*args, **kwargs)
        if len(result[3]) == 25:
            abs_lag_curves.append(result[2].tolist())
        return result

    def record_surrogate(data, rng):
        control = original_surrogate(data, rng)
        a, b = (np.fft.rfft(x, axis=-1) for x in (data, control))
        a_cross, b_cross = a[0] * a[1].conj(), b[0] * b[1].conj()
        spectral_errors.append(float(np.max(np.abs(a_cross-b_cross)) / np.max(np.abs(a_cross))))
        surrogate_scores.append([v2.pair_spectral_metrics(v2.segment_epochs(x, 1000), 250, 8, 13)
                                 for x in (data, control)])
        return control

    v2.pair_ordinal_metrics = record_lag_curve
    v2.common_phase_surrogate = record_surrogate
    os.chdir(out)
    v2.run_benchmark_v2(seed=2026)
    curves = np.array(abs_lag_curves).reshape(3, 40, 25).mean(axis=1)
    lags = 4*np.arange(1, 26)
    zero_crossings = {}
    for delay, curve in zip([10, 15, 25], curves):
        i = np.flatnonzero((curve[:-1] > 0) & (curve[1:] < 0))[0]
        zero_crossings[str(delay)] = float(lags[i] + 4*curve[i]/(curve[i]-curve[i+1]))

    scores = np.array(surrogate_scores).reshape(6, 50, 2, 4)
    differences = scores[:, :, 1] - scores[:, :, 0]
    pooled_sd = np.sqrt((scores[:, :, 0].var(axis=1, ddof=1) + scores[:, :, 1].var(axis=1, ddof=1))/2)
    report = {'lags_ms': lags.tolist(), 'mean_A_curves': curves.tolist(),
              'first_positive_to_negative_crossing_ms': zero_crossings,
              'surrogate_full_recording_relative_cross_spectrum_error': max(spectral_errors),
              'surrogate_tapered_epoch_comparisons': {},
              'metric_columns': ['signed_imcoh', 'abs_imcoh', 'dwpli', 'psi']}
    for tau in range(1, 7):
        report['surrogate_tapered_epoch_comparisons'][str(tau)] = {
            'original': scores[tau-1, :, 0].mean(axis=0).tolist(),
            'surrogate': scores[tau-1, :, 1].mean(axis=0).tolist(),
            'pooled_Cohen_d_surrogate_minus_original': (differences[tau-1].mean(axis=0)/pooled_sd[tau-1]).tolist(),
        }
    Path('diagnosticos_B_E2.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run(args.out.resolve())

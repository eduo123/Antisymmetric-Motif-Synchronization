"""Diagnostic replication at smaller integration steps and the same recorded rate."""

import argparse
import json
from pathlib import Path

import numpy as np

from auditar_benchmark_v2 import METHODS, all_scores, bootstrap_exceedance, interval, simulate_batch


def sample(count, g, substeps, rng):
    rows = []
    for start in range(0, count, 50):
        size = min(50, count-start)
        data = simulate_batch(size, g, rng, 'exponential', substeps=substeps)
        mixed = .85 * data + .15 * data[:, ::-1]
        rows.extend(all_scores(row)[0] for row in mixed)
    return np.stack(rows)


def run(out, count):
    seed = iter(np.random.SeedSequence(877899).spawn(8))
    summary = {'n_per_split': count, 'g': .8, 'observed_fs': 250, 'delay_ms': 16}
    for substeps in (2, 4):
        calibration, null, linked = [sample(count, g, substeps, np.random.default_rng(next(seed)))
                                     for g in (0., 0., .8)]
        cutoffs, scores, boot = bootstrap_exceedance(calibration, [null, linked], 2000,
                                                     np.random.default_rng(next(seed)))
        summary[str(substeps*250)] = {
            name: {**interval(scores[1, m], boot[:, 1, m]), 'fpr': float(scores[0, m]),
                   'threshold': float(cutoffs[m])} for m, name in enumerate(METHODS)}
        summary[str(substeps*250)]['paired_M_deb_minus_dwPLI'] = interval(scores[1, 0]-scores[1, 2],
                                                                         boot[:, 1, 0]-boot[:, 1, 2])
        print('Integration rate', substeps*250, summary[str(substeps*250)], flush=True)
    out.write_text(json.dumps(summary, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--count', type=int, default=700)
    args = parser.parse_args()
    run(args.output, args.count)

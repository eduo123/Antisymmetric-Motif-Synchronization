"""Produce sensor benchmark summaries and figures from the per-realization scores."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from eegsourcesim_benchmark import BANDS, METRICS, TARGETS, write_csv


COLORS = {'M_deb': '#143a92', 'abs_imCOH': '#a8383e', 'wPLI': '#087d70',
          'dwPLI': '#a36a13', 'abs_PSI': '#68447d'}
STYLES = {'M_deb': '-', 'abs_imCOH': '-.', 'wPLI': '--', 'dwPLI': '-', 'abs_PSI': ':'}
LABELS = {'M_deb': r'$M_{\mathrm{deb}}$', 'abs_imCOH': '|imCOH|', 'wPLI': 'wPLI',
          'dwPLI': 'dwPLI', 'abs_PSI': '|PSI|'}
PRIMARY = {'alpha': 'network', 'beta': 'V1d-TO1'}


def load_scores(path):
    grouped = defaultdict(lambda: defaultdict(list))
    with path.open(newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            key = (int(r['epoch_seconds']), r['band'], int(r['snr_db']), r['target'], r['metric'])
            grouped[key][r['head']].append((int(r['rep']), float(r['connected']), float(r['null'])))
    return grouped


def evaluate(group, heads, n_reps):
    arrays = np.array([sorted(group[h]) for h in heads])
    assert arrays.shape == (len(heads), n_reps, 3)
    np.testing.assert_array_equal(arrays[..., 0], np.tile(np.arange(n_reps), (len(heads), 1)))
    connected, null = arrays[..., 1], arrays[..., 2]
    if not (np.isfinite(connected).all() and np.isfinite(null).all()):
        raise ValueError('Encountered a non-finite sensor score')
    y = np.r_[np.ones(n_reps), np.zeros(n_reps)]
    auc = np.array([roc_auc_score(y, np.r_[a, b]) for a, b in zip(connected, null)])
    paired = ((connected > null)+(connected == null)*.5).mean(axis=1)
    thresholds = np.array([np.quantile(np.delete(null, i, axis=0), .95, method='higher') for i in range(len(heads))])
    fpr = (null > thresholds[:, None]).mean(axis=1)
    tpr = (connected > thresholds[:, None]).mean(axis=1)
    return dict(auroc=auc, paired_win_rate=paired, tpr=tpr, fpr=fpr)


def stats(x, draws):
    lo, hi = np.quantile(x[draws].mean(axis=1), [.025, .975])
    return float(x.mean()), float(lo), float(hi)


def plot_results(out, evaluated, snrs, draws):
    plt.rcParams.update({'font.size': 10, 'axes.titleweight': 'bold',
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, axs = plt.subplots(2, 2, sharex=True, figsize=(10, 7), layout='constrained')
    for col, band in enumerate(BANDS):
        for row, duration in enumerate((4, 2)):
            ax = axs[row, col]
            ax.axhline(.5, color='.48', lw=.9, ls='--')
            ax.axvline(-10, color='.77', lw=.8, ls=':')
            for metric in METRICS:
                estimates = [stats(evaluated[duration, band, snr, PRIMARY[band], metric]['auroc'], draws)
                             for snr in snrs]
                mean, lo, hi = np.array(estimates).T
                ax.plot(snrs, mean, STYLES[metric], color=COLORS[metric], lw=2, marker='o', ms=3,
                        label=LABELS[metric])
                if metric in ('M_deb', 'dwPLI'):
                    ax.fill_between(snrs, lo, hi, color=COLORS[metric], alpha=.12, lw=0)
            ax.set_ylim(.35, 1.01)
            ax.set_xticks(snrs)
            band_label = 'Alpha (6–12 Hz), three scalp pairs' if band == 'alpha' else 'Beta (17–24 Hz), one scalp pair'
            ax.set_title(f'{band_label} · {duration} s', loc='left', fontsize=10)
            ax.grid(axis='y', alpha=.18)
            if row == 1:
                ax.set_xlabel('Broadband scalp SNR (dB)')
            if col == 0:
                ax.set_ylabel('AUROC')
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=5, fontsize=9, loc='outside lower center')
    fig.suptitle('EEGSourceSim scalp benchmark', fontsize=15, fontweight='bold')
    for ext in ('png', 'pdf'):
        fig.savefig(out/f'eegsourcesim_auroc.{ext}', dpi=220)
    plt.close(fig)


def plot_example(out, fs):
    with np.load(out/'example_epoch.npz') as x:
        time = np.arange(fs)/fs
        channels = x['channels_1based']
        fig, axs = plt.subplots(1, 3, sharex=True, figsize=(10, 3.1), layout='constrained')
        cases = [('source', 'Simulated cortical activity'), ('sensor', 'Connected scalp, −10 dB'),
                 ('sensor_null', 'Phase-randomized scalp, −10 dB')]
        for ax, (key, title) in zip(axs, cases):
            series = x[key]
            scale = np.std(x['source' if key == 'source' else 'sensor'], axis=1)
            for j, y in enumerate(series[:, :fs]/scale[:, None]):
                label = TARGETS[j] if key == 'source' else f'EGI {channels[j]}'
                ax.plot(time, y - j*7, lw=.9, label=label)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel('Time (s)')
            ax.set_yticks([])
            ax.spines['left'].set_visible(False)
            ax.legend(frameon=False, loc='lower left', fontsize=7, ncol=3)
        axs[0].set_ylabel('Traces scaled and offset')
        fig.savefig(out/'eegsourcesim_example_traces.png', dpi=220)
        plt.close(fig)


def run(out):
    design = json.loads((out/'design.json').read_text())
    heads = sorted(design['heads'])
    n_reps = design['replicates_per_head']
    snrs = design['snrs']
    groups = load_scores(out/'sensor_scores.csv')
    evaluated = {key: evaluate(group, heads, n_reps) for key, group in groups.items()}
    rng = np.random.default_rng(503122)
    draws = rng.integers(len(heads), size=(10000, len(heads)))
    rows, per_head = [], []
    for (duration, band, snr, target, metric), measures in sorted(evaluated.items()):
        condition = dict(epoch_seconds=duration, band=band, snr_db=snr, target=target, metric=metric)
        ordinal = evaluated[duration, band, snr, target, 'M_deb']['auroc']
        row = condition.copy()
        for name, value in measures.items():
            row.update(zip((name, f'{name}_lo', f'{name}_hi'), stats(value, draws)))
        row.update(zip(('delta_auroc_M_deb', 'delta_auroc_lo', 'delta_auroc_hi'),
                       stats(ordinal-measures['auroc'], draws)))
        rows.append(row)
        for i, head in enumerate(heads):
            per_head.append(dict(**condition, head=head, **{k: float(v[i]) for k, v in measures.items()}))
        if duration == 4 and target == PRIMARY[band] and snr == -10:
            keys = ('auroc', 'auroc_lo', 'auroc_hi', 'delta_auroc_M_deb', 'delta_auroc_lo', 'delta_auroc_hi',
                    'tpr', 'fpr')
            print(f'{band:5} {metric:10}', ' '.join(f'{row[k]:.4f}' for k in keys))
    write_csv(out/'sensor_summary.csv', rows)
    write_csv(out/'sensor_by_anatomy.csv', per_head)
    plot_results(out, evaluated, snrs, draws)
    plot_example(out, design['fs_hz'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    run(parser.parse_args().out)

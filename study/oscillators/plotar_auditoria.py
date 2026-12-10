"""Plot independent benchmark results and matched-filter stress controls."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from auditar_benchmark_v2 import G, METHODS


def errorbars(axis, x, entries, label, color, marker, alpha=1):
    mean = np.array([a['estimate'] for a in entries]) * 100
    ci = np.array([a['ci95'] for a in entries]).T * 100
    axis.errorbar(x, mean, np.maximum(0, np.array([mean-ci[0], ci[1]-mean])),
                  label=label, color=color, marker=marker, linewidth=1.5, capsize=3, alpha=alpha)


def plot(data, output):
    fig, ax = plt.subplot_mosaic([['euler', 'exp'], ['stress', 'stress']], figsize=(9.8, 7.5),
                                 constrained_layout=True)
    colors = ('#006A67', '#B55A2E', '#465AA1', '#8A4688')
    markers = ('o', 's', '^', 'D')
    for axis, integrator, title in ((ax['euler'], 'euler_v2', 'A. Euler do benchmark original'),
                                     (ax['exp'], 'exponential', 'B. Integração da parte linear exata')):
        series = data[integrator]['v2']
        for i, name in enumerate(METHODS):
            vals = [series[f'g{g:g}'][name] for g in G]
            model_shift = (i-1.5) * .022
            errorbars(axis, np.array(G)+model_shift, vals, name, colors[i], markers[i])
        axis.set(xlabel='Acoplamento simulado (g)', ylabel='Poder (%)', xticks=G, ylim=(-3, 104))
        axis.set_title(title, loc='left')
    ax['euler'].legend(loc='lower right', frameon=False, ncol=2)

    pipeline_order = ('v2', 'both_filtered', 'both_broadband')
    labels = ('Pré-processamento original', 'Filtro alfa nos dois casos', 'Banda larga nos dois casos')
    for i, name in enumerate(METHODS):
        vals = [data['stress_retention'][p][name] for p in pipeline_order]
        errorbars(ax['stress'], np.arange(3)+(i-1.5)*.12, vals, name, colors[i], markers[i])
    ax['stress'].axhline(100, lw=.8, color='0.5', linestyle=':')
    ax['stress'].set(xticks=np.arange(3), xticklabels=labels, ylabel='Retenção do valor médio (%)', xlim=(-.45, 2.45))
    ax['stress'].set_title('C. Distorção monotônica e 1% de spikes', loc='left')
    for axis in ax.values():
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', alpha=.18)
    for suffix in ('.png', '.svg'):
        fig.savefig(output.with_suffix(suffix), dpi=180)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    plot(json.loads(args.results.read_text(encoding='utf-8')), args.output)

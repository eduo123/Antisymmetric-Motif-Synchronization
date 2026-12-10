"""Summarize and cross-validate the ordinal direction sensitivity analysis."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from sensibilidade_alamia import BANDS, EXTERNAL, FIXED, GRID, SELECT, TAUS, FS


METRICS = ('rho', 'agreement', 'balanced_accuracy')
COHORTS = {'closed': 'Olhos fechados', 'input': 'Estimulação visual'}


def weighted_values(values, weights):
    values = np.broadcast_to(values, (*weights.shape, len(METRICS)))
    w = weights[..., None] * np.isfinite(values)
    return np.nansum(values * w, axis=1) / w.sum(axis=1)


def intervals(point, resampled):
    return {name: {'mean': float(point[i]), 'ci95': np.quantile(resampled[:, i], [.025, .975]).tolist()}
            for i, name in enumerate(METRICS)}


def rank_selection(metrics, weights, leave_out):
    rho = metrics[:, 0, SELECT]
    weighted = weights @ rho
    if not leave_out:
        choice = SELECT[np.argmax(weighted, axis=1)]
        return choice, None
    choices = np.empty(weights.shape, dtype=int)
    for subject in range(len(metrics)):
        train = weighted - weights[:, subject, None] * rho[subject]
        choices[:, subject] = SELECT[np.argmax(train, axis=1)]
    directions = metrics[np.arange(len(metrics))[None, :], :, choices]
    return choices, weighted_values(directions, weights)


def checked_load(path, v1):
    data = dict(np.load(path))
    np.testing.assert_array_equal(data['grid'], GRID)
    cohort = path.stem.split('_', 1)[0]
    for i, participant in enumerate(data['participants']):
        old = json.loads((v1 / f'{cohort}_{participant:02d}.json').read_text())
        assert data['counts'][i] == old['epochs']
        np.testing.assert_allclose(data['metrics'][i, 0, :2, FIXED],
                                   [old['a_fft_rho'], old['a_fft_sign_agree']], atol=1e-12)
        np.testing.assert_allclose(data['imcoh'][i, :2],
                                   [old['imcoh_fft_rho'], old['imcoh_fft_sign_agree']], atol=1e-12)
    return data


def plot(data, path):
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.1), sharex=True, sharey=True, layout='constrained')
    scale = .8
    for axes_row, (name, cohort) in zip(axes, data.items()):
        for ax, band in zip(axes_row, range(2)):
            means = cohort['metrics'][:, band, 0].mean(axis=0)
            heatmap = means.reshape(len(TAUS), len(EXTERNAL)+1)[:, 1:]
            image = ax.imshow(heatmap, aspect='auto', vmin=-scale, vmax=scale, cmap='RdBu_r')
            ax.add_patch(Rectangle((-.48, -.46), 3.96, .92, fill=False, ec='#252525', lw=1.6))
            band_label = ('alfa', 'banda larga')[band]
            ax.set_title(f'{COHORTS[name]} · {band_label}', loc='left', fontsize=12)
            ax.set_xticks(np.arange(1, 16, 2), [str(x) for x in np.arange(2, 17, 2)*1000/FS])
            ax.set_yticks(np.arange(len(TAUS)), [f'{x*1000/FS:g}' for x in TAUS])
    fig.supxlabel('Lag entre canais (ms)')
    fig.supylabel('Atraso entre amostras do motivo, τ (ms)')
    fig.colorbar(image, ax=axes, label='Spearman médio com a FFT 2D', shrink=.88)
    fig.savefig(path, dpi=200)


def summarize(data, out):
    rng = np.random.default_rng(991237)
    n_boot = 5000
    weights = {key: np.vstack([np.ones(len(item['counts']), dtype=int),
                               rng.multinomial(len(item['counts']), np.full(len(item['counts']), 1/len(item['counts'])),
                                               size=n_boot)]) for key, item in data.items()}
    stats, selected, grid_rows = {}, [], []
    for key, d in data.items():
        group_weights = weights[key]
        source = next(name for name in data if name != key)
        imcoh = weighted_values(d['imcoh'], group_weights)
        fixed_alpha = weighted_values(d['metrics'][:, 0, :, FIXED], group_weights)
        stats[key] = {'participants': len(d['counts']), 'epochs': int(d['counts'].sum()),
                      'imcoh': intervals(imcoh[0], imcoh[1:])}
        for b, band in enumerate(BANDS):
            metrics = d['metrics'][:, b]
            fixed = weighted_values(metrics[:, :, FIXED], group_weights)
            choices, loo = rank_selection(metrics, group_weights, leave_out=True)
            transferred, _ = rank_selection(data[source]['metrics'][:, b], weights[source], leave_out=False)
            transfer_values = metrics[:, :, transferred].transpose(2, 0, 1)
            transfer = weighted_values(transfer_values, group_weights)
            means = np.nanmean(metrics, axis=0)
            settings = [tuple(map(int, GRID[i])) for i in choices[0]]
            all_data_best = SELECT[np.argmax(means[0, SELECT])]
            all_data_worst = int(np.argmin(means[0]))
            stats[key][band] = {'fixed': intervals(fixed[0], fixed[1:]),
                                'loso': intervals(loo[0], loo[1:]),
                                'loso_minus_fixed': intervals(loo[0]-fixed[0], loo[1:]-fixed[1:]),
                                'fixed_minus_fixed_alpha': intervals(fixed[0]-fixed_alpha[0], fixed[1:]-fixed_alpha[1:]),
                                'loso_minus_fixed_alpha': intervals(loo[0]-fixed_alpha[0], loo[1:]-fixed_alpha[1:]),
                                'loso_minus_imcoh': intervals(loo[0]-imcoh[0], loo[1:]-imcoh[1:]),
                                'transfer': intervals(transfer[0], transfer[1:]),
                                'transfer_minus_fixed': intervals(transfer[0]-fixed[0], transfer[1:]-fixed[1:]),
                                'transfer_setting': [int(x) for x in GRID[transferred[0]]],
                                'loso_setting_counts': [[*s, k] for s, k in Counter(settings).most_common()],
                                'best_in_sample': [*[int(x) for x in GRID[all_data_best]], float(means[0, all_data_best])],
                                'worst_in_sample': [*[int(x) for x in GRID[all_data_worst]], float(means[0, all_data_worst])]}
            for j, (p, (tau, lag), i) in enumerate(zip(d['participants'], settings, choices[0])):
                selected.append([key, band, int(p), tau, lag, *metrics[j, :, i]])
            for k, (tau, lag) in enumerate(GRID):
                grid_rows.append([key, band, int(tau), int(lag), *means[:, k]])

    with (out / 'grade_por_coorte.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['cohort', 'band', 'tau_samples', 'lag_samples_0_is_mean_1_to_4', *METRICS])
        writer.writerows(grid_rows)
    with (out / 'selecao_por_participante.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['cohort', 'band', 'participant', 'tau_samples', 'lag_samples_0_is_mean_1_to_4', *METRICS])
        writer.writerows(selected)
    (out / 'resumo_sensibilidade.json').write_text(json.dumps(stats, indent=2, allow_nan=False), encoding='utf-8')
    plot(data, out / 'sensibilidade_lag_tau.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--v1-results', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summarize({name: checked_load(args.results / f'{name}_sensitivity.npz', args.v1_results)
               for name in COHORTS}, args.out)

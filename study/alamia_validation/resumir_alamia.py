"""Creates participant-level tables and a cohort summary from the Alamia run."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt


FIELDS = ('a_direction', 'imcoh_direction', 'fft_direction', 'm_deb', 'abs_imcoh',
          'dwpli2', 'a_fft_rho', 'imcoh_fft_rho', 'a_imcoh_rho', 'a_fft_sign_agree',
          'imcoh_fft_sign_agree', 'fft_majority')


def interval(values, rng):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    draws = rng.choice(values, size=(5000, len(values)), replace=True).mean(axis=-1)
    return {'mean': float(values.mean()), 'ci95': np.quantile(draws, [.025, .975]).tolist(),
            'n': len(values)}


def compare_null(rows, prefix, rng):
    real = np.array([r[f'{prefix}_observed'] for r in rows])
    null = np.array([r[f'{prefix}_null'] for r in rows])
    null_population = null.mean(axis=0)
    observed = real.mean()
    lower = (1+np.sum(null_population <= observed)) / (1+len(null_population))
    upper = (1+np.sum(null_population >= observed)) / (1+len(null_population))
    return {'original': float(observed), 'null_mean': float(null.mean()),
            'paired_difference': interval(real-null.mean(axis=1), rng),
            'p_monte_carlo': float(min(1, 2*min(lower, upper)) if prefix == 'phase' else upper),
            'randomizations': null.shape[1]}


def plot(parts, output):
    rng = np.random.default_rng(152)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.6), layout='constrained', sharey=True)
    metrics = ('a_fft_rho', 'imcoh_fft_rho', 'a_imcoh_rho')
    colors = ('#0B6258', '#3B62A4', '#78377C')
    labels = ('A × FFT 2D', 'imCOH × FFT 2D', 'A × imCOH')
    for ax, (cohort, rows) in zip(axes, parts.items()):
        for i, (metric, color) in enumerate(zip(metrics, colors)):
            values = [r[metric] for r in rows if r[metric] is not None]
            ax.scatter(i + rng.uniform(-.14, .14, len(values)), values,
                       s=14, color=color, alpha=.5, linewidths=0)
            ci = interval(values, rng)
            mean, (low, high) = ci['mean'], ci['ci95']
            ax.errorbar(i, mean, yerr=[[mean-low], [high-mean]], fmt='D', color='#28323B', capsize=4)
        ax.axhline(0, color='#87909A', linewidth=.8)
        ax.set_ylim(-1.04, 1.04)
        ax.set_xlim(-.4, 2.4)
        title = 'Olhos fechados' if cohort == 'closed' else 'Estimulação visual'
        ax.set_title(f'{title} (n = {len(rows)})', fontsize=13, loc='left')
        ax.set_xticks(np.arange(len(labels)), labels, fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('ρ de Spearman entre épocas por participante')
    fig.savefig(output / 'concordancia_por_participante.png', dpi=200)


def run(results, out):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(18901)
    parts, summary = {}, {}
    for cohort, expected_n, expected_sign in (('closed', 48, -1), ('input', 20, 1)):
        all_rows = [json.loads(p.read_text()) for p in sorted(results.glob(f'{cohort}_*.json'))]
        rows = [r for r in all_rows if not r.get('excluded')]
        if not rows:
            raise ValueError(f'No usable participants for {cohort}')
        parts[cohort] = rows
        summary[cohort] = {'n_expected': expected_n, 'n_processed': len(all_rows),
                           'n_usable': len(rows), 'epochs': sum(r['epochs'] for r in rows),
                           'median_epochs': np.median([r['epochs'] for r in rows]).item()}
        summary[cohort]['metrics'] = {f: interval([r[f] for r in rows], rng) for f in FIELDS}
        summary[cohort]['difference_imcoh_minus_a_fft_rho'] = interval([
            r['imcoh_fft_rho'] - r['a_fft_rho'] for r in rows
            if r['imcoh_fft_rho'] is not None and r['a_fft_rho'] is not None
        ], rng)
        summary[cohort]['expected_sign'] = {
            f: sum(np.sign(r[f]) == expected_sign for r in rows).item()
            for f in ('a_direction', 'imcoh_direction', 'fft_direction')}
        summary[cohort]['common_phase'] = compare_null(rows, 'phase', rng)
        summary[cohort]['spatial_shuffle'] = compare_null(rows, 'spatial', rng)

    with (out / 'metricas_por_participante.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['cohort', 'participant', 'epochs', *FIELDS, 'flow_Oz', 'flow_Pz', 'flow_Cz', 'flow_Fz'])
        for rows in parts.values():
            for row in rows:
                writer.writerow([row['cohort'], row['participant'], row['epochs'], *[row[f] for f in FIELDS],
                                 *[row['flow'][c] for c in ('Oz', 'Pz', 'Cz', 'Fz')]])
    (out / 'resumo.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    plot(parts, out)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.results, args.out)

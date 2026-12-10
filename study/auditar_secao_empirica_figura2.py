"""Audit the archived Alamia results and render the manuscript's Figure 2."""

import argparse
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


COHORTS = {'closed': 'Eyes-closed rest', 'input': 'Visual stimulation'}
COLORS = {'closed': '#2b7bba', 'input': '#d95f02'}
RHO_FIELDS = ('a_imcoh_rho', 'a_fft_rho', 'imcoh_fft_rho')
SIGN_FIELDS = ('a_fft_sign_agree', 'imcoh_fft_sign_agree')


def check_value(recomputed, supplied):
    np.testing.assert_allclose(recomputed, supplied, atol=1e-12, rtol=0)


def check_surrogates(rows, archived, prefix):
    observed = np.array([r[f'{prefix}_observed'] for r in rows])
    null = np.array([r[f'{prefix}_null'] for r in rows])
    assert null.shape == (len(rows), 99)
    distribution = null.mean(axis=0)
    upper = (1 + np.count_nonzero(distribution >= observed.mean())) / (len(distribution) + 1)
    lower = (1 + np.count_nonzero(distribution <= observed.mean())) / (len(distribution) + 1)
    p = min(1., 2 * min(upper, lower)) if prefix == 'phase' else upper
    check_value(p, archived['p_monte_carlo'])
    check_value(observed.mean(), archived['original'])
    check_value(null.mean(), archived['null_mean'])
    check_value((observed - null.mean(axis=1)).mean(), archived['paired_difference']['mean'])


def check_cohort(cohort, rows, stats, sensitivity, grid, other_grid):
    check_value(len(rows), stats['n_usable'])
    check_value(len(rows), sensitivity['participants'])
    check_value(sum(r['epochs'] for r in rows), stats['epochs'])
    check_value(stats['epochs'], sensitivity['epochs'])
    np.testing.assert_array_equal([r['epochs'] for r in rows], grid['counts'])
    np.testing.assert_array_equal([r['participant'] for r in rows], grid['participants'])
    for f in (*RHO_FIELDS, *SIGN_FIELDS):
        check_value(np.mean([r[f] for r in rows]), stats['metrics'][f]['mean'])
    scores_1 = np.array([r['imcoh_fft_rho'] - r['a_fft_rho'] for r in rows])
    check_value(scores_1.mean(), stats['difference_imcoh_minus_a_fft_rho']['mean'])
    check_surrogates(rows, stats['common_phase'], 'phase')
    check_surrogates(rows, stats['spatial_shuffle'], 'spatial')
    settings, selected = grid['grid'], grid['selected_grid']
    np.testing.assert_array_equal(other_grid['grid'], settings)
    np.testing.assert_array_equal(other_grid['selected_grid'], selected)
    fixed = np.flatnonzero(np.all(settings == (1, 0), axis=1)).item()
    means = {}
    for idx, band in enumerate(grid['bands']):
        corr = grid['metrics'][:, idx, 0, :]
        ref_corr = other_grid['metrics'][:, idx, 0, :]
        best = [selected[np.argmax(np.delete(corr[:, selected], p, axis=0).mean(axis=0))]
                for p in range(len(rows))]
        transfer = selected[np.argmax(ref_corr[:, selected].mean(axis=0))]
        means[band] = {'fixed': corr[:, fixed].mean(), 'loso': corr[np.arange(len(rows)), best].mean(),
                       'transfer': corr[:, transfer].mean()}
        for key, value in means[band].items():
            check_value(value, sensitivity[band][key]['rho']['mean'])
        assert Counter(tuple(x) for x in settings[best]) == Counter({(tau, lag): n for tau, lag, n
                                                                  in sensitivity[band]['loso_setting_counts']})
    check_value(means['alpha']['fixed'], stats['metrics']['a_fft_rho']['mean'])
    check_value(grid['imcoh'][:, 0].mean(), stats['metrics']['imcoh_fft_rho']['mean'])
    assert cohort in COHORTS


def cohort_points(ax, summary, fields, labels, sign=False):
    x = np.arange(len(fields))
    for j, (group, label) in enumerate(COHORTS.items()):
        estimates = [summary[group]['metrics'][f] for f in fields]
        means = np.array([m['mean'] for m in estimates])
        lo, hi = np.array([m['ci95'] for m in estimates]).T
        ax.errorbar(x + (j-.5)*.22, means, np.array([means-lo, hi-means]), color=COLORS[group],
                    marker=('o', 's')[j], ms=5, linestyle='none', linewidth=1.4, capsize=3,
                    label=f"{label} (n = {summary[group]['n_usable']})")
    ax.set_xticks(x, labels)
    ax.set_xlim(-.5, len(x)-.5)
    if sign:
        ax.set_ylim(.48, .83)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_ylabel('Epoch-wise sign agreement')
    else:
        ax.set_ylim(.30, .84)
        ax.set_ylabel('Mean participant Spearman ρ')


def lag_panel(ax, grids):
    ax.axvspan(6.25, 25, color='#526778', alpha=.10, label='Fixed lag window')
    ax.axhline(0, color='.4', linewidth=.8)
    for group, grid in grids.items():
        selected = (grid['grid'][:, 0] == 6) & (grid['grid'][:, 1] > 0)
        lags = grid['grid'][selected, 1] * 1000 / grid['fs']
        values = grid['metrics'][:, 0, 0, :][:, selected]
        seed = np.random.default_rng(53117)
        ids = seed.integers(len(values), size=(5000, len(values)))
        lo, hi = np.quantile(values[ids].mean(axis=1), [.025, .975], axis=0)
        mean = values.mean(axis=0)
        ax.plot(lags, mean, color=COLORS[group], linewidth=1.8)
        ax.fill_between(lags, lo, hi, color=COLORS[group], alpha=.16, linewidth=0)
        mark = np.isin(lags, [25., 75.])
        ax.scatter(lags[mark], mean[mark], color=COLORS[group], s=20, zorder=3)
    ax.set(ylim=(-.70, .70), xlim=(4.5, 101), xlabel='External lag ℓ (ms)',
           ylabel='Mean Spearman ρ with 2D-FFT')
    ax.set_xticks([6.25, 25, 50, 75, 100], ['6.25', '25', '50', '75', '100'])
    ax.legend(loc='upper right', frameon=False)


def figure(base, grids, out):
    plt.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'none', 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplot_mosaic([['rho', 'sign'], ['lag', 'lag']], figsize=(9.2, 6.3), layout='constrained')
    cohort_points(ax['rho'], base, RHO_FIELDS,
                  ('Ā × imCOH', 'Ā × 2D-FFT', 'imCOH × 2D-FFT'))
    cohort_points(ax['sign'], base, SIGN_FIELDS, ('Ā', 'Signed imCOH'), sign=True)
    lag_panel(ax['lag'], grids)
    ax['rho'].set_title('A. Epoch-wise concordance', loc='left', fontweight='bold')
    ax['sign'].set_title('B. Direction relative to 2D-FFT', loc='left', fontweight='bold')
    ax['lag'].set_title('C. Lag sensitivity at τ = 37.5 ms', loc='left', fontweight='bold')
    ax['rho'].legend(loc='lower left', frameon=False, fontsize=8)
    for axis in ax.values():
        axis.grid(axis='y', alpha=.2, linewidth=.65)
    for extension in ('svg', 'pdf', 'png'):
        fig.savefig(out/f'Figure2_Alamia_Empirical.{extension}', dpi=240)
    plt.close(fig)


def run(base_path, sensitivity_path, out):
    out.mkdir(exist_ok=True, parents=True)
    with ZipFile(base_path) as a, ZipFile(sensitivity_path) as b:
        base = json.loads(a.read('summary/resumo.json'))
        sensitivity = json.loads(b.read('resultados/resumo_sensibilidade.json'))
        grids = {}
        for cohort in COHORTS:
            with np.load(io.BytesIO(b.read(f'resultados/{cohort}_sensitivity.npz'))) as grid:
                grids[cohort] = dict(grid)
        for cohort in COHORTS:
            rows = [json.loads(a.read(p)) for p in sorted(a.namelist())
                    if p.startswith(f'results/{cohort}_') and p.endswith('.json')]
            other = next(key for key in COHORTS if key != cohort)
            check_cohort(cohort, rows, base[cohort], sensitivity[cohort], grids[cohort], grids[other])
    figure(base, grids, out)
    print('Cohort counts, correlation and sign summaries, phase and spatial controls, and parameter selection agree with both archives.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base_archive', type=Path)
    parser.add_argument('sensitivity_archive', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run(args.base_archive, args.sensitivity_archive, args.out)

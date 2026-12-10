"""Render the matched comparison from the summary CSV files."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    path = args.results
    detection = pd.read_csv(path/'hopf_detection.csv')
    direction = pd.read_csv(path/'hopf_direction.csv')
    head = pd.read_csv(path/'eegsourcesim_summary.csv')
    gains = np.arange(1,6)*.4
    conditions = ['g0.4', 'g0.8', 'g1.2', 'g1.6', 'g2']
    colors = {'AMS':'#21557d', 'MS':'#a85239', 'Positive':'#487c68'}
    fig, axes = plt.subplots(2, 2, figsize=(9.4,6.2), layout='constrained')
    labels = {'AMS':'AMS', 'MS':'Rosário, including lag zero', 'Positive':'Rosário, positive lags'}
    for label, detection_name, direction_name in zip(
            labels, ['AMS','MS_Q','MS_Q_positive'], ['AMS_signed','MS_q','MS_q_positive']):
        color = colors[label]
        h = detection[detection.method == detection_name].set_index('condition').loc[conditions]
        d = direction[direction.method == direction_name].set_index('condition').loc[conditions]
        axes[0,0].plot(gains, h.rejection, 'o-', color=color, lw=1.8, label=labels[label])
        axes[0,0].fill_between(gains, h.low, h.high, color=color, alpha=.13, linewidth=0)
        axes[0,1].plot(gains, d.correct, 'o-', color=color, lw=1.8)
        for ax, b in zip(axes[1], ('alpha','beta')):
            h = head[(head.band == b) & (head.epoch_seconds == 4) & (head.method == detection_name)]
            ax.plot(h.snr_db, h.auc, 'o-', color=color, lw=1.8)
    axes[0,0].set(title='A   Stuart–Landau, detection at 5% nominal FPR',
                   xlabel='Coupling gain', ylabel='Power', ylim=(0,1.03))
    axes[0,1].set(title='B   Stuart–Landau, direction recovery',
                   xlabel='Coupling gain', ylabel='Correct sign', ylim=(.45,1.03))
    for ax, b, letter in zip(axes[1], ('alpha','beta'), ('C','D')):
        ax.set(title=f'{letter}   EEGSourceSim, {b}, 4 s epochs',
               xlabel='Scalp SNR (dB)', ylabel='Mean AUROC', ylim=(.35,1.03))
        ax.axhline(.5, color='.68', ls='--', lw=.8, zorder=0)
    axes[0,0].legend(frameon=False, fontsize=8, loc='upper left')
    for ax in axes.flat:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', color='.9', lw=.6)
        ax.set_axisbelow(True)
    args.out.mkdir(parents=True, exist_ok=True)
    for extension in ['pdf','png']:
        fig.savefig(args.out/f'AMS_Rosario_benchmark.{extension}', dpi=240)


if __name__ == '__main__':
    main()

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

out = Path(sys.argv[1])
data = pd.read_csv(out/'summary.csv').set_index(['band', 'estimate'])
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, layout='constrained')
designs = ['15x4','30x2','15x2']
methods = [('M_deb', r'$M_{\mathrm{deb}}$', '#18458a'), ('dwPLI','dwPLI','#ae671b'),
           ('abs_imCOH','|imCOH|','#366e59'), ('wPLI','wPLI','#8d466f')]
for ax, band, level in zip(axes, ['alpha','beta'], [-20,-10]):
    for offset, (key, label, color) in zip(np.linspace(-.22,.22,4), methods):
        estimates = data.loc[[(band,d+' '+key) for d in designs]]
        means = estimates.value.to_numpy()
        ax.errorbar(np.arange(3)+offset,means,yerr=[means-estimates.lo,estimates.hi-means],
                    fmt='o',ms=5,capsize=2,lw=1.2,color=color,label=label)
    ax.set_xticks(range(3), ['15 × 4 s\n60 s','30 × 2 s\n60 s','15 × 2 s\n30 s'])
    ax.set_title(f'{band.capitalize()}, {level} dB')
    ax.axhline(.5,ls=':',color='.5')
    ax.set_ylim(.47,1.01)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.16)
axes[0].set_ylabel('AUROC')
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
fig.savefig(out/'EEGSourceSim_Paired_Epochs.pdf')

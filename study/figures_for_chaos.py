"""Regenerate the five manuscript figures from archived analysis summaries."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

import auditar_secao_empirica_figura2 as alamia

STUDY = Path(__file__).resolve().parent
OUT = STUDY.parent / 'results' / 'figures'
WIDTH = 17 / 2.54
AMS = r'$A_{\mathrm{deb}}^2$'
BLUE, RUST, GREEN, PURPLE, GOLD = '#21557d', '#a85239', '#3d7660', '#7c5287', '#a97314'
COLORS = {'M_deb': BLUE, 'abs_imCOH': RUST, 'wPLI': GREEN, 'dwPLI': GOLD,
          'abs_PSI': PURPLE, '|imCOH|': RUST, '|PSI|': PURPLE}
LABELS = {'M_deb': AMS, 'abs_imCOH': '|imCOH|', 'abs_PSI': '|PSI|'}
STYLE = dict(font_family='DejaVu Sans')
plt.rcParams.update({'font.family': STYLE['font_family'], 'font.size': 8.5,
                     'legend.fontsize': 8.2, 'axes.titlesize': 9.0,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42})


def read_json(path):
    return json.loads((STUDY/path).read_text())


def title(ax, label, text):
    ax.set_title(f'({label}) {text}',loc='left',fontweight='bold')
    ax.grid(axis='y', alpha=.18, linewidth=.65)
    ax.set_axisbelow(True)


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(OUT/(name+'.'+ext), dpi=300)
    plt.close(fig)


def plot_oscillators():
    v2 = read_json('oscillators/referencia/benchmark_v2_results_publicado.json')
    audit = read_json('oscillators/resultados/auditoria_resultados.json')
    aux = read_json('oscillators/resultados/diagnosticos_B_E2.json')
    fig, a = plt.subplots(3,2,figsize=(WIDTH,7.35),layout='constrained')
    ax=a[0,0]
    labels=['Reversible\nsigned A', 'Reversible\nsigned imCOH',
            'Irreversible\nsigned A', 'Irreversible\nsigned imCOH', 'Irreversible\ndwPLI']
    keys=[('exp_A_gauss','A_bar'),('exp_A_gauss','imcoh_signed'),
          ('exp_A_nongauss','A_lag1'),('exp_A_nongauss','imcoh_signed'),
          ('exp_A_nongauss','dwpli')]
    vals=np.array([v2[k][m] for k,m in keys]); y=np.arange(len(vals))
    ax.errorbar(vals[:,0],y,xerr=vals[:,1],fmt='o',color=BLUE,capsize=2)
    ax.axvline(0, color='.55', linewidth=.65)
    ax.set_yticks(y,labels)
    ax.invert_yaxis()
    ax.set_xlabel('Mean statistic and SD')
    title(ax,'a','Instantaneous mixtures')
    ax=a[0,1]
    ax.axhline(0,color='.5',linewidth=.65)
    ax.axvspan(4,24,color=BLUE,alpha=.09)
    for series,delay,col in zip(aux['mean_A_curves'],(10,15,25),(BLUE,RUST,GREEN)):
        ax.plot(aux['lags_ms'],series,label=f'{delay} ms',color=col)
    ax.set(xlabel='External lag (ms)',ylabel=r'Mean $A(\ell)$')
    ax.legend(title='Nominal delay',ncol=2,frameon=False,loc='lower left',handlelength=1.1)
    title(ax,'b','Signed lag profiles')
    ax=a[1,0]
    gains=v2['exp_C_g']
    for metric in ('M_deb','|imCOH|','dwPLI','|PSI|'):
        val=[audit['exponential']['v2'][f'g{g:g}'][metric] for g in gains]
        lo,hi=np.array([x['ci95'] for x in val]).T
        ax.plot(gains,[x['estimate'] for x in val], 'o-', markersize=3.4,
                color=COLORS[metric], label=LABELS.get(metric,metric))
        ax.fill_between(gains,lo,hi,color=COLORS[metric],alpha=.09,linewidth=0)
    ax.set(xlabel='Coupling gain',ylabel='Power at 5% nominal FPR',ylim=(0,1.04))
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.legend(ncol=2,frameon=False,loc='upper left',handlelength=1.15)
    title(ax,'c','Delayed coupling')
    ax=a[1,1]
    g=v2['exp_D_guard']
    x=np.array(list(g),dtype=float)
    ax.errorbar(x,[g[k]['mean']*1e4 for k in g],yerr=[1.96*g[k]['sem']*1e4 for k in g],
                color=BLUE,fmt='o-',markersize=3.4,capsize=2)
    ax.axhline(0,color='.55',linewidth=.65)
    ax.set(xlabel='Inter-epoch guard (s)',ylabel=AMS+r' under the null ($\times 10^{-4}$)')
    title(ax,'d','Residual estimator bias')
    ax=a[2,0]
    stress=audit['stress_retention']
    entries=[('both_broadband','M_deb'),('both_filtered','M_deb'),
             ('both_filtered','|imCOH|'),('both_filtered','dwPLI')]
    labels=[AMS+'\nbroadband',AMS+'\nalpha','|imCOH|\nalpha','dwPLI\nalpha']
    heights=[stress[k][m]['estimate']*100 for k,m in entries]
    ax.bar(range(4),heights,color=[BLUE,BLUE,RUST,GOLD],width=.63)
    for i,val in enumerate(heights):
        ax.text(i,val+2,f'{val:.1f}%',ha='center',va='bottom')
    ax.set(xticks=range(4),xticklabels=labels,ylabel='Retained score (%)',ylim=(0,113))
    title(ax,'e','Matched spike stress test')
    ax=a[2,1]
    curve=v2['exp_E2_tau_sweep']
    ax.plot([4*int(k) for k in curve],[v['cohen_d'] for v in curve.values()],
            'o-',color=BLUE,label=AMS)
    ax.axhline(.27,color=GOLD,ls='--',lw=.8,label='dwPLI')
    ax.axhline(.14,color=RUST,ls=':',lw=1.0,label='|imCOH|')
    ax.set(xlabel='Internal delay (ms)',ylabel='Absolute standardized difference',
           ylim=(0,12.2))
    ax.legend(frameon=False,loc='upper right',ncol=1)
    title(ax,'f','Common-phase surrogate')
    save(fig,'Figure1_Simulations')


def plot_alamia():
    base=read_json('alamia_validation/summary/resumo.json')
    grids={}
    for group in alamia.COHORTS:
        with np.load(STUDY/f'alamia_lags/resultados/{group}_sensitivity.npz') as g:
            grids[group]=dict(g)
    fig,a=plt.subplot_mosaic([['rho','sign'],['lag','lag']],figsize=(WIDTH,5.05),layout='constrained')
    alamia.cohort_points(a['rho'],base,alamia.RHO_FIELDS,
                        ('AMS vs\nimCOH','AMS vs\n2D-FFT','imCOH vs\n2D-FFT'))
    alamia.cohort_points(a['sign'],base,alamia.SIGN_FIELDS,('AMS','Signed imCOH'),sign=True)
    alamia.lag_panel(a['lag'],grids)
    a['rho'].set_ylabel('Mean Spearman ρ')
    title(a['rho'],'a','Concordance across epochs')
    title(a['sign'],'b','Direction versus 2D-FFT')
    title(a['lag'],'c','Lag sensitivity at internal delay 37.5 ms')
    handles,labels=a['rho'].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=2,frameon=False)
    save(fig,'Figure2_Alamia')


def plot_eeg():
    data=pd.read_csv(STUDY/'eegsourcesim/results/sensor_summary.csv')
    fig,a=plt.subplots(2,2,sharex=True,sharey=True,figsize=(WIDTH,4.85),layout='constrained')
    for ax,(band,duration),tag in zip(a.flat,(('alpha',4),('beta',4),('alpha',2),('beta',2)),'abcd'):
        sel=data[(data.band==band)&(data.epoch_seconds==duration)&
                 (data.target==('network' if band=='alpha' else 'V1d-TO1'))]
        for method in COLORS:
            val=sel[sel.metric==method].sort_values('snr_db')
            if val.empty:
                continue
            ax.plot(val.snr_db,val.auroc,color=COLORS[method],lw=1.35,
                    marker='o',markersize=2.6,label=LABELS.get(method,method))
            if method in ('M_deb','dwPLI'):
                ax.fill_between(val.snr_db,val.auroc_lo,val.auroc_hi,color=COLORS[method],alpha=.10,linewidth=0)
        ax.axhline(.5,color='.55',ls='--',linewidth=.65)
        ax.set(ylim=(.35,1.02),xticks=[-25,-15,-5,5])
        title(ax,tag,f'{band.capitalize()}, {duration} s epochs')
    for ax in a[-1]:
        ax.set_xlabel('Scalp SNR (dB)')
    for ax in a[:,0]:
        ax.set_ylabel('AUROC')
    fig.legend(*a[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=5,frameon=False)
    save(fig,'FigureS1_EEGSourceSim')


def plot_epochs():
    data=pd.read_csv(STUDY/'paired_epochs/results/summary.csv').set_index(['band','estimate'])
    fig,a=plt.subplots(1,2,figsize=(WIDTH,2.9),sharey=True,layout='constrained')
    d=('15x4','30x2','15x2')
    for ax,b,snr,tag in zip(a,('alpha','beta'),(-20,-10),'ab'):
        for t,m in zip(np.linspace(-.22,.22,4),('M_deb','dwPLI','abs_imCOH','wPLI')):
            v=data.loc[[(b,key+' '+m) for key in d]]
            ax.errorbar(np.arange(3)+t,v.value,yerr=[v.value-v.lo,v.hi-v.value],
                        fmt='o',markersize=4,capsize=2,color=COLORS[m],label=LABELS.get(m,m))
        ax.axhline(.5,color='.55',ls='--',linewidth=.65)
        ax.set(xticks=range(3),xticklabels=['15 × 4 s\n60 s','30 × 2 s\n60 s','15 × 2 s\n30 s'],ylim=(.47,1.01))
        title(ax,tag,f'{b.capitalize()}, {snr} dB')
    a[0].set_ylabel('AUROC')
    fig.legend(*a[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
    save(fig,'FigureS2_Epochs')


def plot_rosario():
    root=STUDY/'rosario/results'
    p=pd.read_csv(root/'hopf_detection.csv')
    d=pd.read_csv(root/'hopf_direction.csv')
    e=pd.read_csv(root/'eegsourcesim_summary.csv')
    gains=np.arange(1,6)*.4
    conditions=['g0.4','g0.8','g1.2','g1.6','g2']
    fig,a=plt.subplots(2,2,figsize=(WIDTH,4.85),layout='constrained')
    for color,name,strength,signed in zip((BLUE,RUST,GREEN),('AMS','Rosário, all lags','Rosário, positive lags'),
                                        ('AMS','MS_Q','MS_Q_positive'),('AMS_signed','MS_q','MS_q_positive')):
        row=p[p.method==strength].set_index('condition').loc[conditions]
        a[0,0].plot(gains,row.rejection,'o-',color=color,label=name,markersize=3.2)
        a[0,0].fill_between(gains,row.low,row.high,color=color,alpha=.10,linewidth=0)
        row=d[d.method==signed].set_index('condition').loc[conditions]
        a[0,1].plot(gains,row.correct,'o-',color=color,markersize=3.2)
        for ax,b in zip(a[1],('alpha','beta')):
            row=e[(e.band==b)&(e.epoch_seconds==4)&(e.method==strength)].sort_values('snr_db')
            ax.plot(row.snr_db,row.auc,'o-',color=color,markersize=2.8)
    for ax,tag,label in zip(a.flat,'abcd',('Oscillators, detection','Oscillators, direction',
                                         'EEGSourceSim, alpha','EEGSourceSim, beta')):
        title(ax,tag,label)
    a[0,0].set(xlabel='Coupling gain',ylabel='Power at 5% nominal FPR',ylim=(0,1.03))
    a[0,1].set(xlabel='Coupling gain',ylabel='Correct direction',ylim=(.45,1.03))
    for ax in a[1]:
        ax.set(xlabel='Scalp SNR (dB)',ylabel='Mean AUROC',ylim=(.35,1.03),xticks=[-25,-15,-5,5])
        ax.axhline(.5,color='.55',ls='--',linewidth=.65)
    fig.legend(*a[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
    save(fig,'FigureS3_Rosario')


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    plot_oscillators()
    plot_alamia()
    plot_eeg()
    plot_epochs()
    plot_rosario()

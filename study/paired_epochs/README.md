# EEGSourceSim: controle pareado de segmentação e duração total

## Pergunta

A diferença entre M_deb e dwPLI observada no ensaio com épocas curtas persiste ao aplicar segmentações diferentes à mesma quantidade de EEG? Seguimento exploratório do [benchmark anatômico](../eegsourcesim/README.md). Foram escolhidos alfa a −20 dB e beta a −10 dB porque no benchmark prévio essas condições permitiram observar diferenças de desempenho sem saturação. A seleção depende dos resultados anteriores. As 80 novas realizações por anatomia usam sementes independentes do primeiro ensaio. As dez anatomias e a rede são as mesmas.

## Métodos

Cada registro simulado tem quinze épocas de 4 s. Para cada par rede/controle, foram usados (a) todos os 60 s em 15 épocas de 4 s, (b) exatamente as mesmas amostras em 30 épocas de 2 s, e (c) 30 s em 15 épocas de 2 s, com uma metade de cada época original e alternância da metade utilizada. A mesma realização de ruído, o mesmo ajuste de SNR e o mesmo controle de fase gerado por época de 4 s precedem as três segmentações. O teste de 30 s é uma subamostra do registro de 60 s.

As métricas foram recalculadas desde a filtragem nas épocas da duração indicada. A comparação a 60 s abrange os efeitos conjuntos da duração e do número de épocas, da resolução e suavização espectrais e das bordas de filtro. A comparação entre 30 e 60 s com épocas de 2 s altera a quantidade de dados e o número de épocas. As duas metades de uma época compartilham o registro de origem e entram juntas no reamostramento por anatomia.

O modelo MAR, os campos de projeção dos 128 sensores, os eletrodos definidos pelos ganhos, o ruído, a faixa de atrasos, os tapers e as bandas seguem o [benchmark anatômico](../eegsourcesim/README.md). Em alfa o escore é a média dos três pares selecionados, em beta é o par associado a V1d e TO1. O nulo usa fases independentes nas fontes e preserva o módulo do espectro por fonte antes da projeção e do ajuste de SNR. A AUROC classifica registros acoplados versus nulos em cada anatomia. Os IC95% são percentis de 20 mil reamostragens pareadas das dez anatomias, condicionais às realizações e pontuais. Os contrastes em summary.csv usam o sentido escrito no nome de cada linha.

## Reprodução

Executado com Python 3.12, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, pandas 2.2.3 e Matplotlib 3.10.8. A biblioteca de simulação do benchmark anatômico acompanha esta pasta.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python paired_epochs.py Dataset.zip NetTimeSeries_3Nodes.mat results --workers 5 --reps 80
python figure.py results
```

Entradas originais: [anatomias](https://osf.io/download/28u7w/) e [modelo MAR](https://raw.githubusercontent.com/svndl/EEGSourceSim/cb9ed339340fd431fc54474ee76dec5b12db6261/Examples/private/NetTimeSeries_3Nodes.mat). Os hashes SHA-256 e os eletrodos por anatomia estão em design_original.json. A lista de sementes e o pareamento deste seguimento estão em paired_epochs.py. O arquivo paired_scores.csv contém os dois escores em cada realização, by_anatomy.csv contém AUROCs por anatomia, e summary.csv reúne estimativas e contrastes. As barras na figura representam IC95% pontuais por anatomia.

[Artigo do EEGSourceSim](https://doi.org/10.1016/j.jneumeth.2019.108377) · [Benchmark anatômico neste repositório](../eegsourcesim/README.md)

## Resultados da rodada

| Banda e SNR | Segmentação | M_deb | abs(imCOH) | wPLI | dwPLI |
|---|---|---:|---:|---:|---:|
| Alfa, −20 dB | 15 × 4 s | 0,801 | 0,832 | 0,825 | 0,835 |
| Alfa, −20 dB | 30 × 2 s | 0,795 | 0,856 | 0,858 | 0,873 |
| Alfa, −20 dB | 15 × 2 s | 0,684 | 0,736 | 0,733 | 0,742 |
| Beta, −10 dB | 15 × 4 s | 0,850 | 0,841 | 0,833 | 0,841 |
| Beta, −10 dB | 30 × 2 s | 0,852 | 0,863 | 0,863 | 0,871 |
| Beta, −10 dB | 15 × 2 s | 0,761 | 0,790 | 0,784 | 0,792 |

Em alfa com os mesmos 60 s, dividir as épocas ao meio mudou a AUROC de M_deb em −0,006 (IC95% −0,0124 a +0,0002) e a de dwPLI em +0,039 (IC95% +0,027 a +0,051). A vantagem de dwPLI sobre M_deb aumentou 0,045 (IC95% +0,031 a +0,059). Em beta o aumento dessa vantagem foi 0,028 (IC95% +0,013 a +0,043). Mantendo as épocas de 2 s e aumentando o registro de 30 para 60 s, M_deb ganhou 0,110 em alfa e 0,090 em beta. A interpretação se restringe à AUROC para detectar esta rede simulada nos sensores e às condições de SNR escolhidas.

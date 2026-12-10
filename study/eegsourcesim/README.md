# Matriz A no benchmark de sensores do EEGSourceSim

## Pergunta e resultado

O estimador quadrático antissimétrico da matriz ordinal A discrimina a presença de uma rede visual acoplada após sua projeção no escalpo? Com épocas de 4 s, M_deb acompanhou wPLI, dwPLI e |imCOH| nas duas bandas. Em alfa, as medidas saturaram cedo. Em beta, as curvas foram próximas na transição entre detecção fraca e forte. Com épocas de 2 s, dwPLI teve vantagem descritiva em alfa com ruído forte.

| Época | Banda | SNR (dB) | M_deb | abs(imCOH) | wPLI | dwPLI | abs(PSI) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 s | alfa | −20 | 0,825 | 0,835 | 0,829 | 0,844 | 0,508 |
| 4 s | alfa | −15 | 0,993 | 0,988 | 0,992 | 0,995 | 0,609 |
| 4 s | alfa | −10 | 1,000 | 1,000 | 1,000 | 1,000 | 0,867 |
| 4 s | beta | −15 | 0,609 | 0,604 | 0,610 | 0,614 | 0,516 |
| 4 s | beta | −10 | 0,840 | 0,853 | 0,850 | 0,860 | 0,563 |
| 2 s | alfa | −20 | 0,688 | 0,737 | 0,735 | 0,751 | 0,507 |
| 2 s | beta | −10 | 0,766 | 0,768 | 0,761 | 0,773 | 0,523 |

Valores de AUROC calculados por anatomia e depois promediados. Em beta a −10 dB com 4 s, a diferença M_deb − dwPLI foi −0,020, com IC95% pontual de −0,060 a +0,018 por bootstrap pareado das anatomias. Com limiares calibrados nos nulos das outras nove anatomias, a sensibilidade foi 56,5% para M_deb e 56,0% para dwPLI, com falsos positivos de 4,75% e 5,0%, respectivamente. Em alfa a −20 dB com 2 s, a diferença M_deb − dwPLI foi −0,063, com IC95% pontual de −0,104 a −0,022. Os intervalos descrevem esta rede e estas anatomias. As comparações exploratórias entre níveis de SNR e bandas usam intervalos pontuais, sem ajuste de multiplicidade. Intervalos degenerados no teto refletem a amostra observada.

## Desenho

- Dez anatomias do exemplo de conectividade do EEGSourceSim, 128 sensores, 300 Hz, 40 realizações por anatomia e duração de época. Cada realização tem 15 épocas de 4 s na análise principal ou 15 épocas de 2 s na sensibilidade. A grade de SNR em 5–25 Hz vai de −25 a +10 dB em passos de 5 dB. O contraste de duração muda também a duração total de 60 para 30 s, com novas realizações por duração.
- Rede MAR publicada com três fontes visuais esquerdas. V1d conduz atividade em torno de 8 Hz a V3d e indiretamente a TO1. A atividade em torno de 20 Hz segue a via direta de V1d a TO1. O código lê os coeficientes arquivados e verifica a recorrência contra as séries originais. As matrizes de projeção, as ROIs e as malhas são as disponibilizadas pelo EEGSourceSim.
- As fontes foram projetadas pelos vértices disponíveis de cada ROI, com limite de 200 vértices mais próximos do centro geométrico. O ruído de fundo rosa tem covariância espacial proporcional a LLᵀ, onde L é a matriz de projeção original. O ruído branco independente de sensor recebe 10% da potência nominal de ruído em 5–25 Hz. O SNR efetivo é ajustado pela potência média medida nos 128 canais e nas 15 épocas de cada realização. Esta implementação Python reaproveita o modelo e as anatomias publicados e adapta a geração do ruído e o desfecho do exemplo MATLAB.
- O nulo randomiza independentemente as fases por fonte e época antes da projeção e preserva exatamente seus espectros de amplitude nessa etapa. A simulação aplica a mesma mistura instantânea e a mesma realização do ruído a ambas as condições e normaliza a potência global projetada para igualar o SNR. As duas condições conservam a estrutura espacial dos campos de projeção.
- Três eletrodos distintos foram associados aos três perfis de ganho com uma atribuição determinística que maximiza a combinação de energia relativa e especificidade, antes de gerar séries. A estatística principal de alfa dá o mesmo peso aos três pares de eletrodos. Em beta, usa o par associado a V1d e TO1. Os outros resumos por banda estão no CSV. As bandas e os eletrodos dependem da rede simulada conhecida. O desfecho mede discriminação da rede em sensores selecionados por anatomia. Localização de arestas e recuperação do sentido de propagação são perguntas distintas.
- Todos os métodos usam Butterworth passa-banda bidirecional (6–12 Hz ou 17–24 Hz) por época. M_deb usa motivos de ordem 3, atraso interno de uma amostra e média uniforme de lags de 0,05 a 0,25 ciclos (2–9 amostras em alfa, 1–3 em beta). O estimador cruza épocas distintas e conserva os valores negativos. As medidas espectrais usam três tapers DPSS com NW = 2 e média dos espectros cruzados dos tapers por época. |imCOH|, wPLI e wPLI quadrático debiased são promediados sobre bins de cada banda. O PSI usa a soma da quadratura entre coerências de bins vizinhos, em módulo. O desenho é linear-gaussiano e a comparação aborda sensibilidade a acoplamento defasado nessa classe.
- A AUROC contrasta 40 escores da rede e 40 do nulo em cada anatomia. Os intervalos usam 10 mil reamostragens das dez anatomias, preservando o pareamento dos métodos em cada amostra. O indicador de vitória pareada do CSV compara rede e nulo da mesma realização. Sensibilidade e taxa de falsos positivos usam o percentil 95 superior dos nulos de nove anatomias para avaliar a décima.

A Figura mostra a AUROC para todos os SNRs. A linha horizontal marca acaso, a vertical marca −10 dB, e as faixas indicam os IC95% do M_deb e dwPLI. A figura de traçados mostra 1 s de uma realização a −10 dB e os três canais associados.

## Reprodução

Python 3.12 com NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 e Matplotlib 3.10.8. Os arquivos de entrada são preservados pelos autores nas fontes abaixo.

- [Dataset.zip do EEGSourceSim](https://osf.io/download/28u7w/), SHA-256 `7de7be4df1e9c52ca675ea8a0ae90d2ec47b78184677875453023bf093b621b5`.
- [NetTimeSeries_3Nodes.mat, revisão cb9ed33](https://raw.githubusercontent.com/svndl/EEGSourceSim/cb9ed339340fd431fc54474ee76dec5b12db6261/Examples/private/NetTimeSeries_3Nodes.mat), SHA-256 `856aa71c4560a8fad2a98cfebea044523311dc754783eb42d170ce8f606b71d0`.
- [Barzegaran et al., EEGSourceSim](https://doi.org/10.1016/j.jneumeth.2019.108377), [repositório do simulador](https://github.com/svndl/EEGSourceSim), [dados no OSF](https://doi.org/10.17605/OSF.IO/FMUAE).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python eegsourcesim_benchmark.py Dataset.zip NetTimeSeries_3Nodes.mat results --reps 40 --workers 5
python summarize_eegsourcesim.py results
```

`sensor_scores.csv` contém os pares de escores por realização, `sensor_by_anatomy.csv` contém as métricas por anatomia, `sensor_summary.csv` traz os resumos e intervalos. `design.json` registra os canais selecionados, os parâmetros e os hashes. `example_epoch.npz` permite reproduzir a figura de traçados.

## Frente posterior

TDBRAIN fica no backlog para avaliar a estabilidade teste–reteste de M_deb em EEG real e compará-la à de wPLI e imCOH sob o mesmo pré-processamento. Referência para o delineamento de confiabilidade em espaço de sensores [Miljevic et al. (2025)](https://doi.org/10.1016/j.clinph.2025.03.042).

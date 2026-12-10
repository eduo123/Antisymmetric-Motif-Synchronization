# AMS e Motif Synchronization nos benchmarks do projeto

## Método

A comparação usa os seis motivos ordinais de três amplitudes consecutivas. Em cada sentido e lag, Rosário et al. (2015, eqs. 2–5) maximizam a contagem de coincidências e dividem a maior contagem pelo número de motivos para obter a força Q. O sinal da diferença entre máximos dá q. O cálculo de Q segue a equação por época e o escore de detecção de cada registro é a média entre épocas. Para q, somamos as contagens de cada lag entre épocas antes do máximo e da comparação entre sentidos. Os resultados incluem a alternativa com voto entre épocas, Q com contagens agrupadas e as variantes de Q e q calculadas apenas nos lags positivos. A comparação trata dos escores do método de Rosário. A construção de redes dinâmicas e o limiar por embaralhamento do artigo de 2015 não fazem parte da análise comparativa.

O AMS usa a diferença das proporções sobre o suporte comum dos dois sentidos em cada lag positivo. O escore de detecção é a média uniforme, sobre lags, dos produtos cruzados entre épocas distintas. O sinal da curva promediada dá a direção. Valores negativos do estimador quadrático são preservados. Inverter a ordem dos canais inverte os escores assinados.

## Desenhos

- **Stuart–Landau.** A comparação usa integração exata da parte linear, 250 Hz, 60 s, 15 épocas de 4 s, Butterworth bidirecional de 8–13 Hz antes da segmentação, lags de 1–6 amostras e ordem dos canais sorteada. As realizações são novas. Há 1.200 registros para calibrar o percentil 95 de cada método, 1.200 nulos independentes sob a mistura de referência e 1.200 sob uma mistura comum mais forte. A mistura de referência tem pesos diagonais 0,85 e cruzados 0,15. A forte usa [0,8; 0,2] e [0,7; 0,3] nas duas linhas, com as fontes independentes. Os limiares da mistura de referência são transferidos para o controle forte. Essa transferência testa seletividade a atraso sob mudança de mistura. Não estima a taxa de erro após recalibração no cenário forte.
- **Stuart–Landau acoplado.** O atraso de 16 ms é o atraso implementado pela grade discreta do benchmark anterior de 15 ms nominais. São 800 realizações por ganho de 0,4, 0,8, 1,2, 1,6 ou 2,0. Há ainda 400 por atraso de 8 e 24 ms a ganho 2,0. A acurácia direcional usa todas as realizações acopladas e contabiliza empates como abstenção. Os ICs pontuais são obtidos com 2.400 reamostragens pareadas das realizações e, para detecção, também da amostra de calibração. Nos nulos, interpreta-se a rejeição calibrada, não o sinal isolado.
- **EEGSourceSim.** Foram regeneradas as mesmas 40 realizações por anatomia e duração de época, com 10 anatomias, 15 épocas, oito níveis de SNR, filtro idêntico entre métodos e lags de 2–9 amostras em alfa e 1–3 em beta. O nulo usa randomização independente de fase de cada fonte por época antes da projeção. A comparação usa os três pares em alfa e o par V1d–TO1 em beta, como no manuscrito. A AUROC é calculada por anatomia e as dez anatomias têm peso igual. Os ICs pontuais dos contrastes são de 12.000 reamostragens pareadas das anatomias. A execução verifica os 12.800 pares de escores AMS de rede e nulo retidos do benchmark original até tolerância absoluta de 10⁻¹². O desfecho é discriminação da rede em sensores selecionados.

## Leitura

No modelo de osciladores a 16 ms e ganho 0,8, o poder foi de 51,25% para AMS e 25,25% para Q. A 8 ms e ganho 2,0 foram 91,0% e 99,5%. A diferença direcional a ganho 0,8 caiu de 13,38 p.p. para 0,25 p.p. quando q foi calculado apenas em lags positivos. Sob a mistura instantânea forte, o AMS rejeitou 0/1.200 e Q 1.200/1.200 com os limiares calibrados na mistura de referência. Q mede coincidência de motivos e responde à estrutura comum instantânea. No EEGSourceSim com épocas de 4 s, as AUROCs AMS e Q foram 0,825 e 0,520 em alfa a −20 dB, e 0,840 e 0,608 em beta a −10 dB. ICCs, potência clínica e generalização para EEG humano não foram avaliados nesta comparação.

## Reprodução

Python 3.12. Dependências e versões estão em `requirements.txt`. As entradas de EEGSourceSim são fornecidas pelos autores. O pacote inclui os escores e os dados das figuras, que também podem ser lidos sem repetir simulações.

- [Motif Synchronization, Rosário et al. (2015)](https://doi.org/10.1016/j.physa.2015.07.018)
- [EEGSourceSim, Dataset.zip](https://osf.io/download/28u7w/), SHA-256 `7de7be4df1e9c52ca675ea8a0ae90d2ec47b78184677875453023bf093b621b5`.
- [EEGSourceSim, NetTimeSeries_3Nodes.mat](https://raw.githubusercontent.com/svndl/EEGSourceSim/cb9ed339340fd431fc54474ee76dec5b12db6261/Examples/private/NetTimeSeries_3Nodes.mat), SHA-256 `856aa71c4560a8fad2a98cfebea044523311dc754783eb42d170ce8f606b71d0`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python code/compare.py hopf results --workers 4
python code/compare.py eeg results --dataset Dataset.zip --signals NetTimeSeries_3Nodes.mat --reference-scores ../eegsourcesim/results/sensor_scores.csv --workers 4
python code/plot.py results figures
```

`--reference-scores` aceita o CSV de escores do benchmark original e checa equivalência numérica do AMS. `hopf_scores.npz` traz matrizes por condição em quatro blocos. `score` contém AMS, Q, Q em lags positivos e Q agrupado. `direction` contém AMS assinado, q, q em lags positivos e voto de q. `curve` guarda o perfil de AMS nos lags 1–6. `truth` indica +1 ou −1 conforme a orientação do par, e 0 nos nulos. ICs são pontuais, sem ajuste pela inspeção de múltiplas condições.

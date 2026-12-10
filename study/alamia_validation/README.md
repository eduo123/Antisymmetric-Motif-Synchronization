# Matriz ordinal A no EEG de Alamia e VanRullen

Primeira validação empírica da matriz A como análogo ordinal da conectividade imaginária. Data da análise: 9 de dezembro de 2026. Código e tabelas por participante acompanham este relatório.

## Resultados

| Coorte | Participantes | Épocas | A × imCOH | A × FFT 2D | imCOH × FFT 2D |
|---|---:|---:|---:|---:|---:|
| Olhos fechados | 48 | 1.035 | 0,701 [0,658; 0,742] | 0,522 [0,461; 0,577] | 0,433 [0,376; 0,487] |
| Estimulação visual | 20 | 7.243 | 0,766 [0,740; 0,790] | 0,471 [0,429; 0,518] | 0,454 [0,420; 0,494] |

Cada valor é a média dos coeficientes de Spearman entre épocas calculados separadamente para cada participante. Os valores entre colchetes são ICs de 95% por bootstrap de participantes. A estimulação e o repouso pertencem a coortes distintas.

A, imCOH assinada e FFT 2D apresentaram média frontal → occipital em olhos fechados e occipital → frontal na estimulação. Em olhos fechados, a diferença entre as correlações de A e imCOH com a FFT 2D foi de 0,089, IC95% [0,034; 0,142]. Na estimulação, a diferença foi de 0,016, IC95% [−0,011; 0,044]. A FFT 2D é uma referência descritiva calculada nos mesmos registros. A concordância com ela quantifica a correspondência entre estimadores neste desenho.

Os controles common-phase produziram diferenças pequenas em M_deb. Em olhos fechados, observado menos controle foi −0,000268, IC95% [−0,001106; 0,000566], p = 0,36. Na estimulação, a diferença foi −0,000069, IC95% [−0,000661; 0,000541], p = 0,74. A sensibilidade do controle depende da métrica, da duração das épocas e da subamostra usada. O contraste indica que o efeito medido por M_deb é compatível com o nulo espectral empregado. Para a FFT 2D, o módulo do logaritmo da razão entre quadrantes foi maior na ordem anteroposterior original do que após permutação espacial (p = 0,01 em cada coorte, limite de resolução de 99 sorteios).

## Métodos

- Dados públicos de [Alamia e VanRullen (2019)](https://doi.org/10.1371/journal.pbio.3000487), disponíveis no [OSF](https://osf.io/nc4rg/). Usa-se o EEG pré-processado que acompanha o estudo, em espaço de sensores.
- Frequência de trabalho de 160 Hz, nativa no arquivo visual e obtida por reamostragem antialias do repouso de 1.024 Hz. Os blocos de repouso de 67.328 amostras foram tratados separadamente e as bordas não foram usadas. No visual, a janela de quatro segundos começa aproximadamente 1 s após o início do estímulo e ocorre uma vez por tentativa. As épocas de repouso têm quatro segundos e não se sobrepõem.
- A referência FFT 2D usa Oz, POz, Pz, CPz, Cz, FCz e Fz, nessa ordem. É calculada com janela Hann temporal, restrição a 8–13 Hz e logaritmo natural da razão entre os picos dos dois quadrantes com frequência espacial diferente de zero. Essa escolha avalia as mesmas épocas das outras medidas e difere da janela de 1 s do artigo.
- As medidas de par são computadas nos 21 pares dos sete canais. O resumo principal usa os três pares adjacentes da sequência Oz, Pz, Cz e Fz. O fluxo por eletrodo é a soma de A sobre os três destinos da rede de quatro eletrodos. Todos os sinais direcionais foram alinhados em uma simulação com propagação conhecida. Sinal positivo indica occipital → frontal.
- A usa a diferença completa Pᵢⱼ − Pⱼᵢ, motivos de ordem 3, τ de uma amostra e lags de 6,25, 12,50, 18,75 e 25,00 ms. Um filtro Butterworth passa-banda 8–13 Hz de ordem 4, aplicado em fase zero antes de segmentar, definiu o sinal de entrada de A. Os dois sentidos usam o mesmo suporte de comparações sem empates. A direção é a média assinada sobre a grade de lags. M_deb usa produtos entre épocas distintas e é calculado separadamente para cada par e lag antes da média. Épocas próximas podem reter dependência, que é uma questão aberta para a avaliação de viés.
- imCOH e dwPLI foram calculados em 8–13 Hz a partir do EEG de banda larga usando cinco tapers DPSS (NW = 3). A imCOH assinada por época é a média espectral de −Im(conj(Xᵢ)Xⱼ)/√(PᵢPⱼ) com a fase alinhada à convenção de A. O dwPLI usa a versão quadrática corrigida de Vinck et al. (2011), com uma contribuição espectral por época após a média entre tapers. Os valores negativos de dwPLI quadrático e M_deb foram mantidos.
- Controle common-phase com 99 sorteios e até 24 épocas sorteadas por participante. Em cada época alfa, a mesma fase aleatória de Fourier é aplicada em todos os canais a cada frequência, preservando os espectros cruzados da DFT da época. O grupo é comparado com a distribuição das médias das replicações. Esse procedimento testa compatibilidade com o nulo de fase; diferenças também poderiam refletir características além da segunda ordem, como não estacionariedade. O controle espacial permuta os sete eletrodos por participante em cada sorteio, usando o módulo do contraste direcional.
- O resultado de magnitude por métrica está em `summary/resumo.json` e `summary/metricas_por_participante.csv`. As três magnitudes têm escalas e definições diferentes. Os JSONs de `results/` incluem a curva A por par e por lag, imCOH, dwPLI, fluxo e distribuições surrogate. A figura mostra os coeficientes individuais, a média e o IC95% por bootstrap.

## Como reproduzir

Ambiente da execução com Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 e Matplotlib 3.10.8. Os três arquivos públicos somam aproximadamente 3,05 GB.

```bash
mkdir -p data
curl -fLsS https://osf.io/download/nmxt6/ -o data/chanLocs.mat
curl -fLsS https://osf.io/download/tr86n/ -o data/closedEyesData.mat
curl -fLsS https://osf.io/download/uxcbz/ -o data/inputData.mat
sha256sum -c dados.sha256
python alamia_matriz_a.py closed --data data --output resultados_novos
python alamia_matriz_a.py input --data data --output resultados_novos
python resumir_alamia.py --results resultados_novos --out resumo_novo
```

Para um piloto, forneça `--limit 2 --surrogates 9` nas duas chamadas de análise. Para reproduzir esta execução, mantenha os parâmetros padrão. As permutações e o bootstrap têm sementes fixas. A execução pode retomar arquivos JSON já concluídos na pasta de saída com o mesmo número de surrogates.

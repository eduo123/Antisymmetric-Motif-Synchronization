# Sensibilidade de A aos lags e à filtragem no EEG de Alamia

## Resultado

A configuração de lags curtos da primeira análise manteve uma concordância próxima da obtida com seleção de parâmetros fora da amostra. Em alfa, a seleção por participante trouxe um ganho pequeno em estimulação visual. A avaliação com parâmetros transferidos entre as duas coortes produziu ganhos próximos de zero, com intervalos de confiança incluindo zero. O desempenho com banda larga dependeu da coorte e dos parâmetros, com menor concordância na análise fixa.

| Variante | Olhos fechados (48 participantes) | Estimulação visual (20 participantes) |
|---|---:|---:|
| imCOH assinada em alfa | 0,433 | 0,454 |
| A em alfa, configuração anterior | 0,522 | 0,471 |
| A em alfa, parâmetro escolhido sem o participante avaliado | 0,532 | 0,502 |
| A em alfa, parâmetro escolhido na outra coorte | 0,529 | 0,478 |
| A em banda larga, configuração anterior | 0,449 | 0,366 |
| A em banda larga, parâmetro escolhido sem o participante avaliado | 0,431 | 0,432 |
| A em banda larga, parâmetro escolhido na outra coorte | 0,487 | 0,425 |

As células mostram a média das correlações de Spearman entre épocas com a FFT 2D, calculadas primeiro por pessoa. Em alfa, o ganho da seleção deixando um participante de fora foi de 0,010 em olhos fechados (IC95% [−0,046, 0,039]) e 0,031 na estimulação (IC95% [0,010, 0,045]). A transferência das escolhas feitas na outra coorte produziu ganho de 0,007 em ambas, com IC95% de [−0,020, 0,034] e [−0,044, 0,038], respectivamente. A concordância de sinal da seleção em alfa foi 74,3% e 70,7%, ante 72,6% e 69,7% na configuração anterior. Os intervalos bootstrap dos ganhos de concordância ficaram próximos de zero. O atraso interno escolhido em 67 dos 68 testes individuais em alfa foi τ = 6 amostras (37,5 ms). O lag externo escolhido foi de 25 ms em 47 dos 48 testes de olhos fechados e a média entre 6,25 e 25 ms nos 20 testes visuais.

O principal efeito da varredura foi a inversão da associação com a FFT 2D depois de aproximadamente 50 ms. Com τ = 37,5 ms e filtragem alfa, mudar o lag de 25 para 75 ms alterou ρ de 0,536 para −0,541 em olhos fechados e de 0,478 para −0,458 na estimulação. A separação de 50 ms corresponde a meio ciclo a 10 Hz, compatível com uma inversão de fase da relação entre o sinal de A e a direção da FFT. O mapa é descritivo e mostra o efeito nas mesmas épocas, com a mesma orientação de eletrodos.

## Métodos

- Os arquivos públicos de [Alamia e VanRullen (2019)](https://doi.org/10.1371/journal.pbio.3000487) estão no [OSF](https://osf.io/nc4rg/). Foram usados 1.035 segmentos de olhos fechados e 7.243 de estimulação, de 4 s a 160 Hz, com as mesmas regras de recorte da análise empírica v1. São coortes distintas.
- A foi calculada com motivos de ordem 3, atrasos internos τ = 1, 2, 3, 4, 6 e 8 amostras, e lags entre canais de 1 a 16 amostras (6,25 a 100 ms). Em cada τ, calculou-se também a média assinada dos quatro primeiros lags. A entrada foi o EEG de banda larga disponível após o pré-processamento do estudo ou esse mesmo EEG com passa-banda adicional de 8 a 13 Hz. O escore direcional foi a média dos pares Oz→Pz, Pz→Cz e Cz→Fz. A FFT 2D de referência e a imCOH assinada foram recalculadas com o código v1 sobre as mesmas épocas.
- A regra de referência aplica τ = 1 e a média dos lags 1 a 4. A seleção de hiperparâmetros compara 54 candidatos por banda, combinando os seis valores de τ com os lags individuais de até 50 ms e a média dos quatro primeiros. Escolhe-se o candidato com maior média de ρ entre participantes no conjunto de treino, sem inverter o sinal. Treino e teste foram separados por participante. As configurações em banda larga e em alfa foram selecionadas independentemente.
- A validação deixando uma pessoa de fora usa a mesma coorte para treinar. A transferência usa todos os participantes da outra coorte no treino. Os ICs percentis foram calculados com 5.000 reamostragens de participantes, repetindo a seleção a cada sorteio. Todas as cópias de uma pessoa reamostrada foram excluídas de seu treino no teste individual. A seleção foi orientada por concordância com a FFT 2D. Essa referência vem do mesmo EEG e mede concordância entre métodos de sensor.
- A acurácia balanceada pondera igualmente as duas direções da FFT 2D, dentro de pessoa. Um participante de olhos fechados, com uma única direção da referência em todas as épocas, foi omitido apenas desse desfecho. A correlação e a concordância simples mantiveram os 68.
- A análise verificou por participante a reprodução das correlações e da concordância de sinal registradas na v1. O teste por força bruta reproduziu as escolhas fora da amostra, e a reversão temporal inverteu o sinal de A na checagem numérica de vários τ e lags.

## Reprodução e arquivos

O pacote inclui a grade agregada, os dados derivados por pessoa, as configurações escolhidas em cada teste fora da amostra e a figura. Nos CSVs e NPZs, lag `0` identifica a média dos lags 1 a 4 e os restantes estão expressos em amostras. Ambiente da execução com Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 e Matplotlib 3.10.8.

```bash
mkdir -p data
curl -fLsS https://osf.io/download/nmxt6/ -o data/chanLocs.mat
curl -fLsS https://osf.io/download/tr86n/ -o data/closedEyesData.mat
curl -fLsS https://osf.io/download/uxcbz/ -o data/inputData.mat
sha256sum -c dados.sha256
python sensibilidade_alamia.py closed --data data --out sensibilidade_nova
python sensibilidade_alamia.py input --data data --out sensibilidade_nova
python resumir_sensibilidade.py --results sensibilidade_nova --v1-results referencia_v1 --out resumo_novo
```

`referencia_v1` contém os JSONs originais usados para testar a reprodução. A pasta `resultados` contém a execução do estudo de sensibilidade.

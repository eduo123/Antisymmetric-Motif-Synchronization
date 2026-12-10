# Auditoria do benchmark sintético v2

A auditoria verificou a taxa de falsos positivos em dados independentes e a dependência dos resultados em relação à integração e à filtragem. O script de referência, os resultados arquivados e os arquivos de comparação estão nesta pasta.

## 1. Reprodução

A execução do `benchmark_v2.py` com a semente original reproduziu exatamente toda a tabela de poder e AUC. A maior diferença absoluta em 104 valores do JSON foi 4,19 × 10⁻¹¹. O integrador vetorizado da auditoria foi comparado com o script original em uma trajetória com as mesmas inovações, com tolerância de 10⁻¹¹.

## 2. Calibração independente

Para cada integrador, o limiar de cada medida foi calculado pelo percentil 95 de 2.000 realizações nulas. Uma segunda amostra independente de 2.000 realizações nulas estimou a FPR. O poder foi estimado em 1.200 realizações para cada ganho g. As quatro medidas compartilharam as mesmas realizações dentro de cada condição. ICs percentis de 95% foram obtidos com 2.000 reamostragens pareadas, recalibrando os limiares e reamostrando separadamente a amostra de avaliação em cada iteração. A AUC foi estimada com a distribuição nula de teste.

| Integrador, processamento v2 | g | M_deb | dwPLI | Diferença pareada, p.p. (IC95%) |
|---|---:|---:|---:|---:|
| Euler original | 0,4 | 62,42% | 58,08% | +4,33 [−0,17, +9,59] |
| Euler original | 0,8 | 97,33% | 92,25% | +5,08 [+2,67, +7,59] |
| Parte linear integrada exponencialmente | 0,4 | 14,42% | 7,75% | +6,67 [+3,83, +9,50] |
| Parte linear integrada exponencialmente | 0,8 | 46,33% | 17,58% | +28,75 [+24,75, +33,25] |

Na ordem M_deb, |imCOH|, dwPLI e |PSI|, a FPR observada foi 6,05%, 6,35%, 6,55% e 4,45% para Euler e 4,75%, 5,55%, 4,65% e 5,50% para a integração exponencial. O alvo foi 5% nominal. As tabelas completas incluem ICs para a FPR e os resultados dos ganhos de 0,4 a 2,0. Aplicar um filtro alfa idêntico a todas as medidas preservou a vantagem de M_deb em g = 0,8 nos dois integradores. Restringir o lag aos pontos amostrados dentro do intervalo nominal de 5 a 25 ms (8, 12, 16, 20 e 24 ms) produziu resultado semelhante. O v2 usava arredondamento e incluía 4 ms. Os resultados com todas as medidas operando no sinal de banda larga também estão no JSON.

No código original, a magnitude do multiplicador linear discreto do Euler é |1 + (a + iω)Δt| = 1,021404. Isso implica crescimento na parte linear que teria amortecimento no contínuo, onde |exp((a + iω)Δt)| = 0,990050. O termo cúbico limita a amplitude do simulador. A alternativa integra a parte linear e a variância das inovações gaussianas exatamente ao longo do passo e congela os termos cúbico e de acoplamento atrasado no início do passo. Portanto, o desempenho absoluto depende da discretização. O atraso usado no simulador a 250 Hz é 16 ms após o arredondamento de 15 ms. O refinamento em g = 0,8 preserva esse atraso e a taxa de observação de 250 Hz.

Com a integração interna a 500 e 1.000 Hz, em 700 novas realizações por divisão, o poder de M_deb em g = 0,8 foi 47,86% e 49,43%. O de dwPLI foi 15,29% e 12,71%. Os ICs95% das diferenças foram [+24,28, +39,86] e [+29,00, +42,86] pontos percentuais. As FPRs de teste de M_deb e dwPLI foram 4,14% e 4,86% a 500 Hz, e 6,71% e 4,00% a 1.000 Hz. Trata-se de uma checagem de sensibilidade a dois passos adicionais no ganho moderado.

## 3. Robustez à contaminação

Foram repetidos 400 pares limpo/contaminado usando o modelo Euler de E1. Cada sinal contaminado recebeu uma distorção monotônica `sinh` em um canal e spikes de ±100 DP em 1% das amostras do outro. Cada célula é o valor médio contaminado dividido pelo valor médio limpo da mesma medida. Os ICs no JSON reamostram pares de gravações.

| Pré-processamento | M_deb | \|imCOH\| | dwPLI | \|PSI\| |
|---|---:|---:|---:|---:|
| Processamento original de E1 | 93,5% | 69,1% | 44,2% | 24,0% |
| Mesmo filtro alfa em limpo e contaminado para todas as medidas | 35,9% | 69,0% | 44,1% | 24,1% |
| Sem filtro adicional em limpo e contaminado para todas as medidas | 96,0% | 69,1% | 44,2% | 24,0% |

Na linha original, o A limpo foi calculado após filtro alfa e o contaminado em banda larga. Na linha sem filtro adicional, as medidas espectrais ainda extraem seus valores na banda de 8–13 Hz a partir da FFT com janela Hann. A retenção de M_deb em alfa foi 35,9% (IC95% 35,5–36,3%), ante 96,0% (96,01–96,07%, limites arredondados a duas casas) sem o passa-banda adicional. O resultado demonstra dependência do processamento nesse cenário. A filtragem transforma um artefato breve em uma perturbação mais espalhada no tempo e, em geral, não comuta com uma distorção monotônica.

## 4. Pontos para o manuscrito

- No experimento B, o primeiro cruzamento positivo para negativo ficou entre 49,38 e 49,46 ms por interpolação linear das curvas médias. O passo de 4 ms avaliou 48 e 52 ms, enquanto 50 ms é a referência de meio período. O dado autoriza a expressão **near half a cycle**.
- Em E2, o randomizador de fase comum preservou o espectro cruzado da gravação inteira até erro relativo de 1,75 × 10⁻¹⁵. As medidas espectrais recalculadas em épocas com Hann tiveram diferenças pequenas, mas variáveis. O d de Cohen com DP combinado variou, em módulo, até 0,140 para |imCOH| e 0,267 para dwPLI. O script v2 calculava essa comparação somente para M_deb. O cenário avalia sensibilidade à forma de onda e à organização de fase de harmônicos. Em Alamia, a compatibilidade com os surrogates vale para o estimador e o nulo testados.
- Para a tabela principal, expressar **power at a nominal 5% false-positive rate**, informar a FPR de teste e priorizar a implementação com integração exponencial. A alegação de robustez a artefatos precisa indicar a banda e a ordem de processamento. Os resultados de Alamia permanecem como concordância entre métodos calculados no mesmo EEG.

## 5. Referências para validação externa

- [TDBRAIN](https://www.nature.com/articles/s41597-022-01409-z) é o candidato mais direto para repetir uma comparação em EEG real. Miljevic et al. compararam imCOH, wPLI e coerência em alfa e usaram um subconjunto com teste e reteste. Acrescentar A ao protocolo permite medir repetibilidade e sensibilidade à referência. O [download oficial](https://www.brainclinics.com/resources/tdbrain-dataset) pede login ORCID. [Miljevic et al. (2025)](https://doi.org/10.1016/j.clinph.2025.03.042).
- O [tutorial de coerência corticomuscular do FieldTrip](https://www.fieldtriptoolbox.org/tutorial/connectivity/coherence/) fornece um exemplo clássico de MEG e EMG durante contração. O pareamento músculo–sensores e o contraste contralateral são referências empíricas. O caso do tutorial serve como demonstração, com aferência e eferência possíveis.
- O [EEGSourceSim](https://pmc.ncbi.nlm.nih.gov/articles/PMC6815881/) disponibiliza modelos anatômicos que projetam fontes com conexões conhecidas até os sensores. É uma opção para testar recuperação de conexões em uma mistura espacial independente do modelo de dois osciladores usado aqui.

## Reprodução

Os programas usam Python 3, NumPy, SciPy, scikit-learn e Matplotlib. A pasta `resultados` contém os escores por realização, os JSONs completos e o painel em PNG e SVG. Os NPZ usam a ordem de nomes indicada no código. O `benchmark_v2.py` incluído é a cópia de referência usada na reprodução.

```bash
python auditar_benchmark_v2.py --out nova_execucao
python refinar_integracao.py nova_execucao/refinamento_integracao.json
python inspecionar_curvas_e_surrogates.py diagnosticos_novos
python plotar_auditoria.py nova_execucao/auditoria_resultados.json nova_execucao/painel_auditoria
```

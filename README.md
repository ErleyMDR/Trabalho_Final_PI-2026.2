# Segmentação de Estradas com Pré-processamento via filtros espacias e Random Forest

Documentação das decisões do projeto de segmentação de estradas em imagens aéreas — desde os testes iniciais com limiarização de Otsu até a montagem dos experimentos (E1–E10) com Random Forest.

---

## Sumário

1. [Sobre o problema](#1-sobre-o-problema)
2. [Resumo das decisões](#2-resumo-das-decisões)
3. [Fases 1 e 2: testes com Otsu e escolha dos filtros](#3-fases-1-e-2-testes-com-otsu-e-escolha-dos-filtros)
   - [3.1 Por que começamos com Otsu](#31-por-que-começamos-com-otsu)
   - [3.2 Fisher vs. IoU](#32-fisher-vs-iou)
   - [3.3 Comparação inicial de 9 abordagens (10 imagens aleatórias)](#33-comparação-inicial-de-9-abordagens-10-imagens-aleatórias)
   - [3.4 Varredura de σ na LoG (49, 120 e 500 imagens)](#34-varredura-de-σ-na-log-49-120-e-500-imagens)
   - [3.5 Filtro bilateral em cinza — variação de `σ_color` (100 imagens, `σ_space = 2.0`, kernel 9×9)](#35-filtro-bilateral-em-cinza--variação-de-σ_color-100-imagens-σ_space--20-kernel-99)
   - [3.6 Filtro bilateral em cinza — variação de `σ_space` (150 imagens, `σ_color = 20`)](#36-filtro-bilateral-em-cinza--variação-de-σ_space-150-imagens-σ_color--20)
   - [3.7 Filtro bilateral em BGR (100 imagens, `σ_space = 2.0`, kernel 9×9)](#37-filtro-bilateral-em-bgr-100-imagens-σ_space--20-kernel-99)
4. [Desenho dos experimentos com Random Forest (E1–E10)](#4-desenho-dos-experimentos-com-random-forest-e1e10)
5. [Organização dos dados, amostragem e decisões do pipeline Random Forest](#5-organização-dos-dados-amostragem-e-decisões-do-pipeline-random-forest)
   - [5.1 Estrutura em disco, integridade das partições e ajuste final do bilateral](#51-estrutura-em-disco-integridade-das-partições-e-ajuste-final-do-bilateral)
   - [5.2 Amostragem pareada via manifesto único (`sampling_manifest`)](#52-amostragem-pareada-via-manifesto-único-sampling_manifest)
   - [5.3 Configuração do Random Forest e decisões de hiperparâmetros](#53-configuração-do-random-forest-e-decisões-de-hiperparâmetros)
   - [5.4 Protocolo de avaliação, calibração de limiar e análise da incerteza](#54-protocolo-de-avaliação-calibração-de-limiar-e-análise-da-incerteza)
6. [Implementação e como executar os experimentos](#6-implementação-e-como-executar-os-experimentos)
   - [6.1 Arquitetura do código no repositório](#61-arquitetura-do-código-no-repositório)
   - [6.2 Execução via script Python (CLI local)](#62-execução-via-script-python-cli-local)
   - [6.3 Execução via Notebook no Google Colab (`notebooks/Random_Forest_Experimentos_Colab.ipynb`)](#63-execução-via-notebook-no-google-colab-notebooksrandom_forest_experimentos_colabipynb)
7. [Resumo dos resultados obtidos (`test`) e artefatos](#7-resumo-dos-resultados-obtidos-test-e-artefatos)

---

## 1. Sobre o problema

A tarefa é uma segmentação binária, pixel a pixel, sobre o dataset **Massachusetts Roads** ([`balraj98/massachusetts-roads-dataset`](https://www.kaggle.com/datasets/balraj98/massachusetts-roads-dataset/)): `1` para estrada e `0` para fundo. As imagens têm `1500×1500` pixels (2,25 milhões de pixels por imagem).

O principal desafio aqui é o desbalanceamento: nas amostras que avaliamos, apenas **4,77% a 5,48%** dos pixels são estrada (*GT Ratio*). Praticamente todas as escolhas de métrica, amostragem e limiar partem desse número.

Mais do que simplesmente achar o maior IoU, queremos responder se filtros clássicos (Sobel, LoG e bilateral) **trazem informação nova** para o classificador ou se acabam sendo **redundantes** em relação aos canais BGR originais.

O fluxo do trabalho segue quatro etapas:

```text
1. Diagnóstico com Otsu (limiar global, sem treino)
2. Ajuste dos parâmetros dos filtros (σ da LoG; σ_color e σ_space do bilateral)
3. Treinamento do Random Forest nos experimentos E1–E10
4. Avaliação em imagens completas e análise de redundância
```

---

## 2. Resumo das decisões

| Decisão | Por quê |
|---|---|
| Usar Otsu só como diagnóstico | É rápido e determinístico; mostra se há separabilidade de intensidade, mas segmenta mal. |
| Usar Sobel e LoG como *features*, não como segmentadores diretos | Com Otsu, a LoG não ganha nem do baseline trivial de marcar tudo como estrada. |
| Não normalizar canais para o Random Forest | Normalização min-max não mudou nada no Otsu e árvores de decisão não dependem de escala. |
| Usar Random Forest como classificador | Permite testar a contribuição de features manuais sem precisar de GPU. |
| Desenho fatorial 2 × 5 (E1–E10) | Isola o efeito do filtro bilateral e de cada grupo de características. |
| Salvar os pré-processamentos em disco (`.npy`/`.npz`) | O bilateral leva de 4,4 s a 10,4 s por imagem; recalcular a cada experimento seria inviável. |
| Dividir `train`/`val`/`test` por imagem | Pixels vizinhos são correlacionados; misturar pixels da mesma imagem causaria vazamento. |
| Padronizar canais em BGR | É a ordem nativa do `cv2.imread()`. |
| Amostrar 200 pixels de estrada e 600 de fundo por imagem | Reduz o volume de dados no treino e evita que o fundo (~95%) domine. |
| Avaliar nas imagens inteiras, não na amostra 1:3 | A amostra balanceada distorce a prevalência real; o limiar precisa ser ajustado na validação. |
| Avaliar redundância por ablação | Features correlacionadas dividem importância no `feature_importances_`. |

---

## 3. Fases 1 e 2: testes com Otsu e escolha dos filtros

### 3.1 Por que começamos com Otsu

Usamos a limiarização de Otsu apenas como termômetro inicial. Como não precisa de treino, dá para medir rapidamente quanto cada filtro separa estrada e fundo antes de partir para um classificador supervisionado.

Um detalhe importante é a **polaridade** (*bright* vs. *dark*): o Otsu encontra um limiar, mas não sabe se a estrada está acima (`img > limiar`) ou abaixo (`img <= limiar`) dele. Por isso avaliamos os dois lados nos logs — eles são complementares (`Recall_bright + Recall_dark = 1`, o mesmo para *Pred Ratio*). No Random Forest esse problema desaparece, porque o modelo aprende o sinal sozinho (mais um motivo para preservar o sinal positivo/negativo da LoG).

No notebook há duas versões do Otsu:
- **Versão inteira (`otsu_threshold`):** usada na comparação das 9 abordagens; recebe `clip(rint(img), 0, 255)` e calcula histograma de 256 níveis.
- **Versão em ponto flutuante (`otsu_threshold_float`):** usada nas varreduras da LoG e do bilateral; usa `np.histogram(..., bins=256)` direto sobre a resposta do filtro, sem *clipping* nem conversão para `uint8`.

### 3.2 Fisher vs. IoU

Mantivemos duas métricas lado a lado porque elas medem coisas diferentes:

- **Separabilidade de Fisher:** $F = \dfrac{(\mu_{\text{estrada}} - \mu_{\text{fundo}})^2}{\sigma^2_{\text{estrada}} + \sigma^2_{\text{fundo}}}$ (variância populacional `ddof=0` sobre a resposta do filtro). Mede distância entre as distribuições de intensidade, mas ignora completamente a posição espacial dos pixels.
- **IoU:** mede a sobreposição espacial entre a máscara prevista e o gabarito.

> **Observação sobre os logs:** onde aparece `média ± X` nas tabelas de saída, `X` é o **desvio padrão** (`np.std` com `ddof=0`), e não a variância como ficou escrito na legenda de um dos arquivos de análise. Como o Fisher é bem assimétrico entre imagens (desvio maior que a média), vale olhar também a mediana em análises futuras.

### 3.3 Comparação inicial de 9 abordagens (10 imagens aleatórias)

| Pos. | Abordagem | IoU médio | Fisher médio |
|---:|---|---:|---:|
| 1 | Butterworth HP (R=20, n=4) | 0,1079 | 0,2766 |
| 2 | Butterworth HP (R=20, n=2) | 0,1075 | 0,2767 |
| 3 | Gaussian HP (R=20) | 0,1055 | 0,2634 |
| 4 | Original | 0,1046 | 0,4614 |
| 5 | Normalizada (min-max) | 0,1045 | 0,4614 |
| 6 | Rejeita-faixa Gaussiano (R=20, W=10) | 0,0960 | 0,3672 |
| 7 | Realce Laplaciano (α=1,5) | 0,0757 | 0,0642 |
| 8 | Sobel espacial | 0,0590 | 0,0320 |
| 9 | LoG (σ=1,4) | 0,0558 | 0,0166 |

O que tiramos dessa tabela:
1. **Sobel, Laplaciano e LoG não funcionam como segmentadores diretos por limiar.** Eles realçam bordas e transições locais, deixando o interior das estradas de fora. A saída foi usá-los como *features* para o Random Forest.
2. **Normalização min-max não ajuda.** Os números ficaram idênticos aos da imagem original (transformação afim não altera Otsu nem Fisher).
3. **Fisher alto não garante IoU alto.** A imagem original teve o maior Fisher (0,4614), mas ficou em 4º no IoU.

**Ressalvas importantes desse teste:** foram só 10 imagens (e vindas do `split="test"`), o IoU exibido é `max(IoU_bright, IoU_dark)` (otimista, não comparável às tabelas seguintes), e o Otsu inteiro fez *clipping* de valores negativos para zero nos filtros passa-alta, Laplaciano e LoG. Além disso, a FFT manual radix-2 exigiu padding `reflect` de `1500×1500` para `2048×2048` (~1,86× mais pixels). Por tudo isso, essa tabela serve só como triagem qualitativa.

### 3.4 Varredura de σ na LoG (49, 120 e 500 imagens)

Repetimos o experimento em três tamanhos de amostra (49 imagens em 137,32 s; 120 imagens em 337,60 s; e 500 imagens em 1595,39 s — ou 1917,72 s quando calculamos também *GT/Pred Ratio*). Na varredura, a LoG aplica uma suavização gaussiana separável (padding `reflect`, raio $\lceil 3\sigma \rceil$, kernel $K = 2\lceil 3\sigma \rceil + 1$) seguida de Laplaciano 3×3 de 8 vizinhos (padding zero). *(Nota: na comparação das 9 abordagens acima, a LoG usou `cv2.GaussianBlur` com kernel fixo `9×9`.)*

Resultados na amostra de **500 imagens** (polaridade *bright*):

| σ | Kernel | Fisher | IoU | Recall | Pred Ratio | GT Ratio |
|---:|---|---:|---:|---:|---:|---:|
| 0,5 | 5×5 | 0,0011 | 0,0480 | 0,7416 | 0,7403 | 0,0484 |
| 1,0 | 7×7 | 0,0055 | 0,0453 | 0,7377 | 0,7723 | 0,0484 |
| 2,0 | 13×13 | 0,0113 | 0,0484 | 0,9979 | 0,9980 | 0,0484 |
| 4,0 | 25×25 | 0,0055 | 0,0484 | 0,9978 | 0,9979 | 0,0484 |

Um classificador bobo que marca **todos os pixels da imagem como estrada** teria exatamente `IoU = GT Ratio = 0,0484`. A partir de $\sigma = 2{,}0$, o Otsu degenera para esse caso (*Pred Ratio* = 0,998), e para $\sigma$ menores o IoU fica abaixo do trivial. O pico de Fisher acontece justamente em $\sigma = 2{,}0$ nas três amostras (0,0195; 0,0117; 0,0113), provando que Fisher não serve para escolher $\sigma$. Além disso, a polaridade vencedora muda conforme a amostra (com 49 imagens, *dark* ganha em $\sigma = 0{,}8\text{–}1{,}2$; com 500, *bright* ganha em todas).

Conclusão: descartamos a LoG como segmentador direto e mantivemos $\sigma = 0{,}8$ e $\sigma = 1{,}0$ como *features* para o Random Forest. *(Ainda falta documentar uma justificativa objetiva para esses dois valores específicos — uma boa ideia é medir a largura média das estradas em pixels usando `cv2.distanceTransform` nas máscaras.)*

### 3.5 Filtro bilateral em cinza — variação de `σ_color` (100 imagens, `σ_space = 2.0`, kernel 9×9)

| σ_color | Fisher | IoU | Precision | Recall | F1 | Pred Ratio | Tempo/img |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0,3618 | 0,0896 | 0,0955 | 0,6396 | 0,1601 | 0,3814 | 4,40 s |
| 20 | 0,3803 | 0,0916 | 0,0977 | 0,6391 | 0,1633 | 0,3742 | 4,39 s |
| 30 | 0,3975 | 0,0929 | 0,0992 | 0,6389 | 0,1653 | 0,3700 | 4,42 s |
| 40 | 0,4124 | 0,0936 | 0,0998 | 0,6402 | 0,1663 | 0,3689 | 4,40 s |
| 50 | 0,4250 | **0,0939** | 0,1000 | 0,6424 | **0,1666** | 0,3698 | 4,40 s |
| 75 | 0,4471 | 0,0937 | 0,0996 | 0,6478 | 0,1663 | 0,3740 | 4,39 s |
| 100 | 0,4588 | 0,0934 | 0,0991 | 0,6512 | 0,1658 | 0,3770 | 4,42 s |

*(Polaridade bright; GT Ratio = 0,0548; tempo total: 3206,52 s, média de 32,07 s/imagem somando as 7 configurações.)*

O Fisher sobe 26,8% entre 10 e 100 (com desvio padrão alto, de 0,62 a 0,82), mas o IoU mal se mexe — o máximo em `σ_color = 50` ganha só 0,0043 em relação a 10, e a precisão continua em ~10% porque o Otsu marca ~37–38% da imagem como estrada contra 5,48% reais. Como o tempo não depende de `σ_color` (~4,40 s/imagem), esse parâmetro não pesa no custo.

### 3.6 Filtro bilateral em cinza — variação de `σ_space` (150 imagens, `σ_color = 20`)

| σ_space | Kernel | IoU | F1 | Tempo/img |
|---:|---|---:|---:|---:|
| 0,5 | 3×3 | 0,0798 | 0,1444 | 0,53 s |
| 1,0 | 5×5 | 0,0810 | 0,1464 | 1,37 s |
| 1,5 | 7×7 | 0,0818 | 0,1476 | 2,65 s |
| 2,0 | 9×9 | 0,0822 | 0,1484 | 4,44 s |
| 2,5 | 11×11 | 0,0826 | 0,1490 | 6,50 s |
| 3,0 | 13×13 | 0,0829 | 0,1494 | 9,10 s |
| 4,0 | 17×17 | 0,0831 | 0,1498 | 15,48 s |

*(Polaridade bright; GT Ratio = 0,0494; tempo total: 6203,05 s / ~103 min.)*

Aqui o retorno é claramente decrescente: ir de `0,5` para `4,0` aumenta o tempo em **29×** (custo $O(H \cdot W \cdot K^2)$ com $r = \lceil 2\sigma_s \rceil$ e $K = 2r + 1$), enquanto o IoU sobe apenas +0,0033.

> **Atenção ao comparar tabelas:** as varreduras de `σ_color` (100 imagens, GT Ratio 0,0548) e `σ_space` (150 imagens, GT Ratio 0,0494) usaram subconjuntos aleatórios diferentes (sem `random.seed`). A mesma configuração (`σ_space = 2,0`, `σ_color = 20`) deu IoU 0,0916 em uma e 0,0822 na outra. Ou seja, **só faz sentido comparar números dentro da mesma tabela**.

### 3.7 Filtro bilateral em BGR (100 imagens, `σ_space = 2.0`, kernel 9×9)

| σ_color | Fisher | IoU | Precision | Recall | F1 | Pred Ratio | Tempo/img |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0,2849 | 0,0761 | 0,0811 | 0,6566 | 0,1371 | 0,4095 | 10,44 s |
| 20 | 0,2917 | 0,0769 | 0,0820 | 0,6557 | 0,1385 | 0,4054 | 10,52 s |
| 30 | 0,2993 | 0,0778 | 0,0830 | 0,6540 | 0,1399 | 0,4008 | 10,42 s |
| 40 | 0,3069 | 0,0783 | 0,0837 | 0,6525 | 0,1407 | 0,3979 | 10,34 s |
| 50 | 0,3142 | 0,0788 | 0,0842 | 0,6530 | 0,1415 | 0,3961 | 10,34 s |
| 75 | 0,3304 | **0,0798** | 0,0853 | 0,6525 | **0,1430** | 0,3924 | 10,41 s |
| 100 | 0,3431 | **0,0798** | 0,0853 | 0,6526 | 0,1429 | 0,3923 | 10,43 s |

*(Polaridade bright; GT Ratio = 0,0477; tempo total: 7374,02 s, média de 73,74 s/imagem somando as 7 configurações.)*

O comportamento segue o mesmo padrão da versão em cinza (o Fisher menor reflete a troca da amostra, não perda de qualidade). O custo fica em ~10,4 s por imagem (~2,4× o tempo do bilateral em cinza). Nos experimentos E6–E10 do Random Forest, aplicamos o bilateral nos **3 canais** com `σ_space = 2,0` e `σ_color = 20` (como indica o diretório `Bilateral_d2_0_r20`), usando padding `reflect` e distância de cor conjunta $\lVert I_c - I_n \rVert^2$ sobre os três canais na escala 0–255, retornando `float32`.

---

## 4. Desenho dos experimentos com Random Forest (E1–E10)

Montamos um esquema fatorial **2 × 5**: duas imagens-base (original ou bilateral) combinadas com cinco conjuntos de características adicionais.

| ID | Base | Características por pixel | Total |
|---|---|---|---:|
| E1 | Original | B, G, R | 3 |
| E2 | Original | B, G, R, Gx, Gy, magnitude | 6 |
| E3 | Original | B, G, R, LoG(0,8) | 4 |
| E4 | Original | B, G, R, LoG(1,0) | 4 |
| E5 | Original | B, G, R, LoG(0,8), LoG(1,0) | 5 |
| E6 | Bilateral | B', G', R' | 3 |
| E7 | Bilateral | B', G', R', Gx, Gy, magnitude | 6 |
| E8 | Bilateral | B', G', R', LoG(0,8) | 4 |
| E9 | Bilateral | B', G', R', LoG(1,0) | 4 |
| E10 | Bilateral | B', G', R', LoG(0,8), LoG(1,0) | 5 |

A ideia da ablação é mudar um fator de cada vez:
- **E1 × E2** e **E6 × E7:** efeito de adicionar gradientes Sobel ($G_x, G_y, \sqrt{G_x^2 + G_y^2}$).
- **E1 × E3** e **E1 × E4:** efeito de adicionar uma escala de LoG.
- **E3 × E5** e **E8 × E10:** se a segunda escala de LoG (1,0) acrescenta algo quando LoG(0,8) já está presente.
- **E1 × E6**, **E2 × E7**, **E3 × E8**, **E4 × E9**, **E5 × E10:** efeito de trocar os canais originais pelos canais filtrados com bilateral.

---

## 5. Organização dos dados, amostragem e decisões do pipeline Random Forest

### 5.1 Estrutura em disco, integridade das partições e ajuste final do bilateral

Foi mantida a divisão oficial do *Massachusetts Roads Dataset* definida em `metadata.csv`, totalizando **1.171 imagens** de `1500×1500` pixels:
- **`train`:** 1.108 imagens;
- **`val`:** 14 imagens completas (31,5 milhões de pixels; `GT Road% = 6,90%`);
- **`test`:** 49 imagens completas (110,25 milhões de pixels; `GT Road% = 4,70%`).

Antes do treinamento (Etapa 0 — `verify_dataset_integrity`), o pipeline valida a ausência de sobreposição entre partições ($\text{train} \cap \text{val} = \emptyset$, $\text{train} \cap \text{test} = \emptyset$, $\text{val} \cap \text{test} = \emptyset$) e o pareamento 1-para-1 entre imagens originais, máscaras binárias e mapas pré-processados.

Os arquivos pré-processados são gerados por `src/scripts/preprocess_dataset_images.py` e gravados em `output/`, preservando o nome-base de cada imagem e as partições `train`, `val` e `test`:

```text
dataset/
├── metadata.csv
├── tiff/ ...
└── output/
    ├── Sobel/{train,val,test}/              -> .npz com chaves "gx", "gy", "magnitude" (float32)
    ├── LoG0_8/{train,val,test}/             -> .npy (H, W) em float32 com sinal preservado
    ├── LoG1_0/{train,val,test}/             -> .npy (H, W) em float32 com sinal preservado
    └── Bilateral_d1_0_r20/{train,val,test}/ -> .npy ou .npz (H, W, 3) em BGR (float32)
```

**Decisões de pré-processamento consolidadas na execução final (conforme `Artigo/LaTeX/main.tex`):**
- **Bilateral com $\sigma_{\text{space}} = 1{,}0$ e $\sigma_{\text{color}} = 20$ (`Bilateral_d1_0_r20`):** embora a varredura da Seção 3.7 tenha avaliado $\sigma_{\text{space}} = 2{,}0$, os testes da Seção 3.6 mostraram retorno fortemente decrescente — aumentar $\sigma_{\text{space}}$ apenas elevava o custo computacional sem ganho proporcional de separabilidade ou segmentação, enquanto $\sigma_{\text{color}}$ mais altos suavizavam demais. Assim, a produção dos 1.171 arquivos de entrada dos experimentos `E6`–`E10` adotou `σ_space = 1,0` e `σ_color = 20` nos 3 canais BGR.
- **Sobel e LoG com sinal preservado:** `Sobel` extrai $(G_x, G_y, G_m = \sqrt{G_x^2 + G_y^2})$ e `LoG` extrai as escalas $\sigma = 0{,}8$ e $\sigma = 1{,}0$ em `float32` mantendo valores positivos e negativos (para que o classificador diferencie ambos os lados das transições de intensidade). Nos experimentos `E7`–`E10`, esses mapas são concatenados aos canais bilaterais `(B', G', R')`.
- **Carregamento sob demanda e validação:** os carregadores em `src/model/data_preparation.py` (`load_preprocessed_dataset`, `get_preprocessed_features`, `load_experiment_preprocessed`, `build_pixel_features` e `build_rf_dataset`) indexam apenas os arquivos necessários para o experimento ativo, validam dimensões `(H, W)` e rejeitam `NaN`/`Inf`.

### 5.2 Amostragem pareada via manifesto único (`sampling_manifest`)

A função `sample_pixels()` sorteia sem reposição até **200 pixels de estrada** e **600 de fundo** por imagem (proporção **1:3**, máximo de 800 pixels por imagem). Se uma imagem tiver menos pixels disponíveis de uma classe, todos os pixels existentes são aproveitados. Sobre as 1.108 imagens de `train`, a amostra totaliza até **886.400 pixels** (`221.600` de estrada e `664.800` de fundo).

Para garantir comparação justa entre `E1`–`E10`, o pipeline utiliza um **manifesto único de amostragem** (`sampling_manifest_<split>_r200_b600_s42.npz`):
- **Determinismo por imagem:** a semente de cada imagem é derivada por hash **SHA-256** de `(split, image_id, random_state=42)`, tornando o sorteio imune à ordem de listagem dos arquivos.
- **Pareamento estrito:** as coordenadas 2D `(row, col)` gravadas no manifesto são reutilizadas em todos os dez experimentos — logo, `E1`–`E10` treinam exatamente nos mesmos pixels e rótulos, variando apenas o vetor de atributos.
- **Cache em disco (`.npz`):** os arrays `X` e `y` extraídos em passagem única ficam em cache (`<results_dir>/cache/`), evitando releituras repetidas durante o treino e o tuning.
- **Consequência prática do balanceamento 1:3:** como a classe estrada sobe para **25%** no treino (contra ~5% reais), mantém-se `class_weight=None` na comparação controlada e calibra-se o **limiar de decisão** sobre `predict_proba` na validação completa antes de avaliar o teste.

### 5.3 Configuração do Random Forest e decisões de hiperparâmetros

Configuração de referência (`BASELINE_HYPERPARAMETERS` em `src/model/config.py`) utilizada em igualdade de condições na comparação controlada `E1`–`E10`:

```python
BASELINE_HYPERPARAMETERS = {
    "n_estimators": 300,
    "max_features": "sqrt",
    "max_depth": 20,
    "min_samples_split": 2,
    "min_samples_leaf": 2,
    "random_state": 42,
    "n_jobs": -1,
    "class_weight": None,
}
```

| Parâmetro | Valor escolhido | Justificativa da decisão |
|---|---|---|
| `n_estimators` | `300` | Estabiliza a variância das probabilidades por pixel sem tornar o treino ou o arquivo serializado proibitivos; aumentar para `500` na Etapa 2 não superou a regularização de profundidade. |
| `max_depth` | `20` (base) / `12`–`16` (tuning) | Limitar a profundidade evita explosão de memória RAM/VRAM sobre 886.400 pixels e reduz sobreajuste a ruído local; na Etapa 2, árvores mais rasas (`12` ou `16`) generalizaram melhor em 7 de 8 modelos e reduziram o tempo de treino de `22–30 s` para `13–17 s`. |
| `min_samples_leaf` | `2` (base) / `2`–`5` (tuning) | Impede folhas unitárias sensíveis a ruído espectral, produzindo probabilidades mais suaves para calibração de limiar e análise de entropia. |
| `max_features` | `"sqrt"` | Padrão de decorrelação entre árvores em Random Forest (`1` atributo em `E1`/`E6` com 3 canais; `2` nos demais com 4–6 canais). Na Etapa 2, testou-se também `0.5`. |
| `class_weight` | `None` | A amostragem estratificada 1:3 já eleva a classe minoritária para 25%; aplicar pesos extras distorceria ainda mais as probabilidades preditas (mantido apenas como candidato `cpu_only` no tuning). |
| `random_state` | `42` | Reprodutibilidade do treinamento e da *Permutation Importance* entre execuções. |
| Backend (`RFModelWrapper`) | GPU (**RAPIDS cuML**) com fallback CPU (**scikit-learn**) | Mantém a mesma interface de treino, inferência e serialização (`.joblib`), acelerando drasticamente os 10 experimentos e o tuning no Google Colab com GPU NVIDIA. |

**Otimização de hiperparâmetros em `val` (Etapa 2):**
Na busca em `val` (`TUNING_CANDIDATES`), foram avaliadas variações em `max_depth` (`12`, `16`, `20`, `28`), `min_samples_leaf` (`1`, `2`, `5`, `10`), `n_estimators` (`300`, `500`), `max_features` (`"sqrt"`, `0.5`) e opções específicas de CPU (`max_depth=None` e `class_weight="balanced"`). A otimização foi executada para **8 dos 10 experimentos** (`E1`, `E2`, `E3`, `E5`, `E6`, `E7`, `E8`, `E10`), deixando de fora `E4` e `E9` por apresentarem desempenho inferior às demais variações com LoG na Etapa 1.

### 5.4 Protocolo de avaliação, calibração de limiar e análise da incerteza

1. **Separação estrita sem vazamento:** treino exclusivamente em `train`; seleção de limiar e hiperparâmetros exclusivamente em `val`; avaliação final única em `test`.
2. **Inferência em imagens completas por lotes:** em `val` e `test`, cada imagem (`1500×1500 = 2,25M` pixels) é avaliada integralmente em blocos de **`250.000` pixels** (`batch_size`), reconstruindo `prob_map` sem estourar a RAM. O conjunto amostrado de `val` serve apenas como diagnóstico auxiliar (`sampled_val_f1_t050`), nunca como métrica principal.
3. **Calibração e congelamento do limiar em `val`:** varrem-se **17 limiares** (`THRESHOLD_GRID = 0,10; 0,15; ...; 0,90`), fixando o limiar $t^*$ que maximiza o `F1-score` global em `val` (`0,50` em `E1`; `0,55` em `E2`–`E8`; `0,60` em `E9`–`E10`) para uso congelado em `test`.
4. **Métricas quantitativas e custo:** reportam-se **Precision**, **Recall**, **F1-score**, **IoU** e **Pred Road%** frente ao **GT Road%**, tanto na agregação **global (*micro*)** quanto **por imagem (*macro*, `média ± dp`)**, além de tempo de treino, tempo médio de inferência por imagem, pico de RAM e tamanho do modelo em disco.
5. **Análise descritiva da incerteza (`prob_map`):** sobre as probabilidades contínuas de todas as imagens de `val` e `test`, calcula-se em passagem única exata (`ProbMomentsAccumulator` em `src/metrics.py`) a **entropia binária de Shannon** $H(p) = -p\log_2(p) - (1-p)\log_2(1-p)$ (média global, restrita a pixels de estrada e restrita ao fundo), juntamente com média, desvio padrão, **assimetria** (*skewness*) e **curtose em excesso** (*excess kurtosis*).
6. **Importância de características e análise qualitativa:** a relevância de cada atributo é avaliada por **MDI** (*Mean Decrease in Impurity*) e **Permutation Importance** (5 repetições em `val`, medindo a queda de `F1`). Na Etapa 3, um callback em *streaming* (`on_image_evaluated`) gera e salva painéis qualitativos de 6 colunas (**Original RGB**, **Ground Truth**, **Probabilidade**, **Entropia $H(p)$**, **Predição** e **Mapa de Erros TP/FP/FN/TN**) para todas as **49 imagens de `test`** separadas por experimento, sem acumular imagens em RAM.

---

## 6. Implementação e como executar os experimentos

### 6.1 Arquitetura do código no repositório

```text
trab_final/
├── Artigo/
│   └── main.tex                                 # Artigo completo no padrão SBC
├── notebooks/
│   ├── Trabalho_Final_PI_2026_2.ipynb           # Exploração inicial (Otsu, Fisher, varreduras)
│   └── Random_Forest_Experimentos_Colab.ipynb   # Pipeline completo E1–E10 para Google Colab (GPU/CPU)
├── src/
│   ├── common.py                                # Utilitários de leitura e conversão de imagens
│   ├── spatial_filters.py                       # Implementações de Sobel, LoG e Bilateral
│   ├── frequency_filters.py                     # Filtros no domínio da frequência (Fase 1)
│   ├── metrics.py                               # IoU, F1, Precision, Recall, H(p) e ProbMomentsAccumulator
│   ├── model/
│   │   ├── config.py                            # Catálogo E1–E10, amostragem, grade de limiares e hiperparâmetros
│   │   ├── data_preparation.py                  # Manifesto SHA-256, amostragem 1:3, cache .npz e features
│   │   ├── model.py                             # RFModelWrapper (cuML GPU / scikit-learn CPU) + MDI/Permutation
│   │   ├── evaluation.py                        # Inferência em lotes, avaliação completa e callback streaming
│   │   └── reporting.py                         # Gráficos, painéis 6 colunas, REPORT.md e mesclagem incremental
│   └── scripts/
│       ├── preprocess_dataset_images.py         # Gera output/{Sobel,LoG0_8,LoG1_0,Bilateral_d1_0_r20}
│       └── experiments/
│           ├── evaluate_LoG_sigmas.py           # Varredura de σ da LoG
│           └── run_rf_experiments.py            # CLI modular completo do pipeline Random Forest
├── tests/
│   ├── test_rf_pipeline.py                      # Testes ponta a ponta, sintaxe do notebook e mesclagem CSV/JSON
│   └── test_sampling_audit.py                   # Auditoria de determinismo e pareamento do sampling_manifest
├── rf_resultados_completos/                     # Artefatos finais executados (CSVs, figuras, painéis, REPORT.md)
├── METODOLOGIA.md                               # Documentação detalhada da metodologia
├── RESULTADOS.md                                # Análise quantitativa e qualitativa dos resultados
└── CONCLUSÃO.md                                 # Síntese conclusiva e trabalhos futuros
```

### 6.2 Execução via script Python (CLI local)

O script `src/scripts/experiments/run_rf_experiments.py` executa todo o pipeline ou etapas individuais via `--stage` (`verify`, `prepare_cache`, `compare_val`, `tune_val`, `eval_test`, `report`, `export_colab`, `all`):

```bash
# 1. Verificar integridade do dataset e dos pré-processamentos (Etapa 0)
python -m src.scripts.experiments.run_rf_experiments \
  --stage verify --experiments all --bilateral-dirname Bilateral_d1_0_r20

# 2. Executar Etapa 1 (treino em train + validação completa e calibração de limiar em val)
python -m src.scripts.experiments.run_rf_experiments \
  --stage compare_val --experiments all --backend auto --resume \
  --bilateral-dirname Bilateral_d1_0_r20 --results-dir results/rf

# 3. Executar Etapa 2 (otimização de hiperparâmetros em val)
python -m src.scripts.experiments.run_rf_experiments \
  --stage tune_val --tune-experiments E1 E2 E3 E5 E6 E7 E8 E10 \
  --backend auto --resume --results-dir results/rf

# 4. Executar Etapa 3 (avaliação final única nas 49 imagens de test) e Etapa 4 (gráficos + REPORT.md)
python -m src.scripts.experiments.run_rf_experiments \
  --stage eval_test --experiments all --backend auto --resume --results-dir results/rf
python -m src.scripts.experiments.run_rf_experiments \
  --stage report --experiments all --results-dir results/rf
```

**Flags úteis do CLI:**
- `--experiments E1 E2 E6` (ou `all`): permite rodar blocos parciais sem sobrescrever experimentos já salvos, pois todos os arquivos consolidados (`summary_val.csv`, `summary_test.csv`, `tuning_val.csv`, `tuned_best_configs.json`, `summary_test_tuned.csv`) usam **mesclagem incremental ordenada de `E1` a `E10`**.
- `--backend auto|gpu|cpu`: seleciona RAPIDS cuML em GPU quando disponível ou scikit-learn em CPU.
- `--n-estimators`, `--max-depth`, `--min-samples-leaf`, `--batch-size`, `--n-road`, `--n-background`, `--seed`: sobrescrevem parâmetros padrão de `src/model/config.py`.
- `--stage export_colab --export-colab-dir <dir> --include-val-test-files`: gera um pacote enxuto com o cache amostrado de treino/validação e os arquivos de `val`/`test` para upload rápido no Colab.

**Testes automatizados:**
```bash
python -m unittest tests/test_rf_pipeline.py tests/test_sampling_audit.py -v
```

### 6.3 Execução via Notebook no Google Colab (`notebooks/Random_Forest_Experimentos_Colab.ipynb`)

O notebook `notebooks/Random_Forest_Experimentos_Colab.ipynb` é autocontido (25 células) e reproduz integralmente o pipeline com aceleração por GPU e proteção contra desconexões de sessão:

1. **Parâmetros na Célula 1 (formulário Colab):**
   - `USE_GPU = True`: detecta a GPU NVIDIA via `nvidia-smi` e instala `cuml-cu12` automaticamente quando necessário.
   - `DATA_MODE`: suporta `"drive_full"` (padrão, com dataset + `output/` no Google Drive ou extraído para o SSD local da VM via `EXTRACT_TO_DRIVE = False` para evitar gargalos de I/O do Drive FUSE), `"colab_light_bundle"` e `"local_workspace"`.
   - `AUTO_DOWNLOAD_KAGGLE_DATASET = True` e `SAVE_DATASET_TO_DRIVE = False`: baixa o *Massachusetts Roads* via `kagglehub` diretamente no disco local rápido do Colab quando não está no Drive.
   - `BILATERAL_DIRNAME = "Bilateral_d1_0_r20"`, `EXPERIMENTS_TO_RUN = "all"` (ou subconjuntos como `"E3,E4"`), `N_ROAD = 200`, `N_BACKGROUND = 600`, `RANDOM_STATE = 42`, `N_ESTIMATORS = 300`, `MAX_DEPTH = 20`, `MIN_SAMPLES_LEAF = 2`, `BATCH_SIZE = 250000`.
   - `RESUME = True`, `RUN_HYPERPARAM_TUNING = True`, `RUN_FINAL_TEST = True`.
2. **Robustez em sessões longas:**
   - Checkpointing individual no Drive (`val_results/<exp>_summary.json`, `test_results/<exp>_summary.json`, `models/<exp>_rf.joblib`).
   - Persistência incremental com mesclagem (`merge_and_save_csv` e `merge_and_save_json_dict`) para permitir rodar `EXPERIMENTS_TO_RUN` em blocos sem perder resultados anteriores.
   - Salvamento em *streaming* de todos os 49 painéis qualitativos por experimento em `figures/qualitative_test/<exp>/` (exibindo inline apenas os 3 primeiros).

---

## 7. Resumo dos resultados obtidos (`test`) e artefatos

Os resultados completos das 49 imagens de `test` (110,25 milhões de pixels) estão registrados em `rf_resultados_completos/` e analisados em detalhe em `RESULTADOS.md`, `CONCLUSÃO.md` e `Artigo/LaTeX/main.tex`:

| Exp. | Configuração | Limiar ( $t^*$ ) | F1 (`test`) | IoU (`test`) | Precisão | Revocação | Estrada predita (%) | F1 ajustado (Etapa 2) | IoU ajustado |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | Original (B,G,R) | 0,50 | 0,3592 | 0,2189 | 0,2551 | 0,6067 | 11,17 | 0,3594 | 0,2191 |
| E2 | Original + Sobel | 0,55 | 0,3756 | 0,2312 | 0,2827 | 0,5595 | 9,30 | 0,3758 | 0,2314 |
| E3 | Original + LoG(0,8) | 0,55 | 0,3726 | 0,2290 | 0,2756 | 0,5748 | 9,80 | 0,3775 | 0,2326 |
| E4 | Original + LoG(1,0) | 0,55 | 0,3715 | 0,2281 | 0,2747 | 0,5737 | 9,81 | — | — |
| E5 | Original + LoG(0,8, 1,0) | 0,55 | 0,3809 | 0,2353 | 0,2845 | 0,5763 | 9,52 | 0,3831 | 0,2369 |
| E6 | Bilateral (B',G',R') | 0,55 | 0,3762 | 0,2316 | 0,2793 | 0,5759 | 9,69 | 0,3768 | 0,2321 |
| E7 | Bilateral + Sobel | 0,55 | 0,3897 | 0,2420 | 0,2909 | 0,5899 | 9,53 | 0,3888 | 0,2413 |
| E8 | Bilateral + LoG(0,8) | 0,55 | 0,3862 | 0,2393 | 0,2834 | 0,6057 | 10,04 | 0,3896 | 0,2419 |
| E9 | Bilateral + LoG(1,0) | 0,60 | 0,3864 | 0,2395 | 0,2989 | 0,5466 | 8,59 | — | — |
| **E10** | **Bilateral + LoG(0,8, 1,0)** | **0,60** | **0,3960** | **0,2469** | **0,3104** | **0,5471** | **8,28** | **0,3968** | **0,2475** |

**Principais conclusões experimentais:**
- **Bilateral + LoG multiescala (`E10`) foi a melhor configuração:** superou o baseline `E1` em **44 das 49 imagens** de `test`, atingindo após o tuning (`medium_d16_l2_n300`) `F1 = 0,3968`, `IoU = 0,2475` e precisão de `0,3148` (`+0,0376` em F1 e `+0,0286` em IoU sobre `E1`), reduzindo a superestimação de estrada de `11,17%` para `8,01%` (frente a `4,70%` reais).
- **Sinergia multiescala vs. redundância parcial:** pela *Permutation Importance*, `LoG(0,8)` e `LoG(1,0)` têm impacto de `~0,055–0,060` quando isoladas, mas saltam para `0,178–0,206` quando combinadas (`E5` e `E10`); já no Sobel (`E2`/`E7`), a `Magnitude` concentra quase todo o ganho (`0,0266`/`0,0287`), apontando redundância parcial em `Gx` e `Gy`. O canal azul (`B`/`B'`) foi o atributo de cor mais relevante em todos os 10 modelos (`36%–52%` de MDI).
- **Redução da incerteza:** a entropia média global $H(p)$ caiu de `0,5176` bits (`E1`) para `0,4579` (`E8`) e `0,4653` (`E10`), com entropia sistematicamente maior nos pixels de estrada (`0,81–0,85` bits) do que no fundo (`0,44–0,50` bits), acompanhada por aumento da assimetria (`1,619` → `1,746`) e da curtose em excesso (`1,387` → `1,892`).



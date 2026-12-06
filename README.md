# Segmentação de Estradas com Pré-processamento e Random Forest

Documentação das decisões do projeto de segmentação de estradas em imagens aéreas — desde os testes iniciais com limiarização de Otsu até a montagem dos experimentos (E1–E10) com Random Forest.

> **Nota de estado:** este arquivo reúne o que está no notebook `Trabalho_Final_PI_2026_2.ipynb` e nas anotações dos experimentos. Os scripts de geração das features em disco (`output/...`), o `build_rf_dataset()` e o treinamento/avaliação final do Random Forest ainda precisam ser adicionados ao repositório.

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

## 5. Organização dos dados, amostragem e treinamento

### 5.1 Estrutura em disco e formatos

Os resultados pré-processados ficam salvos em `output/` (no notebook, `OUTPUT_FOLDER = "/content/output/"`), preservando o nome-base das imagens originais e as partições `train`, `val` e `test` do `metadata.csv`:

```text
dataset/
├── metadata.csv
├── tiff/ ...
└── output/
    ├── Sobel/{train,val,test}/            -> .npz com chaves "gx", "gy", "magnitude"
    ├── LoG0_8/{train,val,test}/           -> .npy (H, W) com sinal preservado
    ├── LoG1_0/{train,val,test}/           -> .npy (H, W) com sinal preservado
    └── Bilateral_d2_0_r20/{train,val,test}/ -> .npy ou .npz (H, W, 3) em BGR
```

Os carregadores (`load_preprocessed_dataset`, `get_preprocessed_features`, `load_experiment_preprocessed`, `build_pixel_features` e `build_rf_dataset`) indexam apenas os arquivos necessários para o experimento escolhido (definido em `RF_EXPERIMENTS`), carregam cada imagem sob demanda, validam dimensões e rejeitam `NaN`/`Inf`.

### 5.2 Amostragem de pixels

A função `sample_pixels()` sorteia sem reposição até **200 pixels de estrada** e **600 de fundo** por imagem (proporção **1:3**, máximo de 800 pixels por imagem). Se uma imagem tiver menos pixels disponíveis de uma classe, pega todos os que existirem.

- **Por que por imagem:** evita que poucas imagens dominem o treino e mantém o custo computacional viável.
- **Consequência prática:** no conjunto de treino amostrado, a classe estrada passa a ser **25%** (contra ~5% reais). Por isso não devemos misturar `class_weight="balanced_subsample"` logo de início, e precisamos calibrar o limiar de probabilidade (`predict_proba`) na validação antes de rodar o teste.

### 5.3 Configuração do Random Forest e avaliação

Configuração base para comparar E1–E10 em igualdade de condições:

```python
RandomForestClassifier(
    n_estimators=300,
    max_features="sqrt",
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1,
)
```

*(Na validação, podemos testar também variações em `max_depth`, `min_samples_split` e `class_weight`.)*

**Regras de avaliação:**
1. O conjunto retornado por `build_rf_dataset()` serve para treinar e fazer checagens rápidas, **não** para reportar a métrica final de segmentação.
2. A avaliação final deve ser feita em **todos os pixels** de cada imagem (em lotes/batches se precisar economizar RAM), remontando a máscara `(H, W)`.
3. Métricas principais: **IoU**, **Precision**, **Recall** e **F1** (além de acompanhar o *Pred Ratio*, tempo de treino/inferência e, se couber, Specificity e AP). Acurácia não serve aqui porque prever tudo como fundo já daria ~95%.
4. Para concluir se há redundância (ex.: entre `LoG(0.8)` e `LoG(1.0)`), priorizamos a comparação pareada entre experimentos e a correlação entre as features na validação, usando `feature_importances_` apenas como apoio.

---

## 6. Detalhes do notebook e pontos que precisamos corrigir

Ao revisar o `Trabalho_Final_PI_2026_2.ipynb` e os `.md` antigos, encontramos alguns bugs e inconsistências para arrumar antes da entrega:

**No notebook (`Trabalho_Final_PI_2026_2.ipynb`):**
- **Célula 0:** `TEST_LABELS_FOLDER` está definida duas vezes (a segunda aponta para `train_labels` — renomear para `TRAIN_LABELS_FOLDER`).
- **Célula 4 (`load_dataset_random`):** não define `random.seed`, então cada execução sorteia imagens diferentes. Para reproduzir, vale fixar a semente ou salvar a lista de imagens. Também vale conferir se `load_dataset` não está pulando arquivos silenciosamente comparando com o total do `metadata.csv`.
- **Célula 6 vs. 18:** `butterworth_high_pass` na célula 6 usa a fórmula gaussiana; o Butterworth de verdade está na célula 18 (`butterworth_high_pass_configurable`). Remover ou renomear a versão antiga.
- **Célula 10:** define `bhattacharyya_distance` e `class_histograms`, que não entraram nas tabelas finais (só limpeza).
- **Célula 26 vs. 41 (varredura de `σ_space`):** a célula 41 chama `bilateral_filter` passando imagem 2D em cinza, mas a função da célula 26 exige 3 canais e dá `ValueError`. A saída salva veio de uma versão anterior da função; precisa separar `bilateral_filter_gray` e `bilateral_filter_rgb` (ou adaptar a função) se formos reexecutar.
- **Célula 34:** termina em `NameError` (`SIGMA_VALUES` não definida), deixando a tabela de 500 imagens com *GT/Pred Ratio* sem saída salva no notebook.
- **Conversão para cinza e padding:** `convert_2_gray` usa média aritmética (`np.mean`) truncada para `uint8`, e Sobel/Laplaciano usam padding zero (criando uma borda artificial de 1 pixel, ~0,27% da imagem). Vale deixar isso explícito no texto final.

**Nos arquivos de anotação antigos:**
- Na `TABELA_DOS_EXPERIMENTOS.md`: `Bilateral + Sobel` está marcado como `E6` (duplicado; deveria ser **E7**), o propósito cita `E3 versus E7` onde deveria ser **E3 × E8**, os canais bilaterais estão listados como `R', G', B'` em vez de `B', G', R'`, e o exemplo de amostragem fala em `200/800 (1:4)` enquanto a implementação usa `200/600 (1:3)`.
- Na `Construção_do_Dataset_e_Treinamento_Random_Forest.md`: a Seção 5.5 mistura a assinatura de `load_experiment_preprocessed()` com a descrição de `build_rf_dataset()`.
- Na `Análise dos resultados.md`: a legenda da LoG diz "média ± variância" (o código usa desvio padrão), a tabela de `σ_space` fixa `Kernel=9x9` no cabeçalho (quando varia de 3×3 a 17×17), e falta no notebook o código/saída que gerou a varredura de `σ_color` em cinza e as execuções de 49 e 120 imagens da LoG.

---

## 7. Checklist do que ainda falta fazer

- [ ] Anexar ou implementar no repositório os scripts que gravam `output/` (Sobel, LoG 0.8, LoG 1.0 e Bilateral) e as funções `build_rf_dataset()`, `sample_pixels()` e `build_pixel_features()`.
- [ ] Confirmar no código de gravação se Sobel e LoG nos experimentos E7–E10 são calculados sobre a imagem **original** ou sobre a **bilateral** (isso muda a interpretação de comparações como E3 × E8), e se o Sobel salvo foi normalizado ou não.
- [ ] Conferir no `metadata.csv` a contagem exata de imagens em `train`, `val` e `test` (se `val` tiver poucas imagens, a escolha do limiar terá mais variância).
- [ ] Rodar o treinamento e a avaliação completa de **E1–E10** (treinar no `train`, ajustar hiperparâmetros e limiar no `val`, e avaliar uma única vez no `test` em imagens inteiras).
- [ ] Calcular a correlação entre `LoG(0,8)` e `LoG(1,0)` nos pixels de validação e checar sensibilidade a `max_features="sqrt"` (que vira `1` quando $C=3$ em E1/E6 e `2` quando $C \in \{4,5,6\}$ nos demais).
- [ ] Documentar no texto final: justificativa para $\sigma_{\text{LoG}} \in \{0{,}8, 1{,}0\}$ (ex.: medindo largura das estradas com `cv2.distanceTransform`), justificativa para $\sigma_{\text{space}} = 2{,}0$ e $\sigma_{\text{color}} = 20$, motivo de usar Random Forest em vez de uma CNN, e versões das bibliotecas/hardware usados.

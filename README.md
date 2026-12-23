# Análise de Sentimento e Predição de Notas em Reviews da Amazon (Software)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat&logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%E2%89%A51.4-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.4-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-%E2%89%A54.40-FFD21E?style=flat)

## English overview

This is an academic NLP project, written in Portuguese, on 95,084 Amazon Software reviews from the SNAP 2013 release. One grouped-by-product 80/10/10 split is shared by two tasks: five-class star-rating prediction and binary sentiment (1–2 stars negative, 4–5 stars positive, 3-star reviews dropped). Seven models are compared, from a prior baseline and TF-IDF linear classifiers to a CNN, a BiLSTM with attention and DistilBERT. DistilBERT is the best model on both tasks. The full code, outputs and figures live in the [notebook](notebooks/amazon-reviews-sentiment-rating.ipynb).

## Resumo

Este repositório contém um notebook único que lê o conjunto **Amazon Software Reviews** da SNAP, limpa e deduplica as críticas, constrói um split agrupado por produto e avalia dois problemas de classificação de texto a partir do par `summary + text`:

- **Predição de notas (1 a 5 estrelas)**: classificação de cinco classes, com atenção ao caráter ordinal do alvo.
- **Análise de sentimento**: classificação binária, com críticas de 1 e 2 estrelas como negativas, críticas de 4 e 5 estrelas como positivas e as de 3 estrelas descartadas.

Sete modelos foram comparados nas duas tarefas: baseline de prior, Naive Bayes Multinomial, Regressão Logística, LinearSVC, CNN 1D, BiLSTM com atenção e DistilBERT. O **DistilBERT** obteve o melhor resultado nas duas tarefas, tanto em acurácia quanto em F1 macro. O notebook registra todas as etapas, as saídas das execuções e as figuras usadas abaixo.

## Resultados

As tabelas abaixo foram consolidadas a partir das execuções das seções 6–13 do notebook e reúnem os sete modelos nas duas tarefas. As métricas são do conjunto de teste; percentuais com duas casas decimais e vírgula decimal.

### Predição de notas (5 classes)

Teste com 8.806 avaliações.

| Modelo | Acurácia (%) | F1 macro (%) | QWK | MAE (estrelas) |
|---|---|---|---|---|
| Baseline (prior) | 38,80 | 11,18 | 0,0000 | 1,6976 |
| Naive Bayes (Multinomial) | 63,07 | 41,58 | 0,7340 | 0,6777 |
| Regressão Logística | 63,87 | 53,52 | 0,8276 | 0,5128 |
| LinearSVC | 68,34 | 50,49 | 0,8321 | 0,4902 |
| CNN 1D | 61,27 | 51,97 | 0,8097 | 0,5544 |
| BiLSTM com atenção | 66,19 | 56,70 | 0,8649 | 0,4440 |
| **DistilBERT** | **69,77** | **59,07** | **0,8909** | **0,3816** |

O DistilBERT é o melhor modelo nos dois critérios principais — acurácia (69,77%) e F1 macro (59,07%) — e também obtém o maior QWK (0,8909) e o menor MAE (0,3816). A BiLSTM com atenção tem o segundo maior F1 macro (56,70%), mas em acurácia fica atrás do LinearSVC. Entre os modelos clássicos, o LinearSVC lidera em acurácia (68,34%); a Regressão Logística, porém, tem F1 macro maior (53,52% contra 50,49%), enquanto o LinearSVC leva vantagem em QWK e MAE. O Naive Bayes tem o menor F1 macro entre os modelos treinados, ainda assim muito acima do baseline. O baseline acerta 38,80% por prever a classe majoritária, mas seu F1 macro de 11,18% mostra que as demais notas não são identificadas.

![Macro F1 por modelo na predição de notas](assets/macro-f1-rating.png)

A matriz de confusão do DistilBERT detalha onde os erros se concentram:

![Matriz de confusão do DistilBERT na predição de notas](assets/confusion-distilbert-rating.png)

As maiores confusões ocorrem entre notas vizinhas: parte das críticas de 4 estrelas é prevista como 5 (632 casos) e parte das de 5 estrelas é prevista como 4 (305 casos). A classe de 3 estrelas é a mais difícil, com revocação de 0,38; a de 5 estrelas tem revocação de 0,88. Isso é consistente com o caráter ambíguo das notas intermediárias e com o alvo ordinal.

### Análise de sentimento (positivo × negativo)

Teste com 8.004 avaliações; as críticas de 3 estrelas foram descartadas.

| Modelo | Acurácia (%) | F1 macro (%) |
|---|---|---|
| Baseline (prior) | 60,48 | 37,69 |
| Naive Bayes (Multinomial) | 88,02 | 87,50 |
| Regressão Logística | 86,83 | 86,18 |
| LinearSVC | 93,82 | 93,54 |
| CNN 1D | 92,89 | 92,60 |
| BiLSTM com atenção | 94,72 | 94,49 |
| **DistilBERT** | **96,05** | **95,89** |

O DistilBERT lidera com 96,05% de acurácia e 95,89% de F1 macro. A BiLSTM com atenção aparece em segundo lugar nas duas métricas (94,72% e 94,49%). O LinearSVC é a melhor alternativa clássica, com 93,82% de acurácia e 93,54% de F1 macro, acima da CNN 1D (92,89% e 92,60%). Nesta tarefa, o Naive Bayes supera a Regressão Logística em acurácia e em F1 macro. O baseline tem 60,48% de acurácia, mas apenas 37,69% de F1 macro, o que ilustra por que a acurácia isolada engana em um conjunto desbalanceado.

![Macro F1 por modelo na análise de sentimento](assets/macro-f1-sentiment.png)

> Nota de consolidação: no notebook arquivado, a saída persistida da seção 14 registra cinco modelos (baseline, LinearSVC, CNN 1D, BiLSTM e DistilBERT). As tabelas acima consolidam as métricas verificadas nas seções 6–13, onde Naive Bayes e Regressão Logística também foram executados e avaliados nas duas tarefas.

## Conjunto de dados

O arquivo de 2013 da SNAP não é um CSV: é uma sequência de registros separados por linhas em branco, cada um com campos no formato `chave: valor`. A versão de Software tem **95.084 avaliações**, **11.234 produtos** e dez campos, entre eles `product/productId`, `review/score`, `review/summary` e `review/text`. Apenas o resumo e o corpo da crítica alimentam os modelos; o identificador do produto serve ao agrupamento do split. Os dados não são redistribuídos neste repositório; o notebook baixa o arquivo em tempo de execução. Veja [data/README.md](data/README.md) para a origem e as condições de uso.

### Limpeza e deduplicação

Antes de qualquer modelo, o notebook:

1. decodifica entidades HTML, remove tags `<br>`, marcadores `[[...]]` e URLs, e normaliza os espaços;
2. compõe a entrada como `summary + " . " + text`, sem repetir o resumo quando ele já abre o corpo;
3. descarta textos com menos de três palavras, textos associados a notas conflitantes (ruído de rótulo) e duplicatas exatas do texto composto;
4. define `label_rating` (1 a 5) e `label_binary` (0 para 1–2 estrelas, 1 para 4–5 estrelas e ausente para 3 estrelas).

As etapas reduzem 95.084 registros a **92.486** linhas, segundo a coluna `steps`: 95.084 → 95.083 (textos curtos) → 95.032 (rótulos conflitantes) → 92.486 (duplicatas). A distribuição final por nota é 1★: 25.257, 2★: 7.868, 3★: 8.558, 4★: 15.942, 5★: 34.861. As 8.558 críticas de 3 estrelas ficam sem rótulo binário e são excluídas apenas da tarefa de sentimento.

## Split agrupado por produto

O split usa `StratifiedGroupKFold` sobre `product_id`: dez dobras embaralhadas com semente fixa (42), a dobra 0 reservada para teste, a dobra 1 para validação e as oito restantes para treino. O resultado é um split 80/10/10, estratificado pela nota e sem produto compartilhado entre partições; a mesma divisão atende às duas tarefas. O notebook verifica que produtos e textos são disjuntos entre treino, validação e teste e que as classes estão presentes nas três partições.

| Tarefa | Treino | Validação | Teste |
|---|---|---|---|
| Notas (5 classes) | 73.598 | 10.082 | 8.806 |
| Sentimento (2 classes) | 66.769 | 9.155 | 8.004 |

As contagens foram registradas com scikit-learn 1.6.1. Outras versões podem alterar ligeiramente o tamanho das partições; as verificações de consistência e de vazamento continuam válidas.

## Metodologia

- **Baseline:** `DummyClassifier(strategy="prior")`, que ignora o texto e prevê a distribuição de notas observada no treino.
- **TF-IDF:** unigramas e bigramas, até 100.000 termos, `min_df=3`, `max_df=0,9`, `sublinear_tf=True`, sem lista de stopwords, preservando contrações como "don't". O vetorizador é ajustado dentro de cada pipeline, somente no treino.
- **Naive Bayes Multinomial:** busca de `alpha` em {0,01; 0,1; 0,5; 1,0} com três dobras agrupadas por produto, selecionando F1 macro.
- **Regressão Logística:** `C` em {0,1; 1,0; 10,0} × `class_weight` em {`None`, `balanced`}, solver `lbfgs`, mesma validação cruzada agrupada.
- **LinearSVC:** `C` em {0,05; 0,1; 0,5; 1,0} × `class_weight`, mesmo protocolo; o modelo final é calibrado com `CalibratedClassifierCV` (sigmoide, dobras agrupadas por produto) e prevê pelo argmax das probabilidades calibradas.
- **CNN 1D:** embeddings GloVe de 300 dimensões, vocabulário construído só com o treino, filtros de largura 3, 4 e 5 com 100 mapas cada, pooling máximo mascarado para ignorar padding e dropout.
- **BiLSTM com atenção:** LSTM bidirecional com 256 unidades por direção, atenção mascarada sobre as posições reais e dropout antes da camada de saída.
- **DistilBERT:** fine-tuning de `distilbert-base-uncased` sobre o par resumo e corpo, com até 4 épocas, taxa de aprendizado 2e-5 e lote 32.
- **Treino das redes e do Transformer:** AdamW, pesos de classe calculados no treino, suavização de rótulos de 0,1, parada antecipada e seleção pela macro F1 de validação. O teste é usado uma única vez, após o modelo estar congelado. As sementes são fixadas (42) e o melhor checkpoint é restaurado antes da avaliação.

As métricas reportadas são acurácia, acurácia balanceada, precisão/revocação/F1 macro e ponderados, métricas por classe, QWK, MAE, acurácia top-2 e log loss; a macro F1 é a métrica principal da comparação. A escolha do modelo usa treino e validação, nunca o teste.

## Estrutura do repositório

```text
amazon-reviews-sentiment-rating/
├── README.md
├── requirements.txt
├── .gitignore
├── assets/
│   ├── macro-f1-rating.png
│   ├── macro-f1-sentiment.png
│   └── confusion-distilbert-rating.png
├── data/
│   └── README.md
└── notebooks/
    └── amazon-reviews-sentiment-rating.ipynb
```

O notebook é o artefato principal: contém a leitura dos dados, a preparação, as definições dos modelos, as execuções e as saídas. Os arquivos baixados ou gerados durante a execução (`Software.txt.gz`, GloVe, checkpoints `*.pt` e CSVs de comparação) são ignorados pelo git.

## Como reproduzir

### Google Colab (GPU T4)

1. Abra o [notebook](notebooks/amazon-reviews-sentiment-rating.ipynb) no Colab.
2. Em *Ambiente de execução → Alterar o tipo de ambiente de execução*, selecione T4 GPU para treinar as redes e o DistilBERT.
3. Execute todas as células em ordem. A seção 1 define as flags `RUN_CNN`, `RUN_BILSTM` e `RUN_BERT`.
4. O notebook baixa o `Software.txt.gz` automaticamente se ele não existir, baixa o GloVe quando a CNN ou a BiLSTM estão habilitadas e o Transformers baixa os pesos do checkpoint na primeira execução. É necessário acesso à internet.
5. As seções 11 e 12 gravam os melhores checkpoints (`best_cnn_*.pt`, `best_bilstm_*.pt`) e a seção 13 grava `best_bert_*.pt`; a seção 14 gera `comparison_rating.csv` e `comparison_sentiment.csv`.

Para uma verificação rápida do fluxo, ative `SMOKE_TEST` na seção 1. O modo de fumaça reduz o treino das redes e o número de épocas e serve para validar o encanamento do código; os resultados não devem ser reportados. A execução completa com todas as redes é demorada; os tempos dependem do hardware.

### Ambiente local

Requer Python 3.10 ou superior.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Abra o notebook e execute as células em ordem. O pacote PyTorch é instalado a partir do índice padrão; para treinar em GPU com CUDA, instale a build compatível com a sua placa seguindo o seletor oficial do PyTorch. Sem GPU, os modelos lineares e o baseline executam normalmente, mas as redes neurais e o fine-tuning do DistilBERT ficam lentos. Na primeira execução, o notebook baixa o dataset e o GloVe automaticamente. Sem internet, coloque `Software.txt.gz` e `glove.6B.300d.txt` nos diretórios procurados pelo notebook (raiz do projeto, `/content` ou Google Drive, quando aplicável).

## Limitações

- Os resultados valem para uma categoria específica (software), uma plataforma e o período de 2013 do conjunto SNAP; não se generalizam automaticamente para outras categorias, épocas ou domínios.
- A tarefa de sentimento descarta as críticas de 3 estrelas. Isso simplifica o problema e muda a população de teste em relação à tarefa de notas, que inclui todos os rótulos.
- As notas intermediárias são ambíguas e ruidosas. Na predição de notas, a classe de 3 estrelas tem a menor revocação, e as confusões se concentram entre notas vizinhas; no sentimento, as classes polares são mais fáceis de separar.
- Há desbalanceamento entre as classes. A acurácia do baseline no sentimento é alta apesar de o F1 macro ser baixo, por isso a comparação usa macro F1, QWK e MAE, não apenas acurácia.
- Os resultados vêm de um único split e de uma única semente por configuração. Os intervalos de confiança por bootstrap agrupado por produto foram calculados para a Regressão Logística e o LinearSVC na tarefa de notas; diferenças pequenas entre os modelos de melhor desempenho não devem ser tratadas como evidência de superioridade sem essa cautela.
- O tempo de execução depende do hardware e do ambiente (GPU, precisão mista, versões das bibliotecas). A execução arquivada no notebook foi feita em ambiente com GPU CUDA; os tempos não devem ser comparados entre máquinas.
- O conjunto de avaliação é uma amostra única, e o modelo não foi desenhado para produção: não há calibração de probabilidades para todos os modelos, análise de custo por classe nem monitoramento de deriva.
- As redes neurais usam uma única configuração de arquitetura e hiperparâmetros, sem busca dedicada; o DistilBERT foi ajustado por até 4 épocas. Os resultados refletem esse orçamento e não esgotam as possibilidades de cada família.

## Créditos

Projeto acadêmico da **Universidade Federal Rural de Pernambuco (UFRPE)**, **Departamento de Computação (DC)**.

Equipe:

- Emanuel José Tenório Rodrigues
- Gustavo Henrique Evangelista de Souza
- João Ricardo de Andrade Ferreira Barbosa

## Referências

- J. McAuley and J. Leskovec. *Hidden Factors and Hidden Topics: Understanding Rating Dimensions with Review Text.* RecSys, 2013.
- Stanford Network Analysis Project (SNAP). *Amazon Review Data.* <https://snap.stanford.edu/data/web-Amazon.html>
- J. Pennington, R. Socher and C. D. Manning. *GloVe: Global Vectors for Word Representation.* EMNLP, 2014.
- V. Sanh, L. Debut, J. Chaumond and T. Wolf. *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.* arXiv:1910.01108, 2019.
- Y. Kim. *Convolutional Neural Networks for Sentence Classification.* EMNLP, 2014.
- S. Hochreiter and J. Schmidhuber. *Long Short-Term Memory.* Neural Computation, 1997.
- D. Bahdanau, K. Cho and Y. Bengio. *Neural Machine Translation by Jointly Learning to Align and Translate.* ICLR, 2015.
- A. McCallum and K. Nigam. *A Comparison of Event Models for Naive Bayes Text Classification.* AAAI Workshop, 1998.

---

Projeto acadêmico, sem vínculo com a Amazon. Os dados de terceiros não são redistribuídos neste repositório e seguem os termos de sua origem; consulte [data/README.md](data/README.md).

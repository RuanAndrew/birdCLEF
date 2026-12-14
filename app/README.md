# BirdCLEF 2024 — Aplicações Streamlit

Este projeto possui duas aplicações independentes, com objetivos diferentes:

- **`app.py`**: classificador de áudio. Recebe uma gravação e executa inferência com a `CompactBirdCNN`.
- **`presentation_app.py`**: site multipágina de apoio à apresentação oral, organizado em 12 etapas do ciclo de Mineração de Dados.

As páginas de avaliação e análise de erros leem os resultados reais exportados pelo notebook. Enquanto a execução final do Colab não for copiada, essas páginas informam que os artefatos estão ausentes; nenhum resultado de pilotos anteriores é inserido como resultado final.

> Os pesos do modelo e os dados BirdCLEF não são incluídos neste pacote. Eles são gerados pelo notebook `BirdCLEF_2024_Colab_Final.ipynb`.

## 1. Estrutura

```text
BirdCLEF_Streamlit_Starter/
├── app.py
├── presentation_app.py
├── requirements.txt
├── artifacts/
│   ├── inference_config.json
│   ├── models/compact_bird_cnn_best.pt
│   └── presentation/
│       ├── metadata/
│       └── results/
├── presentation/
│   ├── navigation.py
│   ├── common.py
│   └── pages/
│       ├── 00_roteiro.py
│       └── 01_...11_...py
├── src/
│   ├── audio/preprocessing.py
│   └── modeling/{model.py,inference.py}
└── scripts/
    ├── prepare_artifacts.py
    └── prepare_presentation_artifacts.py
```

## 2. Preparar o ambiente

Recomendação: Python 3.10–3.12, em ambiente virtual.

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Copiar os artefatos do Colab

Ao final da execução do notebook, os arquivos estarão em `BirdCLEF_2024_Final/experiments/<RUN_NAME>/`. Copie essa pasta do Google Drive para a máquina local ou baixe-a.

### Checkpoint e configuração do classificador

Na raiz do projeto, execute:

```powershell
python scripts/prepare_artifacts.py "C:\caminho\para\experiments\compact_bird_cnn_20_species"
```

O script copia:

- `models/compact_bird_cnn_best.pt` para `artifacts/models/`;
- `inference_config.json` para `artifacts/`.

### Resultados e metadados para a apresentação

```powershell
python scripts/prepare_presentation_artifacts.py "C:\caminho\para\experiments\compact_bird_cnn_20_species"
```

O segundo script copia os CSVs de divisão e seleção, as métricas de teste, o relatório por espécie, a matriz de confusão, o histórico de treinamento e a figura de diagnóstico. Arquivos que ainda não existirem serão listados como ausentes e as páginas correspondentes mostrarão um aviso.

**Não misture artefatos de experimentos diferentes.** Checkpoint, configuração, métricas e metadados precisam vir do mesmo `RUN_NAME`.

## 4. Executar as aplicações

Execute cada interface em um terminal próprio, a partir da raiz do projeto.

### Classificador de áudio

```bash
streamlit run app.py
```

Aceita arquivos OGG, WAV, FLAC e AIFF. O classificador apresenta a classe mais provável, o ranking e a distribuição das previsões por segmento.

### Site de apresentação oral

```bash
streamlit run presentation_app.py
```

O menu organiza as 12 páginas em cinco grupos: entendimento dos dados, preparação, modelagem, avaliação e implantação. Os controles de navegação permitem avançar, voltar ou retornar ao índice.

## 5. Protocolo de inferência

A aplicação de classificação replica os parâmetros gravados em `inference_config.json`:

1. Leitura do áudio e conversão para mono por média dos canais.
2. Reamostragem para a taxa configurada (32 kHz no experimento).
3. Segmentos não sobrepostos de cinco segundos.
4. Descarte de segmento final com menos de um segundo válido; padding dos segmentos finais válidos.
5. Mel Spectrogram com 128 bandas, FFT de 2048 e hop length de 512.
6. Conversão para decibéis e normalização para `[0, 1]`, com `top_db=80`.
7. Predição em lotes e média das probabilidades dos segmentos para obter a distribuição da gravação.

A arquitetura da CNN reproduz os três blocos convolucionais `1→16→32→64`, Batch Normalization, ReLU, MaxPooling, Dropout, Global Average Pooling e camada linear.

## 6. Organização da apresentação

| Etapa | Conteúdo |
|---|---|
| 1 | Visão geral e objetivo |
| 2 | Dataset BirdCLEF e metadados |
| 3 | Exploração dos dados |
| 4 | Limpeza e seleção |
| 5 | Pré-processamento do áudio |
| 6 | Mel Spectrograms |
| 7 | Divisão por autor |
| 8 | Arquitetura CompactBirdCNN |
| 9 | Treinamento |
| 10 | Avaliação no teste |
| 11 | Análise de erros |
| 12 | Implantação Streamlit |

A apresentação complementa o notebook, sem substituir a documentação técnica nem duplicar a aplicação de inferência.

## 7. Verificação rápida

```bash
python -m compileall app.py presentation_app.py src presentation scripts
python -m pytest -q tests
```

A validação sintética do pipeline verifica dimensões de entrada, saída da CNN, compatibilidade do checkpoint e agregação de segmentos. A validação visual das interfaces e a predição com gravação real dependem da instalação do Streamlit e dos artefatos finais do Colab.

## 8. Observações

- As classes mostradas são os códigos `primary_label` do recorte BirdCLEF utilizado no treinamento.
- A probabilidade exibida é a saída média do modelo e não foi calibrada como medida estatística de certeza.
- As métricas de avaliação só aparecem depois que o `test_metrics.json` do experimento final é copiado.
- O checkpoint `.pt` é um artefato serializado do PyTorch; carregue apenas arquivos de fonte confiável.
- O site de apresentação pode ser removido sem alterar `app.py`, `src/` ou o classificador.

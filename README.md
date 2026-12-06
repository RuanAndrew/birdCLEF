# BirdCLEF 2024 — Classificação de Vocalizações de Aves

Projeto de Ciência de Dados e Machine Learning desenvolvido a partir do **BirdCLEF 2024**, com foco no processamento de gravações acústicas e na classificação supervisionada de espécies de aves.

O desenvolvimento é organizado pela metodologia **CRISP-DM (Cross-Industry Standard Process for Data Mining)**. O trabalho está atualmente concentrado na modelagem, comparação de abordagens e consolidação da avaliação experimental.

> **Estado atual:** Fase 4 — Modelagem, em andamento. O pipeline já contém divisão por gravação, extração de espectrogramas, baseline Linear SVM, CompactBirdCNN, seleção por validação e avaliação em um holdout interno. A análise final dos resultados e a implementação de uma etapa de inferência compatível com o formato oficial da competição ainda não estão concluídas.

## Objetivo e escopo

Desenvolver e avaliar modelos capazes de reconhecer espécies de aves a partir de gravações de áudio, investigando representações acústicas, atributos de áudio e arquiteturas de classificação.

O escopo experimental atual utiliza as gravações rotuladas de `train_audio` e o campo `primary_label` dos metadados. Cada gravação é dividida em janelas de áudio, e os modelos são treinados para classificar as espécies associadas às gravações.

**Importante:** este pipeline experimental ainda não deve ser confundido com uma solução final de submissão da competição. O protocolo oficial do BirdCLEF 2024 utiliza soundscapes divididos em janelas de cinco segundos e requer previsões de presença para as espécies do desafio. A implementação dessa inferência e da geração do `submission.csv` permanece como uma etapa futura.

## Status do projeto — CRISP-DM

| Fase | Descrição | Status |
|---|---|---|
| 1. Entendimento do Negócio | Definição do problema de identificação acústica e dos objetivos do projeto. | Concluída |
| 2. Entendimento dos Dados | Inspeção dos metadados, distribuição de espécies, ratings e informações disponíveis sobre as gravações. | Concluída |
| 3. Preparação dos Dados | Limpeza, filtro por qualidade, divisão por gravação, padronização de áudio e geração de Mel Spectrograms. | Concluída para o pipeline experimental atual |
| 4. Modelagem | Construção, treinamento, otimização e comparação entre modelos. | **Em andamento** |
| 5. Avaliação | Validação, avaliação interna em holdout, análise de erros e consolidação das conclusões. | Parcialmente implementada; análise em andamento |
| 6. Implantação | Inferência para novos dados e disponibilização da solução. | Pendente |

## Pipeline atual

### 1. Dados e filtragem

- Os metadados são obtidos de `train_metadata.csv`.
- São mantidas gravações com `rating >= 3.5` (`MIN_RATING = 3.5`).
- Registros sem metadados obrigatórios e nomes de arquivo duplicados são removidos.
- Os arquivos de áudio são baixados do Kaggle e extraídos seletivamente para o armazenamento temporário local.
- O ZIP é reutilizado durante o processamento dos diferentes splits e removido após a conclusão da preparação.

### 2. Divisão dos dados

A divisão é feita **antes da geração dos chunks**, garantindo que uma gravação original não apareça em mais de um conjunto.

- Treino: 70% planejados.
- Validação: 15% planejados.
- Teste: 15% planejados.
- A divisão é realizada por espécie, com embaralhamento determinístico (`RANDOM_STATE = 42`).
- Espécies com menos de três gravações permanecem exclusivamente no treino.
- A sobreposição de autores entre os conjuntos é auditada, mas não bloqueia a divisão.

Os percentuais são parâmetros-alvo: o arredondamento por espécie e a regra de manter amostras nos três conjuntos podem produzir proporções finais ligeiramente diferentes.

### 3. Processamento de áudio e características

| Parâmetro | Configuração atual |
|---|---:|
| Taxa de amostragem | 32.000 Hz |
| Canais | Mono (média dos canais, quando necessário) |
| Duração nominal do chunk | 5 segundos |
| Amostras por chunk | 160.000 |
| Mel bins | 128 |
| FFT (`n_fft`) | 2.048 |
| Hop length | 512 |
| Frequência mínima | 0 Hz |
| Frequência máxima | 16.000 Hz |
| Normalização | Mel em dB, limitado a 80 dB e escalado para `[0, 1]` |
| Armazenamento | `float16`, em shards NPY |

O último trecho de uma gravação pode ser preenchido com zeros para atingir o tamanho fixo. Trechos com menos de um segundo de áudio válido são excluídos e registrados em `excluded_recordings.csv`. Falhas reais de leitura ou processamento são registradas em `processing_errors.csv` e não devem ser silenciosamente tratadas como exclusões por duração.

### 4. Armazenamento e retomada

O pipeline utiliza armazenamento híbrido para reduzir o uso do Google Drive e acelerar a leitura durante o treinamento:

- **Google Drive:** metadados, shards processados, caches, modelos e resultados persistentes.
- **SSD local da sessão:** ZIP e áudios temporários, cópia local dos shards e arquivos temporários de modelagem.
- **Shards `float16`:** reduzem o volume de armazenamento dos espectrogramas.
- **Retomada:** shards concluídos possuem marcadores de conclusão e podem ser reutilizados após interrupções da sessão.
- **Cache do SVM:** atributos por shard são persistidos para evitar recalcular todo o conjunto a cada execução.

No Colab, o diretório persistente padrão é `MyDrive/BirdCLEF_2024_Artifacts`. Os dados brutos e arquivos temporários ficam em `/content/birdclef_tmp_work`. Em execução local, os caminhos usam o diretório `BirdCLEF_2024_Artifacts` na pasta do usuário.

Os diretórios `data/` e `artifacts/` presentes no repositório organizam a estrutura versionada do projeto; eles não são automaticamente o destino de todos os arquivos gerados durante a execução no Colab.

### 5. Modelagem

**Linear SVM — baseline clássico**

- `StandardScaler` seguido de `LinearSVC`.
- `class_weight="balanced"`.
- Atributos: média e desvio-padrão de MFCC, delta-MFCC e bandas Mel.
- Os atributos extraídos são armazenados por shard e reutilizados.

**CompactBirdCNN — modelo baseado em Deep Learning**

- CNN 2D compacta com blocos convolucionais de 16, 32 e 64 canais.
- Uma convolução por bloco, Batch Normalization, ReLU, Max Pooling e Dropout.
- `AdaptiveAvgPool2d` e camada linear para classificação.
- `CrossEntropyLoss` ponderada para lidar com o desbalanceamento das classes.
- Otimizador AdamW e Mixed Precision (AMP) quando há GPU CUDA disponível.
- Layout `channels_last` e batches agrupados por shard podem ser usados para reduzir o custo de leitura e execução.

**Aumentação de dados**

- SpecAugment com mascaramento temporal e frequencial está disponível.
- Ruído aditivo pode ser configurado.
- MixUp está implementado como opção experimental e permanece desativado por padrão (`USE_MIXUP = False`).

A CompactBirdCNN foi adotada como alternativa mais leve à CNN anterior. A EfficientNetV2 pré-treinada observada no notebook de referência da competição não integra o fluxo principal atual.

### 6. Avaliação e seleção

O pipeline calcula métricas por chunk e por gravação. Os scores dos chunks de uma mesma gravação são agregados pela média para produzir uma previsão por gravação.

A seleção entre Linear SVM e CompactBirdCNN utiliza o **F1 Macro por gravação no conjunto de validação**. O conjunto de teste interno é reservado para a avaliação final do modelo selecionado e não participa da escolha do modelo.

Também são registrados tempos separados de treinamento, inferência da validação e cálculo das métricas, permitindo investigar gargalos de I/O, DataLoader, GPU e agregação.

## Estrutura do repositório

```text
BirdCLEF/
├── .github/
│   └── workflows/
│       └── tests.yml
├── artifacts/
│   ├── metadata/
│   ├── metrics/
│   └── models/
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── docs/
│   ├── ARCHITECTURE.md
│   └── EXPERIMENTS.md
├── imgs/
│   ├── analysis/
│   ├── features/
│   └── results/
├── notebooks/
│   ├── birdclef_2024.ipynb
│   └── birdclef_2024.py
├── src/
│   ├── birdclef/
│   │   ├── data/
│   │   │   ├── loading.py
│   │   │   └── preprocessing.py
│   │   ├── features/
│   │   │   └── spectrogram.py
│   │   ├── modeling/
│   │   │   ├── dataset.py
│   │   │   ├── evaluate.py
│   │   │   ├── predict.py
│   │   │   └── train.py
│   │   ├── config.py
│   │   └── __init__.py
│   ├── data/
│   ├── features/
│   └── modeling/
├── tests/
│   ├── conftest.py
│   ├── test_modeling.py
│   ├── test_preprocessing.py
│   └── test_spectrogram.py
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

### Organização do código

- `notebooks/birdclef_2024.ipynb`: notebook interativo para execução e análise.
- `notebooks/birdclef_2024.py`: representação Python em formato Jupytext `py:percent`, com células `# %%` e `# %% [markdown]`.
- `src/birdclef/`: pacote principal, organizado por configuração, carregamento/preparação de dados, extração de características e modelagem.
- `tests/`: testes automatizados de pré-processamento, espectrogramas e modelagem.
- `docs/ARCHITECTURE.md`: documentação da arquitetura do projeto.
- `docs/EXPERIMENTS.md`: registro e comparação dos experimentos.
- `imgs/`: imagens selecionadas de análises, características e resultados.
- `data/`: estrutura para dados brutos, intermediários e processados.
- `artifacts/`: estrutura para metadados, métricas e modelos.

O notebook permanece como fluxo principal de experimentação ponta a ponta. Os módulos em `src/birdclef/` organizam os componentes reutilizáveis do projeto; alterações no notebook e nos módulos devem ser mantidas consistentes.

## Tecnologias

| Tecnologia | Aplicação |
|---|---|
| Python | Linguagem principal |
| Jupyter Notebook e Jupytext | Experimentação e manutenção do notebook em formato Python `percent` |
| Librosa e SoundFile | Leitura, reamostragem e processamento de áudio |
| NumPy e Pandas | Manipulação de arrays e metadados |
| scikit-learn | Linear SVM, padronização e métricas |
| PyTorch | Dataset, CNN, treinamento e inferência |
| Matplotlib e Seaborn | Visualização e análise exploratória |
| Joblib | Persistência do modelo SVM |
| Kaggle CLI | Download dos arquivos da competição |
| pytest | Testes automatizados |

## Instalação

Clone o repositório:

```bash
git clone <URL_DO_REPOSITORIO>
cd BirdCLEF
```

Crie e ative um ambiente virtual.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

Instale as dependências:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Para garantir suporte ao formato atual de autenticação do Kaggle, atualize também o CLI:

```bash
pip install --upgrade kaggle
```

Caso JupyterLab não esteja listado em `requirements.txt`, instale-o separadamente:

```bash
pip install jupyterlab
```

## Autenticação e acesso ao Kaggle

Antes de baixar os dados, entre na página da competição e aceite suas regras: [BirdCLEF 2024 — Kaggle](https://www.kaggle.com/competitions/birdclef-2024).

O notebook utiliza o token atual do Kaggle por meio da variável `KAGGLE_API_TOKEN`. No Google Colab:

1. Abra **Secrets** na barra lateral.
2. Crie um segredo chamado `KAGGLE_API_TOKEN`.
3. Cole diretamente o token gerado em Kaggle → Settings → API Tokens (normalmente iniciado por `KGAT_`).
4. Habilite o acesso do segredo ao notebook.

Use o token puro. **Não é necessário convertê-lo para JSON nem informar `username` e `key` separadamente.**

Em execução local, configure a variável de ambiente antes de iniciar o notebook.

PowerShell:

```powershell
$env:KAGGLE_API_TOKEN = "KGAT_SEU_TOKEN"
```

Linux/macOS:

```bash
export KAGGLE_API_TOKEN="KGAT_SEU_TOKEN"
```

Não coloque o token diretamente no código, no notebook versionado ou no repositório. Não compartilhe o valor do segredo.

## Execução

### Google Colab

1. Abra `notebooks/birdclef_2024.ipynb` no Colab.
2. Configure o segredo `KAGGLE_API_TOKEN`.
3. Execute as células em ordem.
4. O notebook monta o Google Drive e utiliza o SSD temporário da sessão para os arquivos de trabalho.

### Execução local

Com o ambiente virtual ativo e as credenciais do Kaggle configuradas:

```bash
jupyter lab notebooks/
```

Também é possível editar e executar `notebooks/birdclef_2024.py` em um ambiente compatível com Jupytext.

### Testes

Na raiz do repositório, execute:

```bash
pytest
```

Ou, para uma saída mais resumida:

```bash
pytest -q
```

A configuração do pytest está em `pytest.ini`; o workflow de testes está em `.github/workflows/tests.yml`.

## Artefatos e resultados

Durante a execução, o pipeline persiste os dados preparados, metadados de cache, modelos e resultados no diretório persistente configurado em `src/birdclef/config.py` ou, no notebook, nas variáveis de configuração correspondentes.

Entre os artefatos gerados estão:

- Metadados dos splits e mapeamento de classes.
- Shards `X_*.npy` e `y_*.npy` em `float16` e seus manifestos.
- Registros de gravações excluídas por duração e erros reais de processamento.
- Atributos do SVM por shard e modelo treinado.
- Checkpoints da CompactBirdCNN, estado de retomada e histórico de treinamento.
- Métricas, relatórios de classificação, matrizes de confusão e previsões por chunk/gravação.
- Comparação dos modelos na validação e resumo da avaliação final no holdout interno.

Os diretórios `artifacts/` e `imgs/` do repositório podem ser utilizados para selecionar e versionar resultados relevantes. Dados brutos, caches grandes, checkpoints temporários e credenciais não devem ser adicionados ao Git.

## Limitações e próximos passos

- Concluir os experimentos e consolidar a comparação entre Linear SVM e CompactBirdCNN.
- Analisar erros por espécie e os efeitos do desbalanceamento e dos rótulos fracos.
- Medir o impacto de diferentes estratégias de aumentação e, em experimentos separados, de janelas maiores de áudio.
- Avaliar a generalização considerando a sobreposição de autores entre os splits.
- Consolidar a separação entre o notebook experimental e os módulos reutilizáveis em `src/birdclef/`.
- Implementar e validar a inferência para soundscapes e a geração do formato oficial de submissão do BirdCLEF 2024.
- Documentar os resultados finais e revisar as limitações antes de considerar a etapa de avaliação concluída.

## Referências

- Klinck, H.; Demkin, M.; Dane, S.; Kahl, S.; Denton, T.; Ramesh, V. **BirdCLEF 2024**. Kaggle, 2024. [Página oficial da competição](https://www.kaggle.com/competitions/birdclef-2024).
- **BirdCLEF 2024 — Dataset e descrição dos dados.** [Kaggle: Data](https://www.kaggle.com/competitions/birdclef-2024/data).
- Chapman, P. et al. **CRISP-DM 1.0: Step-by-step data mining guide.** 2000. [Documento de referência](https://nas.uhcl.edu/boetticher/ML_DataMining/CRISPWP-0800.pdf).

---

Projeto desenvolvido para estudo e aplicação de técnicas de Ciência de Dados, Processamento Digital de Áudio e Machine Learning.

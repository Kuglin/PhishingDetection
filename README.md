# Detecção de phishing em e-mails com stacking multicanal

Código do experimento do artigo sobre detecção de e-mails de phishing/spam com um
**ensemble em stacking** de três canais independentes:

| Canal | Entrada | Modelo |
|---|---|---|
| **Conteúdo** | assunto + corpo | TF-IDF (5.000 atributos) + Regressão Logística **ou** DistilBERT ajustado |
| **URL** | estatísticas das URLs do corpo | Random Forest (100 árvores) |
| **Cabeçalho/metadados** | anexos, idioma (e, na v2, tipos de conteúdo) | Random Forest (100 árvores) |

As probabilidades dos três canais alimentam um meta-classificador (Regressão Logística).
O treino do meta-classificador usa **probabilidades out-of-fold** (`cross_val_predict`, 5 folds),
e todos os resultados são reportados como **média ± desvio-padrão em 5 sementes**.

Base de dados: **MeAJOR** (108.684 e-mails após limpeza; 60.650 legítimos e 48.034 maliciosos).

## Resultados (5 sementes, split estratificado 80/20, ~21,7 mil e-mails de teste)

Média ± desvio-padrão. "Original" é a configuração definida antes dos experimentos;
**v2** é uma melhoria posterior (ver [Ressalvas](#ressalvas-importantes)).

| Configuração | Acurácia | F1 macro |
|---|---|---|
| TF-IDF isolado | 0,9694 ± 0,0009 | 0,9690 ± 0,0009 |
| BERT isolado | 0,9901 ± 0,0004 | 0,9899 ± 0,0004 |
| TF-IDF + URL + cabeçalho (original) | 0,9754 ± 0,0011 | 0,9750 ± 0,0011 |
| BERT + URL + cabeçalho (original) | 0,9904 ± 0,0004 | 0,9902 ± 0,0004 |
| TF-IDF + URL v2 + cabeçalho v2 | 0,9797 ± 0,0010 | 0,9795 ± 0,0011 |
| BERT + URL v2 + cabeçalho v2 | 0,9912 ± 0,0004 | 0,9911 ± 0,0004 |

Canais fracos isolados (original): URL 0,8446 de acurácia; cabeçalho 0,7241.
Os valores por semente estão em `results/*.json`.

## Estrutura do repositório

```
models/
  text_model.py      canal de texto (TF-IDF + LR)
  url_model.py       canal de URL            (variant="v1" | "v2")
  header_model.py    canal de cabeçalho      (variant="v1" | "v2" | "v2s")
  features_v2.py     variáveis adicionais da v2 (URL, tipos de conteúdo, anexos, assunto)
  bert_model.py      canal BERT (DistilBERT): OOF em 5 folds + ajuste final, com cache e checagem de saúde
data/
  prepare_dataset.py preparo antigo do texto (o dataset usado é data/meajor.csv; ver abaixo)
results/             resumos em JSON e as probabilidades do BERT por semente (cache)
legacy/              scripts de protótipo anteriores (não fazem parte do pipeline final)
train_ensamble.py    treina e salva o pipeline original (1 semente) em models/*.pkl
predict_eml.py       aplica o pipeline salvo a arquivos .eml (ver limitações)
experiment_multiseed.py          5 sementes, canais TF-IDF/URL/cabeçalho, ablação, interseção de erros
experiment_bert.py               canal BERT nas 5 sementes (GPU, ~2 h por semente)
experiment_v2.py                 compara variantes v1 / v2 / v2s, com TF-IDF e BERT
experiment_completo.py           todas as tabelas do artigo (usa o cache do BERT)
experiment_insample_vs_oof.py    meta-features in-sample vs out-of-fold (canais originais)
experiment_insample_vs_oof_v2.py idem, com os canais v2
```

## Como reproduzir

### 1. Ambiente

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Para treinar o BERT, use `requirements-bert.txt` e veja a seção [GPU AMD](#gpu-amd-rocm-no-windows).

### 2. Dados

O dataset **não está no repositório**. Baixe o MeAJOR (versão limpa e pré-processada) do Zenodo
(registro `18471483`, arquivo `meajor_cleaned_preprocessed.csv`) e salve como:

```
data/meajor.csv
```

> Confira a licença e a forma de citação do MeAJOR no registro do Zenodo antes de redistribuir qualquer parte dele.

As colunas usadas são `subject`, `body`, `urls`, `url_*`, `attachment_*`, `content_types`,
`sender_domain`, `language` e `label`. `carregar_dados()` (em `experiment_multiseed.py`)
concatena assunto e corpo no campo `text`.

### 3. Experimentos

Todos os comandos são executados na raiz do repositório.

```bash
# Canais TF-IDF + URL + cabeçalho, 5 sementes, ablação e interseção de erros (CPU, poucos minutos)
python experiment_multiseed.py

# Canal BERT, 5 sementes (GPU; ~2 h por semente; retoma de onde parou se interrompido)
python experiment_bert.py 42 7 13 2024 99

# Variantes dos canais secundários (usa o cache do BERT em results/)
python experiment_v2.py

# Tabelas completas do artigo
python experiment_completo.py

# In-sample vs out-of-fold
python experiment_insample_vs_oof.py
python experiment_insample_vs_oof_v2.py
```

Os arquivos `results/bert_distilbert-base-uncased_L256_seed*.npz` guardam as probabilidades
do BERT (OOF no treino e teste) de cada semente, junto com os índices do split. Com eles, os
experimentos `experiment_v2.py`, `experiment_completo.py` e `experiment_insample_vs_oof*.py`
rodam **sem GPU**. Os caches por fold (`*_fold*.npz`, `*_final.npy`) não são versionados.

### Pipeline salvo (uma semente)

```bash
python train_ensamble.py     # salva models/*.pkl (canais originais, semente 42)
python predict_eml.py        # lê .eml em emails/ e escreve resultado_scan.csv
```

## GPU AMD (ROCm no Windows)

O BERT foi treinado em uma **AMD Radeon RX 9060 XT (8 GB)** com PyTorch 2.9.1 + ROCm 7.2.1
(rodas da AMD para Windows, Python 3.12), em `bfloat16`. Parâmetros: DistilBERT
`distilbert-base-uncased` (somente inglês), 256 tokens (mantém o início do texto), 2 épocas,
lote 16, AdamW (lr 2e-5, weight decay 0,01), aquecimento de 6 % e decaimento linear,
corte de gradiente 1,0. Nenhuma busca de hiperparâmetros foi feita.
Cada semente exige 6 ajustes (5 folds + final), cerca de 1 h 55 min de GPU.

Em uma execução anterior a GPU produziu treino numericamente degenerado (acurácia ~50 %).
Por isso `models/bert_model.py` verifica a acurácia de cada fold e do ajuste final
(mínimo de 90 %), grava os resultados em cache só depois de passar e levanta erro caso contrário,
para que uma nova execução retome do ponto em que parou.

## Ressalvas importantes

- **Protocolo e v2.** Os canais originais de URL e cabeçalho foram definidos antes dos
  experimentos. As variantes **v2/v2s foram propostas depois**, após análise exploratória
  agregada da base inteira e dos erros de teste das cinco sementes (que juntas cobrem ~67 % da base).
  Portanto não são uma avaliação confirmatória independente. A vantagem da v2 foi reproduzida
  usando apenas predições out-of-fold do treino (`results/oof_only_check.json`).
- **Variáveis excluídas por vazamento de corpus.** `date`, `source`, o domínio do remetente como
  categoria e a igualdade remetente = destinatário identificam a origem do e-mail (por exemplo,
  `enron.com` é ~0,1 % malicioso e 2007 é quase todo spam do TREC07) e **não** são usadas.
- **Duplicatas.** ~3,5 % dos textos da base são duplicados e não foram removidos; ~4,3 % dos
  textos de teste também aparecem no treino (no BERT, a acurácia sem eles muda pouco: 0,9892 contra 0,9896 na semente 42).
- **BERT só em inglês** e com truncamento no início (256 tokens): cerca de 42 % dos e-mails passam desse tamanho.
  Não foram testados modelo multilíngue nem truncamento início + fim.
- **Os cinco testes se sobrepõem**, então o desvio-padrão entre sementes não mede a incerteza de uma avaliação independente.
- **`predict_eml.py` é uma demonstração, não o pipeline avaliado**: usa só os canais originais (sem v2 nem BERT),
  fixa `language = 0` e extrai as URLs de forma simplificada, sem validação contra a extração do dataset.
- Na semente 42 do BERT, o fold 1 foi reaproveitado (acurácia 0,989) de uma primeira execução, descartada
  por falha numérica da GPU; os demais folds e o ajuste final foram refeitos. As sementes 7, 13, 2024 e 99
  saíram de uma única execução limpa.

## Arquivos em `results/`

| Arquivo | Conteúdo |
|---|---|
| `experiment_multiseed_output.txt` | saída do `experiment_multiseed.py` (canais TF-IDF/URL/cabeçalho) |
| `experiment_bert.json` | BERT e combinações, por semente |
| `experiment_v2.json` | variantes v1/v2/v2s, por semente |
| `experiment_completo.json` | tabelas completas do artigo, por semente |
| `article_numbers_5seeds.json` | ablação, interseção de erros e desempenho por idioma, por semente |
| `insample_vs_oof.json`, `insample_vs_oof_v2.json` | meta-features in-sample vs out-of-fold |
| `oof_only_check.json` | comparação v1/v2/v2s usando só o treino |
| `bert_distilbert-base-uncased_L256_seed*.npz` | probabilidades do BERT (OOF e teste) e índices do split |

## Licença

Defina a licença do código antes de publicar (por exemplo MIT). O dataset segue a licença do MeAJOR.

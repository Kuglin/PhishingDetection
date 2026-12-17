# Detecção de phishing em e-mails com stacking multicanal

Código do experimento do artigo sobre detecção de e-mails de phishing/spam com um
**ensemble em stacking** de três canais independentes:

| Canal | Entrada | Modelo |
|---|---|---|
| **Conteúdo** | assunto + corpo | TF-IDF (5.000 atributos) + Regressão Logística **ou** DistilBERT ajustado |
| **URL** | estatísticas e estrutura das URLs do corpo | Random Forest (100 árvores) |
| **Cabeçalho/metadados** | anexos, idioma, tipos de conteúdo | Random Forest (100 árvores) |

As probabilidades dos três canais alimentam um meta-classificador (Regressão Logística).
O treino do meta-classificador usa **probabilidades out-of-fold** (`cross_val_predict`, 5 folds),
e todos os resultados são reportados como **média ± desvio-padrão em 5 sementes**.

Base de dados: **MeAJOR** (108.684 e-mails com rótulo válido; 60.650 legítimos e 48.034 maliciosos).

## Resultados (5 sementes, split estratificado 80/20, ~21,7 mil e-mails de teste)

Média ± desvio-padrão. **Final** = canais de URL e cabeçalho com variáveis estendidas
(`models/`); **baseline** = canais originais (`baseline/`), definidos antes dos experimentos.

| Configuração | Acurácia | F1 macro |
|---|---|---|
| TF-IDF isolado | 0,9694 ± 0,0009 | 0,9690 ± 0,0009 |
| BERT isolado | 0,9901 ± 0,0004 | 0,9899 ± 0,0004 |
| TF-IDF + URL + cabeçalho, **final** | 0,9797 ± 0,0010 | 0,9795 ± 0,0011 |
| BERT + URL + cabeçalho, **final** | 0,9912 ± 0,0004 | 0,9911 ± 0,0004 |
| TF-IDF + URL + cabeçalho, baseline | 0,9754 ± 0,0011 | 0,9750 ± 0,0011 |
| BERT + URL + cabeçalho, baseline | 0,9904 ± 0,0004 | 0,9902 ± 0,0004 |

Canais secundários isolados: URL 0,8855 (final) contra 0,8446 (baseline); cabeçalho 0,8128 contra 0,7241.
Os valores por semente estão em `results/*.json`.

## Estrutura do repositório

```
common.py            carregamento dos dados, métricas e lista de sementes
models/              VERSÃO FINAL dos canais
  text_model.py        canal de texto (TF-IDF + LR)
  url_model.py         canal de URL (variáveis estendidas)
  header_model.py      canal de cabeçalho (variáveis estendidas)
  features.py          variáveis de URL, tipos de conteúdo/anexo e assunto
  bert_model.py        canal BERT (DistilBERT): OOF em 5 folds + ajuste final, com cache e checagem de saúde
baseline/            canais originais (só as variáveis do dataset), usados como linha de base
experiments/         scripts que geram os resultados do artigo (executar com `python -m experiments.<nome>`)
  multiseed.py         5 sementes, canais TF-IDF/URL/cabeçalho, ablação, interseção de erros
  bert.py              canal BERT nas 5 sementes (GPU, ~2 h por semente)
  feature_variants.py  baseline x final x final+assunto, com TF-IDF e BERT
  full_analysis.py     todas as tabelas do artigo (usa o cache do BERT)
  insample_vs_oof.py   meta-features in-sample x out-of-fold
  oof_only_check.py    comparação baseline x final usando só o treino
  error_analysis.py    ablação com BERT, interseção de erros e desempenho por idioma (canais baseline)
train_ensemble.py    treina e salva o pipeline final (semente 42) em models/*.pkl
predict_eml.py       aplica o pipeline salvo a arquivos .eml (demonstração; ver ressalvas)
data/                prepare_dataset.py (o dataset é baixado à parte; ver abaixo)
results/             resumos em JSON e as probabilidades do BERT por semente (cache)
docs/                material de apresentação
legacy/              scripts de protótipo anteriores (não fazem parte do pipeline)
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

O dataset **não está no repositório**. Baixe o **MeAJOR** (`meajor_cleaned_preprocessed.csv`) do
[Zenodo, registro 18471483](https://zenodo.org/records/18471483) (DOI `10.5281/zenodo.18471483`,
licença CC BY 4.0) e salve como:

```
data/meajor.csv
```

O arquivo publicado tem 108.685 linhas; uma delas não tem rótulo válido e é descartada por `common.carregar_dados()`,
que também concatena assunto e corpo no campo `text`. Cite os autores do dataset (Cardoso, Vitorino, Mendes, Maia e Praça).

### 3. Experimentos

Todos os comandos são executados na raiz do repositório.

```bash
# Canais TF-IDF + URL + cabeçalho, 5 sementes, ablação e interseção de erros (CPU, poucos minutos)
python -m experiments.multiseed                       # canais finais
python -m experiments.multiseed --channels baseline   # canais originais

# Canal BERT, 5 sementes (GPU; ~2 h por semente; retoma de onde parou se interrompido)
python -m experiments.bert 42 7 13 2024 99

# Comparações que usam o cache do BERT em results/ (sem GPU)
python -m experiments.feature_variants
python -m experiments.full_analysis
python -m experiments.oof_only_check
python -m experiments.error_analysis
python -m experiments.insample_vs_oof --channels baseline
python -m experiments.insample_vs_oof --channels extended
```

Os arquivos `results/bert_distilbert-base-uncased_L256_seed*.npz` guardam as probabilidades do BERT
(OOF no treino e teste) de cada semente, junto com os índices do split; com eles, os experimentos
acima rodam **sem GPU**. Os caches por fold (`*_fold*.npz`, `*_final.npy`) não são versionados.

### Pipeline salvo (uma semente)

```bash
python train_ensemble.py     # salva models/*.pkl (canais finais, semente 42)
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

Os experimentos com TF-IDF rodaram em dois ambientes na mesma máquina (Windows): Python 3.13 com
scikit-learn 1.8.0 (execuções iniciais) e Python 3.12.16 com scikit-learn 1.9.1, transformers 5.23.0 e
PyTorch 2.9.1+ROCm 7.2.1 (BERT e análises posteriores). Os resultados dos canais não neurais coincidiram
nas casas decimais reportadas.

## Ressalvas importantes

- **Configuração final definida após os resultados.** Os canais originais (`baseline/`) foram definidos
  antes dos experimentos. As variáveis estendidas (`models/features.py`) foram propostas depois, após análise
  exploratória agregada da base inteira e dos erros de teste das cinco sementes (que juntas cobrem ~67 % da base).
  Portanto a comparação baseline x final não é uma avaliação confirmatória independente. A vantagem da versão
  final foi reproduzida usando apenas predições out-of-fold do treino (`results/oof_only_check.json`).
- **Variáveis excluídas por vazamento de corpus.** `date`, `source`, o domínio do remetente como
  categoria e a igualdade remetente = destinatário identificam a origem do e-mail (por exemplo,
  `enron.com` é ~0,1 % malicioso e 2007 é quase todo spam do TREC07) e **não** são usadas.
  As variáveis do assunto também ficam de fora da configuração final, pois repetem informação do canal de texto
  (`include_subject=True` em `models/header_model.py` só para a comparação).
- **Origem e rótulo dos dados.** No arquivo, os registros com rótulo válido vêm de `trec5`, `trec6` e `trec7`
  (coleções do TREC Spam Track). O rótulo 1 é descrito no Zenodo como phishing, mas é provável que boa parte
  seja spam comum.
- **Duplicatas.** ~3,5 % dos textos da base são duplicados e não foram removidos; ~4,3 % dos
  textos de teste também aparecem no treino (no BERT, a acurácia sem eles muda pouco: 0,9892 contra 0,9896 na semente 42).
- **BERT só em inglês** e com truncamento no início (256 tokens): cerca de 42 % dos e-mails passam desse tamanho.
  Não foram testados modelo multilíngue nem truncamento início + fim.
- **Os cinco testes se sobrepõem**, então o desvio-padrão entre sementes não mede a incerteza de uma avaliação independente.
- **`predict_eml.py` é uma demonstração, não o pipeline avaliado**: não inclui o BERT, não detecta o idioma
  (entra como desconhecido) e extrai as variáveis do `.eml` de forma simplificada, sem validação contra a extração do dataset.
- Na semente 42 do BERT, o fold 1 foi reaproveitado (acurácia 0,989) de uma primeira execução, descartada
  por falha numérica da GPU; os demais folds e o ajuste final foram refeitos. As sementes 7, 13, 2024 e 99
  saíram de uma única execução limpa.

## Arquivos em `results/`

| Arquivo | Conteúdo |
|---|---|
| `multiseed_baseline_output.txt` | saída de `experiments.multiseed --channels baseline` |
| `bert_baseline.json` | BERT e combinações com os canais baseline, por semente |
| `feature_variants.json` | baseline x final x final+assunto, por semente |
| `full_analysis.json` | tabelas completas do artigo, por semente |
| `error_analysis.json` | ablação, interseção de erros e desempenho por idioma (canais baseline), por semente |
| `insample_vs_oof_baseline.json`, `insample_vs_oof_extended.json` | meta-features in-sample x out-of-fold |
| `oof_only_check.json` | comparação baseline x final usando só o treino |
| `bert_distilbert-base-uncased_L256_seed*.npz` | probabilidades do BERT (OOF e teste) e índices do split |

Nos JSONs, `baseline` designa os canais originais e `extended` os canais finais.

## Licença

Defina a licença do código antes de divulgar (por exemplo MIT). O dataset segue a licença CC BY 4.0 do MeAJOR.

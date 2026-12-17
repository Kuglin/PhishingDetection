# Canais originais (linha de base)

Esta pasta guarda os canais de **URL** e de **cabeçalho/metadados** da configuração original do
experimento, que usava só as variáveis já presentes no dataset:

| Canal | Variáveis |
|---|---|
| URL | `url_count`, `url_length_max`, `url_length_avg`, `url_subdom_max`, `url_subdom_avg` |
| Cabeçalho | `attachment_count`, `has_attachments`, `language` |

A configuração **final** (pasta `models/`) acrescenta variáveis estruturais das URLs e dos tipos de
conteúdo/anexo (`models/features.py`). Os módulos daqui existem apenas para reproduzir a comparação
entre as duas configurações (`experiments/feature_variants.py`, `experiments/insample_vs_oof.py --channels baseline`,
`experiments/oof_only_check.py` etc.). Nada neste diretório é usado pelo pipeline final.

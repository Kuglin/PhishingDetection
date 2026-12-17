"""Análise completa: todas as tabelas, para os canais secundários baseline (original) e
extended (final), com o canal de conteúdo em TF-IDF e em DistilBERT
(lido do cache em results/), nas 5 sementes.

Além do que feature_variants.py calcula, registra por semente:
  - precisão e revocação por classe de cada canal;
  - ablação completa (conteúdo, +URL, +metadados, +ambos) e pesos, para baseline e extended;
  - interseção de erros detalhada;
  - cruzamento exato entre as decisões do ensemble e as do canal de conteúdo
    (erros corrigidos e erros introduzidos pela integração);
  - efeito das mensagens de teste cujo texto também aparece no treino;
  - desempenho por idioma.

Uso (na raiz do repositório): python -m experiments.full_analysis   -> results/full_analysis.json
"""
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from baseline.header_model import train_header_model as train_header_baseline
from baseline.url_model import train_url_model as train_url_baseline
from common import SEEDS, carregar_dados
from models.features import add_features
from models.header_model import train_header_model
from models.text_model import train_text_model
from models.url_model import train_url_model

CANAIS_SECUNDARIOS = {
    "baseline": (train_url_baseline, train_header_baseline),
    "extended": (train_url_model, train_header_model),
}


def metricas(y, pred):
    acc = accuracy_score(y, pred)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return {"accuracy": float(acc), "f1_macro": float(f.mean()), "n_erros": int((pred != y).sum()),
            "p0": float(p[0]), "r0": float(r[0]), "p1": float(p[1]), "r1": float(r[1])}


def executar(df, seed):
    tr, te = train_test_split(df, test_size=0.2, random_state=seed, stratify=df["label"])
    y_tr, y_te = tr["label"].to_numpy(), te["label"].to_numpy()

    oof, tst = {}, {}
    _, _, oof["texto"], tst["texto"] = train_text_model(tr, te, seed=seed)
    for v, (fn_url, fn_hdr) in CANAIS_SECUNDARIOS.items():
        _, oof["url_" + v], tst["url_" + v] = fn_url(tr, te, seed=seed)
        _, _, oof["meta_" + v], tst["meta_" + v] = fn_hdr(tr, te, seed=seed)
    d = np.load(f"results/bert_distilbert-base-uncased_L256_seed{seed}.npz")
    assert np.array_equal(d["train_index"], tr.index.to_numpy())
    assert np.array_equal(d["test_index"], te.index.to_numpy())
    oof["bert"], tst["bert"] = d["oof"], d["test"]

    pred = {c: (tst[c] >= 0.5).astype(int) for c in tst}
    err = {c: pred[c] != y_te for c in tst}
    res = {"canais": {c: metricas(y_te, pred[c]) for c in tst}}

    def stack(combo):
        m = LogisticRegression(random_state=seed).fit(np.column_stack([oof[c] for c in combo]), y_tr)
        p = m.predict(np.column_stack([tst[c] for c in combo]))
        return p, {c: float(w) for c, w in zip(combo, m.coef_[0])}, float(m.intercept_[0])

    res["config"] = {}
    for cont in ("texto", "bert"):
        for v in ("baseline", "extended"):
            u, h = "url_" + v, "meta_" + v
            r = {}
            for nome, combo in (("cont+url", (cont, u)), ("cont+meta", (cont, h)), ("completo", (cont, u, h))):
                p, pesos, b = stack(combo)
                r[nome] = {**metricas(y_te, p), "pesos": pesos, "intercepto": b}
                if nome == "completo":
                    pf = p
            e = err[cont]
            ens_err = pf != y_te
            recuperavel = e & ~(err[u] & err[h])
            r["intersecao"] = {
                "erros_conteudo": int(e.sum()),
                "ambos_acertam": int((e & ~err[u] & ~err[h]).sum()),
                "url_acerta": int((e & ~err[u]).sum()),
                "meta_acerta": int((e & ~err[h]).sum()),
                "todos_erram": int((e & err[u] & err[h]).sum()),
                "so_conteudo_acerta": int((~e & err[u] & err[h]).sum()),
            }
            r["cruzamento"] = {
                "corrigidos": int((e & ~ens_err).sum()),
                "corrigidos_recuperaveis": int((recuperavel & ~ens_err).sum()),
                "corrigidos_nao_recuperaveis": int((e & ~recuperavel & ~ens_err).sum()),
                "introduzidos": int((~e & ens_err).sum()),
                "recuperaveis": int(recuperavel.sum()),
            }
            res["config"][f"{cont}_{v}"] = r

    for v in ("baseline", "extended"):
        p, pesos, b = stack(("texto", "bert", "url_" + v, "meta_" + v))
        res["config"][f"quatro_{v}"] = {**metricas(y_te, p), "pesos": pesos}
    res["texto_x_bert"] = {"so_texto": int((err["texto"] & ~err["bert"]).sum()),
                           "so_bert": int((~err["texto"] & err["bert"]).sum()),
                           "ambos": int((err["texto"] & err["bert"]).sum())}

    # mensagens de teste cujo texto (assunto + corpo) também aparece no treino
    visto = te["text"].isin(set(tr["text"])).to_numpy()
    res["duplicatas"] = {"teste_com_texto_no_treino": int(visto.sum())}
    for c in ("texto", "bert"):
        res["duplicatas"][c] = {
            "acc_vistas": float((~err[c][visto]).mean()),
            "acc_nao_vistas": float((~err[c][~visto]).mean()),
            "erros_vistas": int(err[c][visto].sum()),
            "erros_nao_vistas": int(err[c][~visto].sum()),
        }

    # valores compostos como "en;en" (mensagens com mais de uma parte) contam como inglês
    ingles = te["language"].astype(str).map(lambda v: set(v.split(";")) == {"en"}).to_numpy()
    res["idioma"] = {"n_nao_ingles": int((~ingles).sum()),
                     "frac_maliciosa_nao_ingles": float(y_te[~ingles].mean())}
    for c in ("texto", "bert"):
        res["idioma"][c] = {"acc_ingles": float((~err[c][ingles]).mean()),
                            "acc_nao_ingles": float((~err[c][~ingles]).mean())}
    return res


def main():
    df = add_features(carregar_dados())
    dup = df.duplicated(subset=["subject", "body"], keep="first")
    grupos = df[df.duplicated(subset=["subject", "body"], keep=False)].groupby(
        ["subject", "body"], dropna=False)
    out = {"base": {
        "n": int(len(df)),
        "registros_repetidos": int(dup.sum()),
        "registros_em_grupos_duplicados": int(df.duplicated(subset=["subject", "body"], keep=False).sum()),
        "grupos_duplicados": int(grupos.ngroups),
        "grupos_com_rotulos_divergentes": int((grupos["label"].nunique() > 1).sum()),
        "linhas_identicas_em_todas_as_colunas": int(df.drop(columns=["text"]).duplicated().sum()),
        "por_fonte": {str(k): {"n": int(len(g)), "frac_maliciosa": float(g["label"].mean())}
                      for k, g in df.groupby("source", dropna=False)},
        "valores_idioma_top": {str(k): int(v) for k, v in df["language"].value_counts().head(5).items()},
        "valores_idioma_distintos": int(df["language"].nunique()),
        "data_min": str(df["date"].dropna().astype(str).str[:4].min()),
        "data_max": str(df["date"].dropna().astype(str).str[:4].max()),
    }}
    for s in SEEDS:
        out[str(s)] = executar(df, s)
        print("semente", s, "ok", flush=True)
        os.makedirs("results", exist_ok=True)
        with open("results/full_analysis.json", "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

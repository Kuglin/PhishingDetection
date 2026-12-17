"""Compara os canais de URL e cabeçalho originais (baseline) com os estendidos (final) e com a
variante estendida + assunto, usando TF-IDF e BERT (lido do cache em results/), nas 5 sementes.

Uso (na raiz do repositório):
    python -m experiments.feature_variants            # sementes padrão
    python -m experiments.feature_variants 42 7       # sementes escolhidas
Saída: results/feature_variants.json
"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from baseline.header_model import train_header_model as train_header_baseline
from baseline.url_model import train_url_model as train_url_baseline
from common import SEEDS, avaliar, carregar_dados
from models.features import add_features
from models.header_model import train_header_model
from models.text_model import train_text_model
from models.url_model import train_url_model

COMBOS = [
    ("url_baseline",), ("url_extended",), ("hdr_baseline",), ("hdr_extended",), ("hdr_extended_subject",),
    ("texto", "url_baseline", "hdr_baseline"),      # linha de base original
    ("texto", "url_extended", "hdr_extended"),
    ("texto", "url_extended", "hdr_extended_subject"),
    ("bert", "url_baseline", "hdr_baseline"),       # linha de base original com BERT
    ("bert", "url_extended"),
    ("bert", "hdr_extended"),
    ("bert", "url_extended", "hdr_extended"),
    ("bert", "url_extended", "hdr_extended_subject"),
]


def executar(df, seed):
    tr, te = train_test_split(df, test_size=0.2, random_state=seed, stratify=df["label"])
    y_tr, y_te = tr["label"].to_numpy(), te["label"].to_numpy()

    oof, tst = {}, {}
    _, _, oof["texto"], tst["texto"] = train_text_model(tr, te, seed=seed)
    _, oof["url_baseline"], tst["url_baseline"] = train_url_baseline(tr, te, seed=seed)
    _, oof["url_extended"], tst["url_extended"] = train_url_model(tr, te, seed=seed)
    _, _, oof["hdr_baseline"], tst["hdr_baseline"] = train_header_baseline(tr, te, seed=seed)
    _, _, oof["hdr_extended"], tst["hdr_extended"] = train_header_model(tr, te, seed=seed)
    _, _, oof["hdr_extended_subject"], tst["hdr_extended_subject"] = train_header_model(
        tr, te, seed=seed, include_subject=True)
    d = np.load(f"results/bert_distilbert-base-uncased_L256_seed{seed}.npz")
    assert np.array_equal(d["train_index"], tr.index.to_numpy()) and np.array_equal(d["test_index"], te.index.to_numpy())
    oof["bert"], tst["bert"] = d["oof"], d["test"]

    res = {}
    for combo in COMBOS:
        if len(combo) == 1:
            pred, pesos = (tst[combo[0]] >= 0.5).astype(int), None
        else:
            m = LogisticRegression(random_state=seed).fit(np.column_stack([oof[c] for c in combo]), y_tr)
            pred = m.predict(np.column_stack([tst[c] for c in combo]))
            pesos = dict(zip(combo, [float(w) for w in m.coef_[0]]))
        met = avaliar(y_te, pred)
        res["+".join(combo)] = {**met, "pesos": pesos, "n_erros": int((pred != y_te).sum())}

    # interseção de erros com o canal de conteúdo = BERT, para os canais secundários baseline e extended
    err = {c: (tst[c] >= 0.5).astype(int) != y_te for c in tst}
    for versao, (u, h) in {"baseline": ("url_baseline", "hdr_baseline"), "extended": ("url_extended", "hdr_extended")}.items():
        for cont in ("texto", "bert"):
            e = err[cont]
            T = int(e.sum())
            nenhum = int((e & err[u] & err[h]).sum())
            res[f"inter_{cont}_{versao}"] = {"erros": T, "recuperaveis_pct": (T - nenhum) / T * 100,
                                             "nenhum_corrige": nenhum}
    return res


def main():
    seeds = [int(s) for s in sys.argv[1:]] or SEEDS
    df = add_features(carregar_dados())   # estatico por linha: sem vazamento
    out = {}
    for s in seeds:
        out[s] = executar(df, s)
        print("semente", s, "ok", flush=True)
        os.makedirs("results", exist_ok=True)
        with open("results/feature_variants.json", "w") as f:
            json.dump(out, f, indent=1)

    sd = lambda v: np.std(v, ddof=1) if len(v) > 1 else float("nan")
    print(f"\n===== média ± dp sobre {len(seeds)} sementes =====")
    for combo in COMBOS:
        k = "+".join(combo)
        acc = [out[s][k]["accuracy"] for s in seeds]
        f1 = [out[s][k]["f1_macro"] for s in seeds]
        er = [out[s][k]["n_erros"] for s in seeds]
        print(f"{k:22s} acc={np.mean(acc):.4f} ± {sd(acc):.4f}  F1={np.mean(f1):.4f} ± {sd(f1):.4f}  erros={np.mean(er):.1f}")

    def par(a, b):
        d = np.array([out[s][a]["f1_macro"] - out[s][b]["f1_macro"] for s in seeds]) * 100
        e = np.array([out[s][b]["n_erros"] - out[s][a]["n_erros"] for s in seeds])
        print(f"{a:22s} vs {b:22s} dF1={d.mean():+.3f} pp (dp {sd(d):.3f}) erros evitados={e.mean():+.1f} {e.tolist()}")

    print("\n===== ganhos pareados =====")
    par("texto+url_extended+hdr_extended", "texto+url_baseline+hdr_baseline")
    par("bert+url_extended+hdr_extended", "bert+url_baseline+hdr_baseline")
    par("bert+url_extended+hdr_extended_subject", "bert+url_extended+hdr_extended")
    par("bert+url_extended+hdr_extended", "bert+url_extended")
    par("bert+url_extended+hdr_extended", "bert+hdr_extended")

    print("\n===== interseção de erros (média por semente) =====")
    for k in ("inter_texto_baseline", "inter_texto_extended", "inter_bert_baseline", "inter_bert_extended"):
        r = [out[s][k]["recuperaveis_pct"] for s in seeds]
        n = [out[s][k]["nenhum_corrige"] for s in seeds]
        print(f"{k:22s} recuperáveis={np.mean(r):.1f}% ± {sd(r):.1f}   nenhum corrige={np.mean(n):.1f} ± {sd(n):.1f}")


if __name__ == "__main__":
    main()

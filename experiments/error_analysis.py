"""Análise de erros nas 5 sementes (canais baseline): ablação com BERT, interseção de erros entre o
canal de conteúdo (TF-IDF ou BERT) e os canais URL/cabeçalho, e desempenho por idioma.

Uso (na raiz do repositório): python -m experiments.error_analysis   -> results/error_analysis.json
"""
import contextlib
import io
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from baseline.header_model import train_header_model
from baseline.url_model import train_url_model
from common import SEEDS, avaliar, carregar_dados
from models.text_model import train_text_model


def main():
    df = carregar_dados()
    out = {}
    for S in SEEDS:
        tr, te = train_test_split(df, test_size=0.2, random_state=S, stratify=df["label"])
        y_tr, y_te = tr["label"].to_numpy(), te["label"].to_numpy()
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, t_oof, t_te = train_text_model(tr, te, seed=S)
            _, u_oof, u_te = train_url_model(tr, te, seed=S)
            _, _, h_oof, h_te = train_header_model(tr, te, seed=S)
        d = np.load(f"results/bert_distilbert-base-uncased_L256_seed{S}.npz")
        assert np.array_equal(d["train_index"], tr.index.to_numpy()) and np.array_equal(d["test_index"], te.index.to_numpy())
        oof = {"texto": t_oof, "url": u_oof, "metadados": h_oof, "bert": d["oof"]}
        tst = {"texto": t_te, "url": u_te, "metadados": h_te, "bert": d["test"]}

        def run(combo):
            if len(combo) == 1:
                return avaliar(y_te, (tst[combo[0]] >= 0.5).astype(int)), None
            m = LogisticRegression(random_state=S).fit(np.column_stack([oof[c] for c in combo]), y_tr)
            pred = m.predict(np.column_stack([tst[c] for c in combo]))
            return avaliar(y_te, pred), dict(zip(combo, [round(float(w), 4) for w in m.coef_[0]]))

        r = {"abl": {}, "err": {}, "lang": {}}
        for combo in [("texto",), ("bert",), ("bert", "url"), ("bert", "metadados"), ("bert", "url", "metadados"),
                      ("texto", "url"), ("texto", "metadados"), ("texto", "url", "metadados")]:
            m, w = run(combo)
            r["abl"]["+".join(combo)] = {"acc": m["accuracy"], "f1": m["f1_macro"], "pesos": w,
                                          "n_erros": int(round((1 - m["accuracy"]) * len(y_te)))}
        err = {c: (tst[c] >= 0.5).astype(int) != y_te for c in tst}
        for nome in ("texto", "bert"):
            e = err[nome]
            T = int(e.sum())
            nenhum = int((e & err["url"] & err["metadados"]).sum())
            r["err"][nome] = {"erros": T, "recuperaveis_pct": (T - nenhum) / T * 100, "nenhum_corrige": nenhum,
                              "url_corrige": int((e & ~err["url"]).sum()),
                              "meta_corrige": int((e & ~err["metadados"]).sum())}
        lang = te["language"].fillna("?").astype(str)
        en = lang.str.fullmatch(r"(en)(;en)*").to_numpy()
        for nome, mask in (("en", en), ("nao_en", ~en)):
            r["lang"][nome] = {"n": int(mask.sum()), "pct_maligno": float(y_te[mask].mean() * 100),
                               "bert": float((~err["bert"][mask]).mean()), "texto": float((~err["texto"][mask]).mean())}
        out[S] = r
        print("semente", S, "ok", flush=True)

    json.dump(out, open("results/error_analysis.json", "w"), indent=1)

    def ms(f):
        v = np.array([f(out[s]) for s in SEEDS])
        return f"{v.mean():.4f} ± {v.std(ddof=1):.4f}"

    print("\n=== ABLAÇÃO (média ± dp, 5 sementes) ===")
    for k in out[SEEDS[0]]["abl"]:
        print(f"{k:26s} acc {ms(lambda o: o['abl'][k]['acc'])}  F1 {ms(lambda o: o['abl'][k]['f1'])}")
    print("\n=== INTERSEÇÃO DE ERROS (média por semente) ===")
    for n in ("texto", "bert"):
        for c in ("erros", "recuperaveis_pct", "nenhum_corrige", "url_corrige", "meta_corrige"):
            v = [out[s]["err"][n][c] for s in SEEDS]
            print(f"{n:6s} {c:18s} média={np.mean(v):8.2f} dp={np.std(v, ddof=1):6.2f}")
    print("\n=== POR IDIOMA ===")
    for g in ("en", "nao_en"):
        print(g, "bert", ms(lambda o: o["lang"][g]["bert"]), "texto", ms(lambda o: o["lang"][g]["texto"]))


if __name__ == "__main__":
    main()

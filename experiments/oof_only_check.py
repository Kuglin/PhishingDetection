"""Compara os canais secundários baseline x extended x extended+assunto usando SOMENTE o treino de cada
semente (nenhuma linha do teste é lida). O meta-classificador é avaliado por validação cruzada
sobre as probabilidades out-of-fold. Também informa a cobertura da base pelos 5 conjuntos de teste.

Uso (na raiz do repositório): python -m experiments.oof_only_check   -> results/oof_only_check.json
"""
import contextlib
import io
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from baseline.header_model import train_header_model as train_header_baseline
from baseline.url_model import train_url_model as train_url_baseline
from common import SEEDS, carregar_dados
from models.features import add_features
from models.header_model import train_header_model
from models.text_model import train_text_model
from models.url_model import train_url_model

COMBOS = {
    "texto+url_baseline+hdr_baseline": ("texto", "url_baseline", "hdr_baseline"),
    "texto+url_extended+hdr_extended": ("texto", "url_extended", "hdr_extended"),
    "texto+url_extended+hdr_extended_subject": ("texto", "url_extended", "hdr_extended_subject"),
    "bert+url_baseline+hdr_baseline": ("bert", "url_baseline", "hdr_baseline"),
    "bert+url_extended+hdr_extended": ("bert", "url_extended", "hdr_extended"),
    "bert+url_extended+hdr_extended_subject": ("bert", "url_extended", "hdr_extended_subject"),
}


def main():
    df = add_features(carregar_dados())

    # cobertura: fração da base que aparece em ao menos um conjunto de teste
    vistos = np.zeros(len(df), dtype=int)
    pos = {i: k for k, i in enumerate(df.index)}
    for s in SEEDS:
        _, te = train_test_split(df, test_size=0.2, random_state=s, stratify=df["label"])
        for i in te.index:
            vistos[pos[i]] += 1
    print(f"linhas em >=1 teste: {np.mean(vistos >= 1) * 100:.1f}% | em >=2: {np.mean(vistos >= 2) * 100:.1f}% "
          f"| em 0: {np.mean(vistos == 0) * 100:.1f}%")

    res = {k: [] for k in COMBOS}
    for s in SEEDS:
        tr, _ = train_test_split(df, test_size=0.2, random_state=s, stratify=df["label"])
        y = tr["label"].to_numpy()
        pequeno = tr.iloc[:10]    # só para satisfazer a assinatura: o teste não é usado
        oof = {}
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, oof["texto"], _ = train_text_model(tr, pequeno, seed=s)
            _, oof["url_baseline"], _ = train_url_baseline(tr, pequeno, seed=s)
            _, oof["url_extended"], _ = train_url_model(tr, pequeno, seed=s)
            _, _, oof["hdr_baseline"], _ = train_header_baseline(tr, pequeno, seed=s)
            _, _, oof["hdr_extended"], _ = train_header_model(tr, pequeno, seed=s)
            _, _, oof["hdr_extended_subject"], _ = train_header_model(tr, pequeno, seed=s, include_subject=True)
        d = np.load(f"results/bert_distilbert-base-uncased_L256_seed{s}.npz")
        assert np.array_equal(d["train_index"], tr.index.to_numpy())
        oof["bert"] = d["oof"]
        cv = StratifiedKFold(5, shuffle=True, random_state=1000 + s)
        for k, combo in COMBOS.items():
            X = np.column_stack([oof[c] for c in combo])
            pred = cross_val_predict(LogisticRegression(random_state=s), X, y, cv=cv)
            res[k].append({"acc": float((pred == y).mean()), "f1": float(f1_score(y, pred, average="macro")),
                           "erros": int((pred != y).sum())})
        print("semente", s, "ok", flush=True)

    json.dump(res, open("results/oof_only_check.json", "w"), indent=1)
    sd = lambda v: np.std(v, ddof=1)
    print("\n=== só treino (CV do meta sobre OOF), média sobre 5 sementes ===")
    for k, r in res.items():
        print(f"{k:42s} acc={np.mean([x['acc'] for x in r]):.4f}  F1={np.mean([x['f1'] for x in r]):.4f}  "
              f"erros={np.mean([x['erros'] for x in r]):.1f}")

    def par(a, b):
        d = np.array([res[a][i]["f1"] - res[b][i]["f1"] for i in range(5)]) * 100
        e = np.array([res[b][i]["erros"] - res[a][i]["erros"] for i in range(5)])
        print(f"{a:42s} vs {b:36s} dF1={d.mean():+.3f} pp (dp {sd(d):.3f}) erros evitados={e.mean():+.1f} {e.tolist()}")

    print("\n=== pareado (só treino) ===")
    par("texto+url_extended+hdr_extended", "texto+url_baseline+hdr_baseline")
    par("bert+url_extended+hdr_extended", "bert+url_baseline+hdr_baseline")
    par("bert+url_extended+hdr_extended_subject", "bert+url_extended+hdr_extended")
    par("texto+url_extended+hdr_extended_subject", "texto+url_extended+hdr_extended")


if __name__ == "__main__":
    main()

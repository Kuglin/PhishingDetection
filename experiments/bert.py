"""Canal BERT (DistilBERT ajustado) nas sementes indicadas e combinações com os demais canais.
Cada semente exige 6 ajustes na GPU (~2 h); o resultado fica em cache em results/ e a execução
retoma de onde parou.

Uso (na raiz do repositório):
    python -m experiments.bert 42 7 13 2024 99                     # canais finais (estendidos)
    python -m experiments.bert 42 --channels baseline              # canais originais
"""
import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from common import avaliar, carregar_dados
from experiments.multiseed import canais_secundarios
from models.bert_model import get_bert_probs
from models.text_model import train_text_model

COMBOS = [
    ("texto",),
    ("bert",),
    ("texto", "bert"),
    ("texto", "url", "metadados"),
    ("bert", "url", "metadados"),
    ("texto", "bert", "url", "metadados"),
]


def executar(df, seed, channels):
    train_url_model, train_header_model = canais_secundarios(channels)
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=seed, stratify=df["label"])
    y_tr, y_te = train_df["label"], test_df["label"]

    _, _, t_oof, t_te = train_text_model(train_df, test_df, seed=seed)
    _, u_oof, u_te = train_url_model(train_df, test_df, seed=seed)
    _, _, h_oof, h_te = train_header_model(train_df, test_df, seed=seed)
    b_oof, b_te = get_bert_probs(
        train_df, test_df, seed,
        save_dir="models/bert_text" if seed == 42 else None,
    )

    oof = {"texto": t_oof, "url": u_oof, "metadados": h_oof, "bert": b_oof}
    te = {"texto": t_te, "url": u_te, "metadados": h_te, "bert": b_te}

    res = {}
    for combo in COMBOS:
        if len(combo) == 1:
            pred = (te[combo[0]] >= 0.5).astype(int)
            pesos = None
        else:
            m = LogisticRegression(random_state=seed).fit(np.column_stack([oof[c] for c in combo]), y_tr)
            pred = m.predict(np.column_stack([te[c] for c in combo]))
            pesos = dict(zip(combo, [float(w) for w in m.coef_[0]]))
        res["+".join(combo)] = {**avaliar(y_te, pred), "pesos": pesos}

    y = y_te.to_numpy()
    e_txt, e_bert = (te["texto"] >= 0.5) != y, (te["bert"] >= 0.5) != y
    res["erros_texto_vs_bert"] = {
        "so_tfidf_erra": int((e_txt & ~e_bert).sum()),
        "so_bert_erra": int((~e_txt & e_bert).sum()),
        "ambos_erram": int((e_txt & e_bert).sum()),
    }
    return res


def main(seeds, channels):
    df = carregar_dados()
    if channels != "baseline":
        from models.features import add_features
        df = add_features(df)   # estático por linha: sem vazamento entre treino e teste
    resultados = {}
    for s in seeds:
        resultados[s] = executar(df, s, channels)
        os.makedirs("results", exist_ok=True)
        with open(f"results/bert_{channels}.json", "w") as f:
            json.dump(resultados, f, indent=1)

    print("\n===== COMBINAÇÕES (média ± desvio padrão sobre %d semente(s)) =====" % len(seeds))
    for combo in COMBOS:
        k = "+".join(combo)
        acc = [resultados[s][k]["accuracy"] for s in seeds]
        f1 = [resultados[s][k]["f1_macro"] for s in seeds]
        sd = lambda v: np.std(v, ddof=1) if len(v) > 1 else float("nan")
        print(f"{k:28s} acc={np.mean(acc):.4f} ± {sd(acc):.4f}   f1_macro={np.mean(f1):.4f} ± {sd(f1):.4f}")

    print("\n===== ERROS TF-IDF vs BERT (média por semente) =====")
    for k in resultados[seeds[0]]["erros_texto_vs_bert"]:
        v = [resultados[s]["erros_texto_vs_bert"][k] for s in seeds]
        print(f"{k:20s} {np.mean(v):.1f}")

    print("\n===== PESOS DO META-MODELO (semente %d) =====" % seeds[0])
    for combo in COMBOS[2:]:
        print("+".join(combo), resultados[seeds[0]]["+".join(combo)]["pesos"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds", nargs="*", type=int, default=[42])
    ap.add_argument("--channels", choices=["baseline", "extended"], default="extended")
    a = ap.parse_args()
    main(a.seeds, a.channels)

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from models.text_model import train_text_model
from models.url_model import train_url_model
from models.header_model import train_header_model

SEEDS = [42, 7, 13, 2024, 99]
CANAIS = ["texto", "url", "metadados"]
COMBOS = [
    ("texto",),
    ("texto", "url"),
    ("texto", "metadados"),
    ("texto", "url", "metadados"),
]


def carregar_dados():
    df = pd.read_csv("data/meajor.csv", low_memory=False)
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df["text"] = df["subject"].fillna("") + " " + df["body"].fillna("")
    return df


def avaliar(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {"accuracy": acc, "precision_macro": p, "recall_macro": r, "f1_macro": f1}


def executar_pipeline(df, seed):
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=seed, stratify=df["label"]
    )
    y_tr, y_te = train_df["label"], test_df["label"]

    _, _, text_oof, text_test_proba = train_text_model(train_df, test_df, seed=seed)
    _, url_oof, url_test_proba = train_url_model(train_df, test_df, seed=seed)
    _, _, header_oof, header_test_proba = train_header_model(train_df, test_df, seed=seed)

    meta_oof = {"texto": text_oof, "url": url_oof, "metadados": header_oof}
    meta_test = {"texto": text_test_proba, "url": url_test_proba, "metadados": header_test_proba}
    pred_canal = {c: (meta_test[c] >= 0.5).astype(int) for c in CANAIS}

    metricas = {c: avaliar(y_te, pred_canal[c]) for c in CANAIS}

    # ENSEMBLE COMPLETO
    meta_full = LogisticRegression(random_state=seed)
    meta_full.fit(np.column_stack([meta_oof[c] for c in CANAIS]), y_tr)
    pred_full = meta_full.predict(np.column_stack([meta_test[c] for c in CANAIS]))
    metricas["ensemble"] = avaliar(y_te, pred_full)
    metricas["pesos"] = dict(zip(CANAIS, meta_full.coef_[0]))

    # ABLAÇÃO: reaproveita as meta-features já calculadas, sem retreinar os modelos base
    ablacao = {}
    for combo in COMBOS:
        if len(combo) == 1:
            pred = pred_canal[combo[0]]
        else:
            X_tr_combo = np.column_stack([meta_oof[c] for c in combo])
            X_te_combo = np.column_stack([meta_test[c] for c in combo])
            m = LogisticRegression(random_state=seed).fit(X_tr_combo, y_tr)
            pred = m.predict(X_te_combo)
        ablacao[combo] = avaliar(y_te, pred)
    metricas["ablacao"] = ablacao

    # INTERSEÇÃO DE ERROS entre os três canais (predição isolada de cada um, limiar 0.5)
    y_te_arr = y_te.to_numpy()
    erros = {c: (pred_canal[c] != y_te_arr) for c in CANAIS}
    metricas["interseccao_erros"] = {
        "so_texto_erra": int((erros["texto"] & ~erros["url"] & ~erros["metadados"]).sum()),
        "texto_erra_url_acerta": int((erros["texto"] & ~erros["url"]).sum()),
        "texto_erra_metadados_acerta": int((erros["texto"] & ~erros["metadados"]).sum()),
        "todos_erram": int((erros["texto"] & erros["url"] & erros["metadados"]).sum()),
        "so_texto_acerta": int((~erros["texto"] & erros["url"] & erros["metadados"]).sum()),
    }

    return metricas


def main():
    df = carregar_dados()
    resultados = [executar_pipeline(df, s) for s in SEEDS]

    print("\n===== MÉDIA ± DESVIO PADRÃO POR MODELO (n=%d sementes) =====" % len(SEEDS))
    for modelo in CANAIS + ["ensemble"]:
        acc = [r[modelo]["accuracy"] for r in resultados]
        f1 = [r[modelo]["f1_macro"] for r in resultados]
        print(
            f"{modelo:12s}  acc={np.mean(acc):.4f} ± {np.std(acc, ddof=1):.4f}   "
            f"f1_macro={np.mean(f1):.4f} ± {np.std(f1, ddof=1):.4f}"
        )

    print("\n===== PESOS DO META-MODELO (média ± desvio padrão) =====")
    for canal in CANAIS:
        pesos = [r["pesos"][canal] for r in resultados]
        print(f"{canal:12s}  {np.mean(pesos):.4f} ± {np.std(pesos, ddof=1):.4f}")

    print("\n===== ABLAÇÃO (acc / f1_macro, média ± desvio padrão) =====")
    for combo in COMBOS:
        acc = [r["ablacao"][combo]["accuracy"] for r in resultados]
        f1 = [r["ablacao"][combo]["f1_macro"] for r in resultados]
        nome = " + ".join(combo)
        print(
            f"{nome:30s}  acc={np.mean(acc):.4f} ± {np.std(acc, ddof=1):.4f}   "
            f"f1_macro={np.mean(f1):.4f} ± {np.std(f1, ddof=1):.4f}"
        )

    print("\n===== INTERSEÇÃO DE ERROS (contagem média ± desvio padrão por semente) =====")
    for chave in resultados[0]["interseccao_erros"]:
        vals = [r["interseccao_erros"][chave] for r in resultados]
        print(f"{chave:30s}  {np.mean(vals):.1f} ± {np.std(vals, ddof=1):.1f}")

    return resultados


if __name__ == "__main__":
    main()

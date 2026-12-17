"""Utilitários compartilhados por treino e experimentos."""
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

SEEDS = [42, 7, 13, 2024, 99]


def carregar_dados():
    """Lê data/meajor.csv, descarta linhas sem rótulo válido e cria o campo `text` (assunto + corpo)."""
    df = pd.read_csv("data/meajor.csv", low_memory=False)
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df["text"] = df["subject"].fillna("") + " " + df["body"].fillna("")
    return df


def avaliar(y_true, y_pred):
    """Acurácia e métricas macro (precisão, revocação, F1 = média dos F1 por classe)."""
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": acc, "precision_macro": p, "recall_macro": r, "f1_macro": f1}

import pandas as pd


url = "https://zenodo.org/records/18471483/files/meajor_cleaned_preprocessed.csv?download=1"

df = pd.read_csv(url, low_memory=False)

print(df.columns)

# ===== TEXTO =====
df["text"] = df["subject"].fillna("") + " " + df["body"].fillna("")

# ===== LABEL =====
df["label"] = pd.to_numeric(df["label"], errors="coerce")
df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)

# ===== LIMPEZA =====
df = df.dropna(subset=["text", "label"])
df = df.drop_duplicates(subset=["text"])

# ===== DATASET TEXTO =====
df_text = df[["text", "label"]].copy()
df_text.to_csv("data/meajor_text.csv", index=False)

print("Dataset pronto")
print(df_text.head())
print(df_text["label"].value_counts())
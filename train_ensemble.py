"""Treina e salva o pipeline final (canais estendidos, semente 42) em models/*.pkl.

Uso (na raiz do repositório): python train_ensemble.py
"""
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from common import carregar_dados
from models.features import add_features
from models.header_model import train_header_model
from models.text_model import train_text_model
from models.url_model import train_url_model

SEED = 42

# CARREGAR DADOS (data/meajor.csv; ver README)
df = add_features(carregar_dados())

# SPLIT ÚNICO (estratificado por classe)
train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=SEED, stratify=df["label"]
)

# TREINAR MODELOS BASE
text_model, vectorizer, text_train, text_test = train_text_model(train_df, test_df, seed=SEED)
url_model, url_train, url_test = train_url_model(train_df, test_df, seed=SEED)
header_model, language_map, header_train, header_test = train_header_model(train_df, test_df, seed=SEED)

# STACKING (meta-features de treino out-of-fold)
X_train_meta = np.vstack([text_train, url_train, header_train]).T
X_test_meta = np.vstack([text_test, url_test, header_test]).T

# META-MODEL
meta_model = LogisticRegression(random_state=SEED)
meta_model.fit(X_train_meta, train_df["label"])

# AVALIAÇÃO
y_pred = meta_model.predict(X_test_meta)

print("\n===== RESULT =====")
print(classification_report(test_df["label"], y_pred, digits=4))

# PESOS DO META-MODEL
print("\nPesos do ensemble (texto, url, header):")
print(meta_model.coef_)

# SALVAR MODELOS
joblib.dump(vectorizer, "models/vectorizer.pkl")
joblib.dump(text_model, "models/text_model.pkl")
joblib.dump(url_model, "models/url_model.pkl")
joblib.dump(header_model, "models/header_model.pkl")
joblib.dump(language_map, "models/language_map.pkl")
joblib.dump(meta_model, "models/meta_model.pkl")

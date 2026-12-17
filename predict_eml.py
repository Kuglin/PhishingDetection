"""Aplica o pipeline final salvo (train_ensemble.py) a arquivos .eml.

Demonstração: a extração de variáveis a partir do .eml é simplificada e não foi validada
contra a extração usada para construir o dataset. O idioma não é detectado (entra como
desconhecido) e o canal BERT não faz parte deste pipeline salvo.

Uso (na raiz do repositório): python predict_eml.py     (lê emails/*.eml, escreve resultado_scan.csv)
"""
import os
import re
from email import policy
from email.parser import BytesParser
from email.utils import parseaddr

import joblib
import numpy as np
import pandas as pd

from models.features import URL_FEATURES, add_features, header_features


def carregar_modelos():
    return {
        "vectorizer": joblib.load("models/vectorizer.pkl"),
        "text": joblib.load("models/text_model.pkl"),
        "url": joblib.load("models/url_model.pkl"),
        "header": joblib.load("models/header_model.pkl"),
        "meta": joblib.load("models/meta_model.pkl"),
        "language_map": joblib.load("models/language_map.pkl"),
    }


def load_eml(path):
    with open(path, "rb") as f:
        return BytesParser(policy=policy.default).parse(f)


def extract(msg):
    subject = msg["subject"] or ""
    body = ""
    content_types, attachment_types, attachments = [], [], 0

    for part in msg.walk():
        if part.is_multipart():
            continue
        if part.get_filename():
            attachments += 1
            attachment_types.append(part.get_content_type())
        else:
            content_types.append(part.get_content_type())
            if part.get_content_type() == "text/plain":
                body += part.get_content()

    urls = re.findall(r'https?://\S+', body)
    domain = parseaddr(str(msg["from"] or ""))[1].rpartition("@")[2].lower()

    lengths = [len(u) for u in urls]
    subdomains = [u.count('.') for u in urls]
    return {
        "subject": subject,
        "body": body,
        "urls": "\n".join(urls) if urls else np.nan,
        "url_count": len(urls),
        "url_length_max": max(lengths) if lengths else 0,
        "url_length_avg": sum(lengths) / len(lengths) if lengths else 0,
        "url_subdom_max": max(subdomains) if subdomains else 0,
        "url_subdom_avg": sum(subdomains) / len(subdomains) if subdomains else 0,
        "attachment_count": attachments,
        "has_attachments": int(attachments > 0),
        "language": np.nan,   # idioma não detectado: o mapa do treino o codifica como -1
        "content_types": ";".join(content_types),
        "attachment_types": ";".join(attachment_types) if attachment_types else np.nan,
        "sender_domain": domain,
    }


def predict_eml(path, modelos):
    row = extract(load_eml(path))
    df = add_features(pd.DataFrame([row]))
    df["language"] = df["language"].map(modelos["language_map"]).fillna(-1).astype(int)

    text = row["subject"] + " " + row["body"]
    text_prob = modelos["text"].predict_proba(modelos["vectorizer"].transform([text]))[:, 1][0]
    url_prob = modelos["url"].predict_proba(df[URL_FEATURES].fillna(0))[:, 1][0]
    header_prob = modelos["header"].predict_proba(df[header_features()].fillna(0))[:, 1][0]

    print("Text prob:", text_prob)
    print("URL prob:", url_prob)
    print("Header prob:", header_prob)

    return modelos["meta"].predict_proba(np.array([[text_prob, url_prob, header_prob]]))[:, 1][0]


def scan_folder(folder_path, modelos):
    results = []

    for file in os.listdir(folder_path):
        if file.endswith(".eml"):
            path = os.path.join(folder_path, file)

            try:
                prob = predict_eml(path, modelos)

                if prob > 0.8:
                    label = " PHISHING"
                elif prob > 0.5:
                    label = " SUSPEITO"
                else:
                    label = " LEGÍTIMO"

                print(f"{file} → {label} ({prob:.4f})")

                results.append({
                    "file": file,
                    "probability": prob,
                    "classification": label
                })

            except Exception as e:
                print(f"{file} → ERRO: {e}")

    return results


if __name__ == "__main__":
    folder = "emails"

    if not os.path.exists(folder):
        print("Pasta não encontrada.")
    else:
        resultados = scan_folder(folder, carregar_modelos())
        pd.DataFrame(resultados).to_csv("resultado_scan.csv", index=False)

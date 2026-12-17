"""Variáveis dos canais de URL e de cabeçalho/metadados, além das originais do dataset.

Todas são calculadas linha a linha, sem estatística aprendida do conjunto de treino,
então podem ser computadas uma vez sobre o dataframe inteiro sem vazamento.

Ficam deliberadamente de fora variáveis que identificam o corpus de origem:
`date`, `source`, o domínio do remetente como categoria e a igualdade
remetente == destinatário (marca os e-mails internos da Enron, quase todos legítimos).
"""
import re
from urllib.parse import urlparse

import numpy as np
import pandas as pd

FREEMAIL = {"gmail.com", "yahoo.com", "hotmail.com", "aol.com", "msn.com", "live.com", "outlook.com",
            "mail.com", "yahoo.co.uk", "hotmail.co.uk", "yahoo.com.br", "gmx.com", "gmx.net"}
SHORTENERS = {"bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly", "tiny.cc"}
_IP = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")

URL_COLS = ["u_n_dominios", "u_frac_https", "u_ip", "u_arroba", "u_prof_caminho", "u_query_max",
            "u_hifens_max", "u_digitos_max", "u_pontos_max", "u_encurtador", "u_porta",
            "u_tld_len_max", "u_n_dominios_registrados", "u_len_media"]
HEADER_COLS = ["h_html", "h_so_html", "h_n_partes", "h_grupo_anexo", "h_freemail"]
SUBJECT_COLS = ["s_len", "s_re_fw", "s_maiusc", "s_exclam"]

BASE_URL_COLS = ["url_count", "url_length_max", "url_length_avg", "url_subdom_max", "url_subdom_avg"]
BASE_HEADER_COLS = ["attachment_count", "has_attachments", "language"]
URL_FEATURES = BASE_URL_COLS + URL_COLS


def header_features(include_subject=False):
    return BASE_HEADER_COLS + HEADER_COLS + (SUBJECT_COLS if include_subject else [])


_ATT_GROUPS = (("pdf", 1), ("word", 2), ("excel", 3), ("powerpoint", 4), ("octet", 5), ("zip", 6),
               ("image", 7), ("pgp", 8), ("vcard", 9), ("text", 10))


def _url_row(s):
    if not isinstance(s, str):
        return [0] * len(URL_COLS)
    urls = [u.strip().strip('"') for u in s.split("\n") if u.strip()]
    if not urls:
        return [0] * len(URL_COLS)
    hosts, paths, qs, hyph, digs, dots, tld = [], [], [], [], [], [], []
    https = ips = ats = short = ports = 0
    for u in urls:
        try:
            p = urlparse(u if "://" in u else "http://" + u)
            h = (p.hostname or "").lower()
        except ValueError:
            continue
        hosts.append(h)
        paths.append(p.path.count("/"))
        qs.append(len(p.query))
        https += p.scheme == "https"
        ips += bool(_IP.match(h))
        ats += "@" in u
        hyph.append(h.count("-"))
        digs.append(sum(c.isdigit() for c in h))
        dots.append(h.count("."))
        short += h in SHORTENERS
        ports += ":" in p.netloc.rsplit("@", 1)[-1]
        tld.append(len(h.rsplit(".", 1)[-1]))
    n = max(len(hosts), 1)
    registrados = {h.rsplit(".", 2)[-2] if h.count(".") >= 1 else h for h in hosts}
    return [len(set(hosts)), https / n, int(ips > 0), int(ats > 0), max(paths or [0]), max(qs or [0]),
            max(hyph or [0]), max(digs or [0]), max(dots or [0]), int(short > 0), int(ports > 0),
            max(tld or [0]), len(registrados), float(np.mean([len(u) for u in urls]))]


def _att_group(s):
    if not isinstance(s, str):
        return 0
    s = s.lower()
    for k, g in _ATT_GROUPS:
        if k in s:
            return g
    return 11


def add_features(df):
    """Devolve uma cópia de df com as colunas da variante estendida (idempotente)."""
    if URL_COLS[0] in df.columns:
        return df
    df = df.copy()
    urls = pd.DataFrame([_url_row(s) for s in df["urls"]], index=df.index, columns=URL_COLS)

    ct = df["content_types"].fillna("").astype(str)
    sd = df["sender_domain"].fillna("").astype(str)
    subj = df["subject"].fillna("").astype(str)
    hdr = pd.DataFrame({
        "h_html": ct.str.contains("html").astype(int),
        "h_so_html": (ct.str.contains("html") & ~ct.str.contains("plain")).astype(int),
        "h_n_partes": ct.str.count(";") + 1,
        "h_grupo_anexo": df["attachment_types"].map(_att_group),
        "h_freemail": sd.isin(FREEMAIL).astype(int),
        "s_len": subj.str.len(),
        "s_re_fw": subj.str.lower().str.match(r"^(re|fw|fwd):").astype(int),
        "s_maiusc": subj.map(lambda x: sum(c.isupper() for c in x) / max(len(x), 1)),
        "s_exclam": subj.str.count(r"[!$]"),
    }, index=df.index)
    return pd.concat([df, urls, hdr], axis=1)

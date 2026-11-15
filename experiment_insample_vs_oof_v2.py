"""In-sample x out-of-fold nas 5 sementes (mesmos splits estratificados do restante do artigo).
In-sample = meta-features de treino geradas por cada canal avaliado nos proprios dados de treino
(protocolo original). OOF = cross_val_predict(cv=5) (protocolo corrigido). Teste identico nos dois."""
import contextlib
import io
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from experiment_multiseed import carregar_dados, avaliar
from models.features_v2 import HEADER_COLS, URL_COLS, add_v2_columns
from models.header_model import train_header_model
from models.text_model import train_text_model
from models.url_model import train_url_model

SEEDS = [42, 7, 13, 2024, 99]
URL_F = ["url_count", "url_length_max", "url_length_avg", "url_subdom_max", "url_subdom_avg"]
df = add_v2_columns(carregar_dados())
out = {}
for s in SEEDS:
    tr, te = train_test_split(df, test_size=0.2, random_state=s, stratify=df["label"])
    y_tr, y_te = tr["label"].to_numpy(), te["label"].to_numpy()
    with contextlib.redirect_stdout(io.StringIO()):
        t_model, vec, t_oof, t_te = train_text_model(tr, te, seed=s)
        u_model, u_oof, u_te = train_url_model(tr, te, seed=s, variant="v2")
        h_model, lmap, h_oof, h_te = train_header_model(tr, te, seed=s, variant="v2")
    t_in = t_model.predict_proba(vec.transform(tr["text"]))[:, 1]
    u_in = u_model.predict_proba(tr[URL_F + URL_COLS].fillna(0))[:, 1]
    Xh = tr[["attachment_count", "has_attachments"] + HEADER_COLS].copy()
    Xh["language"] = tr["language"].map(lmap).fillna(-1).astype(int)
    h_in = h_model.predict_proba(Xh[["attachment_count", "has_attachments", "language"] + HEADER_COLS].fillna(0))[:, 1]

    test = np.column_stack([t_te, u_te, h_te])
    r = {}
    for nome, X in (("in_sample", np.column_stack([t_in, u_in, h_in])), ("oof", np.column_stack([t_oof, u_oof, h_oof]))):
        m = LogisticRegression(random_state=s).fit(X, y_tr)
        met = avaliar(y_te, m.predict(test))
        r[nome] = {"acc": met["accuracy"], "f1": met["f1_macro"], "pesos": [float(w) for w in m.coef_[0]],
                   "acc_treino_canais": [float(((X[:, i] >= 0.5) == y_tr).mean()) for i in range(3)]}
    out[s] = r
    print("semente", s, "ok", flush=True)

json.dump(out, open("results/insample_vs_oof_v2.json", "w"), indent=1)
sd = lambda v: np.std(v, ddof=1)
print("\n=== media ± dp, 5 sementes (teste identico nos dois protocolos) ===")
for nome in ("in_sample", "oof"):
    acc = [out[s][nome]["acc"] for s in SEEDS]
    f1 = [out[s][nome]["f1"] for s in SEEDS]
    w = np.array([out[s][nome]["pesos"] for s in SEEDS])
    ac = np.array([out[s][nome]["acc_treino_canais"] for s in SEEDS]).mean(0)
    print(f"{nome:10s} acc={np.mean(acc):.4f} ± {sd(acc):.4f}  F1={np.mean(f1):.4f} ± {sd(f1):.4f}  "
          f"pesos(texto,url,cab)={w.mean(0).round(2).tolist()} ± {w.std(0, ddof=1).round(2).tolist()}  "
          f"acc do canal no proprio treino(texto,url,cab)={ac.round(3).tolist()}")
d = np.array([out[s]["oof"]["f1"] - out[s]["in_sample"]["f1"] for s in SEEDS]) * 100
print(f"dF1 (oof - in_sample) = {d.mean():+.3f} pp (dp {sd(d):.3f}) por semente {np.round(d, 3).tolist()}")
print("\npor semente (pesos in-sample | oof):")
for s in SEEDS:
    print(s, np.round(out[s]["in_sample"]["pesos"], 2).tolist(), "|", np.round(out[s]["oof"]["pesos"], 2).tolist(),
          f"| F1 {out[s]['in_sample']['f1']:.4f} -> {out[s]['oof']['f1']:.4f}")

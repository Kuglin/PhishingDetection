import os
import time

import numpy as np

DEFAULT_MODEL = "distilbert-base-uncased"


def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _tokenize(texts, tokenizer, max_len):
    # corta o texto bruto antes: 256 tokens cabem em ~1.500 caracteres
    texts = [t[:5000] for t in texts]
    return tokenizer(texts, truncation=True, max_length=max_len, padding=False)["input_ids"]


def _collate(ids_list, pad_id, dev):
    import torch
    L = max(len(x) for x in ids_list)
    inp = torch.full((len(ids_list), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(ids_list), L), dtype=torch.long)
    for i, x in enumerate(ids_list):
        inp[i, :len(x)] = torch.tensor(x)
        att[i, :len(x)] = 1
    return inp.to(dev), att.to(dev)


def _predict_proba(model, ids, pad_id, dev, batch_size):
    import torch
    model.eval()
    order = np.argsort([len(x) for x in ids])
    out = np.zeros(len(ids), dtype=np.float64)
    with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.bfloat16):
        for b in range(0, len(ids), batch_size):
            idx = order[b:b + batch_size]
            inp, att = _collate([ids[i] for i in idx], pad_id, dev)
            logits = model(input_ids=inp, attention_mask=att).logits.float()
            out[idx] = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
    return out


def _fit_predict(train_ids, train_y, pred_sets, seed, cfg, pad_id, tag):
    import torch
    from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

    dev = _device()
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(cfg["model_name"], num_labels=2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)

    bs, epochs = cfg["batch_size"], cfg["epochs"]
    n = len(train_ids)
    total = int(np.ceil(n / bs)) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    rng = np.random.default_rng(seed)

    step, t0 = 0, time.time()
    model.train()
    for ep in range(epochs):
        perm = rng.permutation(n)
        for b in range(0, n, bs):
            idx = perm[b:b + bs]
            inp, att = _collate([train_ids[i] for i in idx], pad_id, dev)
            y = torch.as_tensor(train_y[idx], device=dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16):
                loss = model(input_ids=inp, attention_mask=att, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 500 == 0:
                print(f"[bert {tag}] passo {step}/{total} loss={loss.item():.4f} "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    outs = [_predict_proba(model, ids, pad_id, dev, cfg["eval_batch_size"]) for ids in pred_sets]
    return model, outs


def train_bert_model(train_df, test_df, seed=42, model_name=DEFAULT_MODEL, max_len=256,
                     epochs=2, batch_size=16, lr=2e-5, n_folds=5, save_dir=None,
                     cache_prefix=None, min_acc=0.90):
    """Canal BERT: probabilidades out-of-fold no treino (n_folds) e, no teste,
    as de um modelo ajustado no treino completo. Mesmo contrato dos outros canais.

    Cada fold e o fit final sao gravados em disco (cache_prefix) so depois de passar
    numa checagem de saude (acuracia >= min_acc); se falhar, levanta erro e uma nova
    execucao retoma do ponto onde parou."""
    import torch
    from sklearn.metrics import classification_report
    from sklearn.model_selection import StratifiedKFold
    from transformers import AutoTokenizer

    cfg = dict(model_name=model_name, epochs=epochs, batch_size=batch_size, lr=lr, eval_batch_size=128)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tr_ids = _tokenize(train_df["text"].tolist(), tokenizer, max_len)
    te_ids = _tokenize(test_df["text"].tolist(), tokenizer, max_len)
    y = train_df["label"].to_numpy()
    y_te = test_df["label"].to_numpy()
    pad_id = tokenizer.pad_token_id

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(tr_ids))
    for k, (a, b) in enumerate(skf.split(np.zeros(len(y)), y)):
        path = f"{cache_prefix}_fold{k}.npz" if cache_prefix else None
        if path and os.path.exists(path):
            d = np.load(path)
            assert np.array_equal(d["idx"], b), "cache de fold de outro split"
            oof[b] = d["p"]
            print(f"[bert] fold {k + 1}/{n_folds} reaproveitado do cache", flush=True)
            continue
        model, (p,) = _fit_predict([tr_ids[i] for i in a], y[a], [[tr_ids[i] for i in b]],
                                   seed + k, cfg, pad_id, f"fold {k + 1}/{n_folds}")
        del model
        torch.cuda.empty_cache()
        acc = ((p >= 0.5) == y[b]).mean()
        print(f"[bert] fold {k + 1}/{n_folds}: acuracia OOF = {acc:.4f}", flush=True)
        if acc < min_acc:
            raise RuntimeError(f"fold {k + 1}: acuracia OOF {acc:.3f} < {min_acc} (treino degenerado)")
        oof[b] = p
        if path:
            np.savez(path, idx=b, p=p)

    final_path = f"{cache_prefix}_final.npy" if cache_prefix else None
    if final_path and os.path.exists(final_path) and (not save_dir or os.path.isdir(save_dir)):
        test_proba = np.load(final_path)
        print("[bert] fit final reaproveitado do cache", flush=True)
    else:
        model, (test_proba,) = _fit_predict(tr_ids, y, [te_ids], seed, cfg, pad_id, "final")
        acc = ((test_proba >= 0.5) == y_te).mean()
        print(f"[bert] fit final: acuracia no teste = {acc:.4f}", flush=True)
        if acc < min_acc:
            raise RuntimeError(f"fit final: acuracia {acc:.3f} < {min_acc} (treino degenerado)")
        if save_dir:
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
        if final_path:
            np.save(final_path, test_proba)

    print("\n===== RESULT BERT =====")
    print(classification_report(test_df["label"], (test_proba >= 0.5).astype(int), digits=4))
    return oof, test_proba


def get_bert_probs(train_df, test_df, seed, cache_dir="results", **kwargs):
    """Como train_bert_model, mas reaproveita o resultado em disco (cada semente leva horas)."""
    tag = f"{kwargs.get('model_name', DEFAULT_MODEL).split('/')[-1]}_L{kwargs.get('max_len', 256)}_seed{seed}"
    path = os.path.join(cache_dir, f"bert_{tag}.npz")
    if os.path.exists(path):
        d = np.load(path)
        assert np.array_equal(d["train_index"], train_df.index.to_numpy()) and \
            np.array_equal(d["test_index"], test_df.index.to_numpy()), "cache de outro split"
        print(f"[bert] cache encontrado: {path}")
        return d["oof"], d["test"]

    os.makedirs(cache_dir, exist_ok=True)
    oof, test = train_bert_model(train_df, test_df, seed=seed,
                                 cache_prefix=os.path.join(cache_dir, f"bert_{tag}"), **kwargs)
    np.savez(path, oof=oof, test=test,
             train_index=train_df.index.to_numpy(), test_index=test_df.index.to_numpy())
    return oof, test

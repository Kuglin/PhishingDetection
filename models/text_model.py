def train_text_model(train_df, test_df, seed=42):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from sklearn.metrics import classification_report

    vectorizer = TfidfVectorizer(max_features=5000)

    X_train = vectorizer.fit_transform(train_df["text"])
    X_test = vectorizer.transform(test_df["text"])

    model = LogisticRegression(random_state=seed)
    model.fit(X_train, train_df["label"])

    # Meta-features de treino out-of-fold: cada probabilidade vem de um fold
    # em que o exemplo NAO foi usado para treinar, evitando o viés otimista
    # de avaliar o modelo nos mesmos dados em que foi ajustado.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_train_proba = cross_val_predict(
        LogisticRegression(random_state=seed), X_train, train_df["label"],
        cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]

    # AVALIAÇÃO
    y_pred = model.predict(X_test)

    print("\n===== RESULT TEXT =====")
    print(classification_report(test_df["label"], y_pred, digits=4))

    return (
        model,
        vectorizer,
        oof_train_proba,
        model.predict_proba(X_test)[:, 1]
    )
def train_header_model(train_df, test_df, seed=42, include_subject=False):
    """Canal de cabeçalho/metadados (versão final): anexos e idioma do dataset mais tipos de
    conteúdo, grupo do anexo e bandeira de e-mail gratuito (models/features.py).
    include_subject=True acrescenta variáveis do assunto (não usado na configuração final, pois
    repetem informação do canal de texto). A versão só com anexos + idioma está em
    baseline/header_model.py."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from sklearn.metrics import classification_report

    from models.features import add_features, header_features

    train_df, test_df = add_features(train_df), add_features(test_df)
    train_df = train_df.copy()
    test_df = test_df.copy()

    # Mapa de idioma -> código fixado a partir do treino e aplicado ao teste
    # (fit/transform), para que o mesmo idioma sempre receba o mesmo código
    # nos dois conjuntos. Idiomas do teste ausentes no treino viram -1.
    language_categories = train_df["language"].astype("category").cat.categories
    language_map = {lang: code for code, lang in enumerate(language_categories)}
    train_df["language"] = train_df["language"].map(language_map).fillna(-1).astype(int)
    test_df["language"] = test_df["language"].map(language_map).fillna(-1).astype(int)

    features = header_features(include_subject)

    X_train = train_df[features].fillna(0)
    X_test = test_df[features].fillna(0)

    model = RandomForestClassifier(n_estimators=100, random_state=seed)
    model.fit(X_train, train_df["label"])

    # Meta-features de treino out-of-fold (ver train_text_model)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_train_proba = cross_val_predict(
        RandomForestClassifier(n_estimators=100, random_state=seed), X_train, train_df["label"],
        cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]

    # AVALIAÇÃO
    y_pred = model.predict(X_test)

    print("\n===== RESULT HEADER =====")
    print(classification_report(test_df["label"], y_pred, digits=4))

    return (
        model,
        language_map,
        oof_train_proba,
        model.predict_proba(X_test)[:, 1]
    )

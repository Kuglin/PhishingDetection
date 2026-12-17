def train_url_model(train_df, test_df, seed=42):
    """Canal de URL (versão final): as 5 estatísticas de URL do dataset mais as variáveis
    estruturais de models/features.py. A versão só com as 5 estatísticas originais está em
    baseline/url_model.py."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from sklearn.metrics import classification_report

    from models.features import URL_FEATURES, add_features

    train_df, test_df = add_features(train_df), add_features(test_df)
    features = URL_FEATURES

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

    print("\n===== RESULT URL =====")
    print(classification_report(test_df["label"], y_pred, digits=4))

    return (
        model,
        oof_train_proba,
        model.predict_proba(X_test)[:, 1]
    )

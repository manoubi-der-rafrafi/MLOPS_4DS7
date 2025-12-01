# evaluation.py

from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix

def train_and_evaluate(model, X_train, y_train, X_test, y_test, verbose=True):
    """
    Entraîne un modèle ML + calcule les métriques.
    """
    # Entraînement
    model.fit(X_train, y_train)

    # Prédiction
    y_pred = model.predict(X_test)

    # Métriques
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average='weighted')
    cm  = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    if verbose:
        print("=== Classification Report ===")
        print(report)
        print("\nAccuracy: {:.2f}%".format(acc * 100))
        print("F1 Score: {:.2f}%".format(f1 * 100))
        print("\nConfusion Matrix:")
        print(cm)

    return {
        "accuracy": acc,
        "f1": f1,
        "confusion_matrix": cm,
        "y_pred": y_pred
    }

# train.py

"""
Script et fonctions d'entraînement du modèle principal (Gradient Boosting).
"""

from pathlib import Path
from typing import Dict, Any, Optional

from joblib import dump

from data_preprocessing import prepare_train_test
from model_builder import build_model
from evaluation import train_and_evaluate


MODEL_PATH = Path("models/gradient_boosting.joblib")


def train_model(
    data_path: str,
    model_path: Path = MODEL_PATH,
    test_size: float = 0.3,
    random_state: int = 0,
    model_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Entraîne le modèle Gradient Boosting sur le CSV donné, évalue et sauvegarde le modèle.

    Retourne un dictionnaire avec les métriques (accuracy, f1, etc.).
    """
    print(f"[TRAIN] Préparation des données depuis : {data_path}")
    X_train, X_test, y_train, y_test = prepare_train_test(
        data_path,
        test_size=test_size,
        random_state=random_state,
    )

    print("[TRAIN] Construction du modèle Gradient Boosting...")
    model_kwargs = model_kwargs or {}
    model = build_model(**model_kwargs)  # => toujours GradientBoostingClassifier

    print("[TRAIN] Entraînement + évaluation...")
    metrics = train_and_evaluate(model, X_train, y_train, X_test, y_test)

    # Sauvegarde du modèle + des noms de colonnes (features) pour la prédiction
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    to_save = {
        "model": model,
        "features": list(X_train.columns),
    }
    dump(to_save, model_path)

    print(f"[TRAIN] Modèle sauvegardé dans : {model_path}")
    print("[TRAIN] Terminé ✅.")

    return metrics

# predict.py

"""
Fonctions de prédiction à partir d'un modèle entraîné (Gradient Boosting).
"""

from pathlib import Path
from typing import Optional

import pandas as pd
from joblib import load

from data_preprocessing import load_raw_data, basic_cleaning


def _prepare_new_data_for_prediction(
    csv_path: str,
    feature_names,
) -> pd.DataFrame:
    """
    Prépare les nouvelles données pour la prédiction :
    - charge le CSV
    - nettoie (dropna)
    - one-hot encoding
    - réindexe les colonnes pour correspondre au modèle entraîné
    """
    # Charger et nettoyer
    df = load_raw_data(csv_path)
    df = basic_cleaning(df)

    # On suppose que le fichier ne contient PAS la colonne "Drug"
    X = df

    # One-hot encoding pour correspondre à l'entraînement
    X_enc = pd.get_dummies(X)

    # IMPORTANT : aligner les colonnes
    X_enc = X_enc.reindex(columns=feature_names, fill_value=0)

    return X_enc, df


def predict_from_file(
    data_path: str,
    model_path: str = "models/gradient_boosting.joblib",
    output_path: Optional[str] = "outputs/predictions.csv",
):
    """
    Charge le modèle Gradient Boosting et prédit sur un fichier CSV donné.
    Sauvegarde les résultats dans un fichier CSV si output_path est spécifié.

    Parameters
    ----------
    data_path : str
        Chemin du fichier CSV à prédire.
    model_path : str
        Chemin du modèle entraîné (.joblib).
    output_path : Optional[str]
        Chemin où sauvegarder les prédictions (CSV).

    Returns
    -------
    pd.DataFrame
        DataFrame contenant les données originales + la colonne Predicted_Label.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"❌ Modèle introuvable : {model_path}.\n"
            f"Lance d'abord l'entraînement avec : python3 main.py train --data chemin.csv"
        )

    print(f"[PREDICT] Chargement du modèle : {model_path}")
    bundle = load(model_path)
    model = bundle["model"]
    feature_names = bundle["features"]

    print(f"[PREDICT] Préparation des données depuis : {data_path}")
    X_new, df_original = _prepare_new_data_for_prediction(
        data_path, feature_names
    )

    print("[PREDICT] Prédiction en cours…")
    y_pred = model.predict(X_new)

    # Fusionner résultats avec les données originales
    df_result = df_original.copy()
    df_result["Predicted_Label"] = y_pred

    # Sauvegarde
    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_result.to_csv(out_path, index=False)
        print(f"[PREDICT] Résultats sauvegardés dans : {out_path}")

    print("[PREDICT] Terminé ✅")
    return df_result

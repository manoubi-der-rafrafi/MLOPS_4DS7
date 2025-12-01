"""
data_preprocessing.py

Fonctions de préparation des données pour le projet de classification de médicaments.
On y retrouve l'équivalent de ce que tu faisais dans le notebook :
- Chargement du CSV
- Nettoyage simple
- Séparation X / y
- Split train/test
- One-hot encoding
- SMOTE sur le train
"""

from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE


def load_raw_data(csv_path: str) -> pd.DataFrame:
    """
    Charge le fichier CSV brut à partir d'un chemin.
    """
    df = pd.read_csv(csv_path)
    return df


def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """
    Nettoyage simple des données.
    Pour l'instant :
      - suppression des lignes avec des valeurs manquantes.

    Tu peux enrichir cette fonction plus tard (outliers, types, etc.).
    """
    df_clean = df.dropna().copy()
    return df_clean


def split_features_target(
    df: pd.DataFrame,
    target_col: str = "Drug"
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Sépare le DataFrame en :
      - X : features (toutes les colonnes sauf target_col)
      - y : target (colonne target_col)

    Équivalent à :
        X = df.drop(["Drug"], axis=1)
        y = df["Drug"]
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def train_test_split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.3,
    random_state: int = 0
):
    """
    Split les données en train/test.

    Équivalent à :
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=0
        )
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y  # garde la même distrib de classes
    )
    return X_train, X_test, y_train, y_test


def one_hot_encode_train_test(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Applique un one-hot encoding sur X_train et X_test.

    Dans le notebook, tu avais :
        X_train = pd.get_dummies(X_train)
        X_test  = pd.get_dummies(X_test)

    Ici, en plus, on aligne les colonnes pour être sûr que
    X_train et X_test ont exactement les mêmes features.
    """
    X_train_enc = pd.get_dummies(X_train)
    X_test_enc = pd.get_dummies(X_test)

    # Alignement des colonnes (très important)
    X_train_enc, X_test_enc = X_train_enc.align(
        X_test_enc,
        join="left",
        axis=1,
        fill_value=0
    )

    return X_train_enc, X_test_enc


def apply_smote(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 0
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Applique SMOTE pour rééquilibrer les classes du train.

    Équivalent à :
        from imblearn.over_sampling import SMOTE
        X_train, y_train = SMOTE().fit_resample(X_train, y_train)
    """
    smote = SMOTE(random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    return X_resampled, y_resampled


def prepare_train_test(
    csv_path: str,
    target_col: str = "Drug",
    test_size: float = 0.3,
    random_state: int = 0
):
    """
    Pipeline complet de préparation des données pour l'entraînement :

    1. Charger le CSV
    2. Nettoyer les données
    3. Séparer X / y
    4. Split train/test
    5. One-hot encoding
    6. SMOTE sur le train

    Retourne :
        X_train, X_test, y_train, y_test
    """
    print(f"[PREP] Chargement des données depuis : {csv_path}")
    df = load_raw_data(csv_path)

    print("[PREP] Nettoyage des données...")
    df = basic_cleaning(df)

    print("[PREP] Séparation X / y...")
    X, y = split_features_target(df, target_col=target_col)

    print("[PREP] Split train / test...")
    X_train, X_test, y_train, y_test = train_test_split_data(
        X, y,
        test_size=test_size,
        random_state=random_state
    )

    print("[PREP] One-hot encoding (train/test)...")
    X_train, X_test = one_hot_encode_train_test(X_train, X_test)

    print("[PREP] Application de SMOTE sur le train...")
    X_train, y_train = apply_smote(X_train, y_train, random_state=random_state)

    print("[PREP] Données prêtes ✅")
    return X_train, X_test, y_train, y_test

# model_builder.py

"""
Construction du modèle de classification utilisé dans le projet.
Ici : uniquement GradientBoostingClassifier.
"""

from sklearn.ensemble import GradientBoostingClassifier


def build_gradient_boosting():
    """
    Construit et retourne un GradientBoostingClassifier
    avec des hyperparamètres raisonnables.
    """
    return GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )


def build_model():
    """
    Alias générique pour construire le modèle principal du projet.
    Ici, c'est *toujours* un GradientBoostingClassifier.
    """
    return build_gradient_boosting()

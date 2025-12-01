# model_builder.py

"""
Construction du modèle de classification utilisé dans le projet.
Ici : uniquement GradientBoostingClassifier, avec hyperparamètres configurables.
"""

from sklearn.ensemble import GradientBoostingClassifier


def build_gradient_boosting(
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    max_depth: int = 3,
    random_state: int = 42,
):
    """
    Construit et retourne un GradientBoostingClassifier
    avec des hyperparamètres configurables.
    """
    return GradientBoostingClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=random_state,
    )


def build_model(**kwargs):
    """
    Alias générique pour construire le modèle principal du projet.
    Ici, c'est *toujours* un GradientBoostingClassifier.
    """
    return build_gradient_boosting(**kwargs)

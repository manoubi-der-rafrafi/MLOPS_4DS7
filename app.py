# app.py

from pathlib import Path
from typing import Optional, Dict, Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from joblib import load
from pydantic import BaseModel

from data_preprocessing import basic_cleaning
from train import train_model


MODEL_PATH = Path("models/gradient_boosting.joblib")

app = FastAPI(title="Drug Classification API")
app.mount("/static", StaticFiles(directory="static"), name="static")

# CORS pour permettre l'accès depuis une page servie en local (ex: http://127.0.0.1:5500)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ======== SCHEMAS D'ENTRÉE =========

class DrugFeatures(BaseModel):
    Age: int
    Sex: str
    BP: str
    Cholesterol: str
    Na_to_K: float


class RetrainRequest(BaseModel):
    data_path: str = "drug200.csv"
    n_estimators: Optional[int] = None
    learning_rate: Optional[float] = None
    max_depth: Optional[int] = None
    random_state: int = 42
    test_size: float = 0.3


# ======== ROUTE /predict =========

@app.post("/predict")
def predict_drug(features: DrugFeatures):
    # Vérifier que le modèle existe
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Modèle introuvable : {MODEL_PATH}. Lancez 'make train' d'abord."
        )

    # Charger le modèle
    bundle = load(MODEL_PATH)
    model = bundle["model"]
    feature_names = bundle["features"]

    # Convertir l'entrée en DataFrame
    df = pd.DataFrame([features.dict()])

    # Nettoyage
    df = basic_cleaning(df)

    # One-hot encoding
    X = pd.get_dummies(df)

    # Alignement des colonnes du modèle
    X = X.reindex(columns=feature_names, fill_value=0)

    # Prédiction
    pred = model.predict(X)[0]

    return {"prediction": pred}


@app.get("/")
def serve_ui():
    """
    Sert la page HTML de test de l'API /predict.
    """
    index_path = Path("static/index.html")
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI statique manquante")
    return FileResponse(index_path)


# ======== ROUTE /retrain =========

@app.post("/retrain")
def retrain_model(payload: RetrainRequest):
    """
    Réentraîne le modèle avec d'éventuels hyperparamètres personnalisés.
    Sauvegarde le modèle au même emplacement et retourne les métriques.
    """
    model_kwargs: Dict[str, Any] = {}
    if payload.n_estimators is not None:
        model_kwargs["n_estimators"] = payload.n_estimators
    if payload.learning_rate is not None:
        model_kwargs["learning_rate"] = payload.learning_rate
    if payload.max_depth is not None:
        model_kwargs["max_depth"] = payload.max_depth

    try:
        metrics = train_model(
            data_path=payload.data_path,
            model_path=MODEL_PATH,
            test_size=payload.test_size,
            random_state=payload.random_state,
            model_kwargs=model_kwargs,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        # erreurs de format de données / hyperparamètres invalides
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Réentraînement impossible: {exc}")

    # Rendre les métriques JSON-sérialisables
    safe_metrics = dict(metrics)
    if "confusion_matrix" in safe_metrics:
        try:
            safe_metrics["confusion_matrix"] = safe_metrics["confusion_matrix"].tolist()
        except Exception:
            pass
    if "y_pred" in safe_metrics:
        try:
            safe_metrics["y_pred"] = list(safe_metrics["y_pred"])
        except Exception:
            pass

    return {
        "message": "Modèle réentraîné et sauvegardé",
        "metrics": safe_metrics,
        "model_path": str(MODEL_PATH),
    }

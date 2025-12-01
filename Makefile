# ========= CONFIG =========

PYTHON      := python3
VENV_DIR    := venv
PYTHON_VENV := $(VENV_DIR)/bin/python
PIP_VENV    := $(VENV_DIR)/bin/pip

# Fichier de données par défaut (tu peux le changer à l'appel : make train DATA=...)
DATA        ?= drug200.csv

# Fichier de données pour la prédiction (par défaut = DATA)
PREDICT_DATA ?= $(DATA)

# Fichier de sortie pour les prédictions
OUTPUT      ?= outputs/predictions.csv


# ========= RÈGLES PRINCIPALES =========

# Crée l'environnement virtuel
venv:
	$(PYTHON) -m venv $(VENV_DIR)

# Installe les dépendances dans le venv
install: venv
	$(PIP_VENV) install -r requirements.txt

# Prépare les données (juste pour vérifier que tout va bien)
prepare:
	$(PYTHON_VENV) main.py prepare --data $(DATA)

# Entraîne le modèle Gradient Boosting et le sauvegarde
train:
	$(PYTHON_VENV) main.py train --data $(DATA)

# Fait des prédictions avec le modèle déjà entraîné
predict:
	$(PYTHON_VENV) main.py predict --data $(PREDICT_DATA) --output $(OUTPUT)

# Lance l'API FastAPI en local
api:
	$(VENV_DIR)/bin/uvicorn app:app --reload --host 127.0.0.1 --port 8000

# Pipeline complet : venv + install + train
setup:
	$(PYTHON) -m venv $(VENV_DIR)
	$(PIP_VENV) install -r requirements.txt
	$(PYTHON_VENV) main.py train --data $(DATA)

# Nettoyage des fichiers générés
clean:
	rm -rf models
	rm -rf outputs
	rm -rf __pycache__
	find . -name "*.pyc" -delete
	find . -name "__pycache__" -type d -exec rm -rf {} +


# ========= AIDE =========

help:
	@echo "Commandes disponibles :"
	@echo "  make venv           - Créer l'environnement virtuel"
	@echo "  make install        - Installer les dépendances"
	@echo "  make prepare        - Préparer les données (split, encodage, SMOTE)"
	@echo "  make train          - Entraîner le modèle Gradient Boosting"
	@echo "  make predict        - Faire des prédictions sur un fichier CSV"
	@echo "  mak

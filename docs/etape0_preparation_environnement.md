# Étape 0 — Préparez l'environnement de travail

## Objectif
Mettre en place un environnement Python isolé et reproductible pour le projet, avec toutes les dépendances scoring + MLOps.

## Résultats attendus
- `pyproject.toml` avec dépendances
- Environnement virtuel fonctionnel (`uv sync` ok)
- Structure de dossiers en place
- Données brutes présentes dans `data/`

## Tâches

### 0.1 Initialisation du projet
- [x] `uv init` / configurer `pyproject.toml`
- [x] Contraindre Python à 3.10–3.12 (conflit numba/shap sur 3.13)
- [x] Dépendances data & viz : `pandas`, `numpy`, `matplotlib`, `seaborn`, `missingno`
- [x] Dépendances modélisation : `scikit-learn`, `imbalanced-learn`, `xgboost`, `lightgbm`, `shap`
- [x] Dépendances MLOps : `mlflow`, `optuna`
- [x] Notebooks : `jupyter`, `ipykernel`, `ipywidgets`
- [x] `uv sync` exécuté avec succès

### 0.2 Structure de dossiers
- [x] `data/` (non versionné, CSV > 100 Mo)
- [x] `docs/` (fiches d'étape, contexte)
- [x] `notebook/` (exploration + restitution)
- [x] `outputs/` (figures, exports)
- [x] `src/` (code réutilisable — détail dans `analyse_kernels_kaggle.md`)

### 0.3 Fichiers de config
- [x] `.gitignore` (venv, mlruns, CSV, kernels Kaggle de référence)
- [x] `.env.example` (`MLFLOW_TRACKING_URI`)
- [x] `README.md` initial

### 0.4 Données brutes
- [x] Télécharger la compétition **Home Credit Default Risk** depuis Kaggle
  (`https://www.kaggle.com/competitions/home-credit-default-risk/data`)
- [x] Déposer les 8 CSV dans `data/` (~2.6 Go)
- [x] Vérifier la lecture : `application_train.csv` = 307 511 × 122, `TARGET` à 8.07 % de 1

### 0.5 Premier commit
- [ ] `git init` si pas déjà fait
- [ ] Vérifier que le `.gitignore` filtre bien les gros CSV et `mlruns/`
- [ ] Premier commit (structure + docs + `pyproject.toml` + `uv.lock`)

## Points de vigilance
- **Ne pas** versionner les CSV (gitignore actif sur `data/*.csv`).
- **Ne pas** versionner `mlruns/` ni `mlartifacts/` (trop volumineux, éphémères).
- Python **3.13 incompatible** avec la chaîne `shap → numba` au moment de l'init.

## Statut : TERMINÉ (reste à faire le premier commit)

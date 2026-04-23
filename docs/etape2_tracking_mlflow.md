# Étape 2 — Traquez les expérimentations avec MLflow

## Objectif
Mettre en place un **tracking systématique** des expérimentations de modélisation avec MLflow : paramètres, métriques, artefacts, modèles. Ouvrir l'**UI MLflow** pour visualiser et comparer les runs.

## Prérequis
- Étape 0 terminée (`mlflow` installé dans le venv)
- Étape 1 en cours ou terminée (dataset prêt à l'entraînement)

## Résultats attendus
- Un **experiment** MLflow dédié (ex. `home-credit-scoring`)
- Plusieurs **runs** visibles dans l'UI, avec params / metrics / artefacts
- Convention de nommage et tags documentée
- Capture d'écran de l'UI comme livrable

## Tâches

### 2.1 Configuration MLflow
- [ ] Vérifier l'installation : `uv run mlflow --version`
- [ ] Définir la tracking URI (fichier local dans un premier temps) :
  ```python
  mlflow.set_tracking_uri("./mlruns")
  ```
- [ ] (Option) Variable d'env `MLFLOW_TRACKING_URI` dans `.env`
- [ ] S'assurer que `.gitignore` exclut `mlruns/` et `mlartifacts/`

### 2.2 Création de l'experiment
- [ ] `mlflow.set_experiment("home-credit-scoring")`
- [ ] Structurer les sous-experiments par phase si utile (`baseline`, `multi-algos`, `optim-metier`)

### 2.3 Intégration dans le notebook d'entraînement
- [ ] Wrapper d'entraînement :
  ```python
  with mlflow.start_run(run_name="lgbm_baseline"):
      mlflow.log_params({...})
      # ... fit ...
      mlflow.log_metrics({...})
      mlflow.lightgbm.log_model(model, "model", signature=signature)
  ```
- [ ] Logger **systématiquement** :
  - [ ] **Params** : hyperparamètres modèle, stratégie CV, random_state, stratégie d'équilibrage
  - [ ] **Metrics** : AUC (train + val + OOF), accuracy, recall classe 1, F1, **score métier** (fonction définie dès l'étape 3.1)
  - [ ] **Artefacts** : matrice de confusion, courbe ROC, PR, courbe coût/seuil, feature importance
  - [ ] **Modèle** : `mlflow.sklearn.log_model` ou `mlflow.lightgbm.log_model` selon l'algo
  - [ ] **Signature** (`mlflow.models.infer_signature`) : schéma des features d'entrée
  - [ ] **Tags** : version du dataset (hash ou date), git commit, user
- [ ] (Option) `mlflow.autolog()` pour un modèle compatible, afin de voir ce qu'il capte automatiquement

### 2.4 UI MLflow
- [ ] Lancer l'UI : `uv run mlflow ui` (par défaut sur `http://localhost:5000`)
- [ ] Vérifier l'affichage des runs
- [ ] Tester les **comparaisons** : sélection de plusieurs runs → vue parallèle des metrics
- [ ] **Capture d'écran** à sauvegarder dans `outputs/mlflow_ui.png`

### 2.5 Convention de nommage
- [ ] Documenter dans ce fichier (ou dans le notebook) :
  - Noms de runs : `{algo}_{strategy}_{feature_version}` (ex. `lgbm_classweight_v1`)
  - Tags obligatoires : `git_commit`, `dataset_version`, `model_family`
  - Attention à ne **pas** dumper de gros pickles (`log_artifact` avec retenue)

## Points de vigilance
- **Toujours** lancer MLflow depuis le `.venv` du projet (conflits de versions sinon).
- **Ne pas** oublier de taguer / nommer les runs : l'UI devient vite illisible sans conventions.
- **Ne pas** logger des artefacts trop volumineux (datasets entiers, pickles massifs) — ça sature l'UI et le disque.
- **Toujours** logger la signature du modèle : c'est obligatoire pour le serving (étape 4).
- `mlflow ui` sur `localhost:5000` peut entrer en conflit avec d'autres services → utiliser `--port 5001` si besoin.

## Outils
- `mlflow` (tracking + UI)
- `mlflow.models.infer_signature`
- `mlflow.lightgbm`, `mlflow.sklearn`, `mlflow.xgboost`

## Ressources
- [MLflow Tracking](https://mlflow.org/docs/latest/tracking.html)
- [MLflow Autologging](https://mlflow.org/docs/latest/tracking/autolog.html)

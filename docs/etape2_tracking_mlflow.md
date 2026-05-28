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
- [x] Vérifier l'installation : `uv run mlflow --version`
- [x] Définir la tracking URI — **SQLite retenu** (le backend filesystem `./mlruns` est déprécié depuis février 2026) :
  ```python
  mlflow.set_tracking_uri(f"sqlite:///{ROOT}/mlflow.db")
  ```
  Voir section *Backend de tracking* plus bas pour la justification.
- [ ] *(Option non retenue)* Variable d'env `MLFLOW_TRACKING_URI` dans `.env` — pas de `.env` pour l'instant, l'URI est passée explicitement via `setup_mlflow(...)` dans les notebooks.
- [x] `.gitignore` exclut `mlruns/`, `mlartifacts/` et `mlflow.db`

### 2.2 Création de l'experiment
- [x] `mlflow.set_experiment("home-credit-scoring")` (centralisé dans `setup_mlflow()`)
- [ ] *(Option non retenue pour l'instant)* Sous-experiments par phase (`baseline`, `multi-algos`, `optim-metier`) — on s'appuie plutôt sur les tags (`model_family`, `extra_tags={'phase': ...}`) et la convention de run name. À reconsidérer si l'experiment unique devient illisible.

### 2.3 Intégration dans le notebook d'entraînement
- [x] Wrapper d'entraînement — implémenté dans `src/tracking/mlflow_utils.py::start_run` (context manager) ; utilisé dans `notebook/04_mlflow_setup.ipynb` (smoke test baseline LightGBM).
- [x] Logging systématique validé sur le smoke test :
  - [x] **Params** : `n_estimators`, `learning_rate`, `num_leaves`, `class_weight`, `random_state`, `n_jobs`, `verbose` (la stratégie CV viendra en étape 3 quand on introduira la validation croisée)
  - [x] **Metrics** : `train_auc`, `val_auc`, `val_accuracy`, `val_recall_pos`, `val_f1`, `val_metier_cost` (AUC OOF en étape 3 avec CV)
  - [x] **Artefacts** : `val_confusion_matrix.png`, `val_roc_curve.png`, `val_pr_curve.png`, `val_classification_report.json`, `feature_importance.png` + `feature_importance.csv` (courbe coût/seuil = étape 4)
  - [x] **Modèle** : `mlflow.lightgbm.log_model(model, name="model", ...)` (note : `artifact_path` est déprécié depuis MLflow 2.20, utiliser `name`)
  - [x] **Signature** : `infer_signature(...)` après cast `int → float64` (sinon MLflow refuse les NaN à l'inférence)
  - [x] **Tags obligatoires** injectés par `start_run` : `git_commit` (avec suffixe `-dirty`), `dataset_version` (sha256 court), `model_family`
- [ ] *(Option non retenue)* `mlflow.autolog()` — on préfère le logging explicite via les helpers pour garder le contrôle des noms d'artefacts et métriques.

### 2.4 UI MLflow
- [x] Lancer l'UI : `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` (par défaut sur `http://localhost:5000`)
- [x] Vérifier l'affichage des runs (1 run baseline visible : `lgbm_baseline_v1`)
- [x] Tester les **comparaisons** — à refaire dès qu'on aura ≥ 2 runs en étape 3
- [ ] **Capture d'écran** à sauvegarder dans `outputs/mlflow_ui.png` — **reste à faire** (dossier `outputs/` vide actuellement)

### 2.5 Convention de nommage
- [x] Documentée dans la section *Convention de nommage des runs* plus bas :
  - Format `{algo}_{strategy}_{feature_version}` (ex. `lgbm_classweight_v1`)
  - Tags obligatoires `git_commit`, `dataset_version`, `model_family`
  - Règles de bon usage sur la volumétrie des artefacts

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

---

## Décisions retenues (mises en œuvre)

### Backend de tracking
- **Type** : SQLite
- **URI** : `sqlite:///mlflow.db` (relatif au cwd) ou `sqlite:///{ROOT}/mlflow.db` (absolu, plus robuste)
- **Justification** : le backend filesystem (`./mlruns`) est **déprécié depuis février 2026** par MLflow (`FutureWarning` à l'usage, suppression annoncée). SQLite est désormais le minimum recommandé : zéro setup serveur (un seul fichier `mlflow.db`), supporte toutes les fonctionnalités modernes (Model Registry complet, requêtes SQL ad-hoc, performance accrue). Le fichier `mlflow.db` est gitignored. Migration vers postgres possible plus tard pour un déploiement multi-utilisateurs.
- **Artefacts** : par défaut MLflow stocke quand même les artefacts (images, modèles) sur le filesystem sous `./mlartifacts/` à côté du `mlflow.db`. Seules les méta-données (params, metrics, tags) vont dans la DB.

### Architecture du code
- **Module unique** : `src/tracking/mlflow_utils.py`
- **Importable** : `from src.tracking.mlflow_utils import setup_mlflow, start_run, log_*`
- **Pattern** : context manager `start_run(...)` qui injecte les 3 tags obligatoires automatiquement

### Convention de nommage des runs
Format : `{algo}_{strategy}_{feature_version}`

| Exemple | Algo | Stratégie | Feature version |
|---------|------|-----------|------------------|
| `lgbm_baseline_v1` | LightGBM | défaut, sans rééquilibrage spécifique | `v1` = features étape 1.6 |
| `lgbm_classweight_v1` | LightGBM | `class_weight='balanced'` | idem |
| `lgbm_smote_v1` | LightGBM | SMOTE en preprocessing | idem |
| `logreg_smote_v1` | Régression logistique | SMOTE | idem |
| `xgb_baseline_v2` | XGBoost | défaut | `v2` = features ajoutées en étape 3 |

Le `feature_version` est un compteur manuel (`v1`, `v2`, …) qu'on incrémente quand on ajoute / retire des features dans le pipeline. Ne pas confondre avec le tag `dataset_version` qui est un hash automatique sensible à la moindre modification des parquets.

### Tags obligatoires (injectés par `start_run`)

| Tag | Source | Exemple |
|-----|--------|---------|
| `git_commit` | `git rev-parse --short HEAD`, suffixé `-dirty` si modifs non commitées | `8a92912-dirty` |
| `dataset_version` | SHA256 court (12 car.) des parquets `X_train`, `X_val`, `y_train`, `y_val` | `a3b7f1c2e8d9` |
| `model_family` | Chaîne fixe choisie par l'utilisateur | `lightgbm`, `logreg`, `xgboost` |

Tags optionnels supplémentaires via le paramètre `extra_tags={'phase': 'optim-metier', ...}`.

### Score métier (provisoire — raffiné en étape 4)

**Formule** : `cost = (fn_cost × FN + fp_cost × FP) / n`, avec `fn_cost=10`, `fp_cost=1` par défaut.

**Justification** : un faux négatif (accepter un client qui fait défaut) coûte la perte du capital prêté + intérêts ; un faux positif (refuser un bon client) coûte seulement le manque à gagner sur les intérêts. Ratio 10:1 est un proxy raisonnable en attendant la calibration précise de l'étape 4 (`docs/etape4_optimisation_seuil_metier.md`).

**Loggué dans** : `metrics['val_metier_cost']` (plus c'est bas, mieux c'est).

### Artefacts standards par run
Loggués automatiquement via les helpers `log_*` du module :

| Artefact | Fichier MLflow | Utilité |
|----------|----------------|---------|
| Matrice de confusion | `val_confusion_matrix.png` | Vue rapide TN/FP/FN/TP |
| Courbe ROC | `val_roc_curve.png` | Comparaison visuelle entre runs |
| Courbe Precision-Recall | `val_pr_curve.png` | Plus pertinent que ROC quand déséquilibre fort |
| Classification report | `val_classification_report.json` | Parsable, comparable entre runs |
| Feature importance | `feature_importance.png` + `feature_importance.csv` | Diagnostic + persistance pour comparaison |
| Modèle + signature | `model/` | Reload pour l'inférence (étape 4) |

### Règles de bon usage
- **Ne pas** logger des artefacts > quelques Mo (datasets entiers, pickles massifs) — utiliser `mlflow.log_text` ou `mlflow.log_dict` pour les contenus structurés.
- **Toujours** logger la signature du modèle (`infer_signature`) — sinon `mlflow models serve` refusera de démarrer en étape 4.
- **Toujours** utiliser `start_run` du module (pas `mlflow.start_run` directement) pour garantir l'injection des tags obligatoires.
- Le run name **doit** suivre `{algo}_{strategy}_{feature_version}` : la recherche dans l'UI s'appuie dessus.
- Pour comparer plusieurs runs dans l'UI : cocher les checkboxes des runs → bouton "Compare" → vue parallèle des params et metrics.

### Localisation des outputs
- Méta-données runs (params, metrics, tags) : `./mlflow.db` (SQLite, gitignored)
- Artefacts runs (images, modèles, JSON) : `./mlartifacts/<experiment_id>/<run_id>/artifacts/` (gitignored)
- Capture UI : `outputs/mlflow_ui.png` (livrable étape 2.4, à versionner)
- Module helpers : `src/tracking/mlflow_utils.py` (versionné)
- Notebook smoke test / setup : `notebook/04_mlflow_setup.ipynb` (versionné)

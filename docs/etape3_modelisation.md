# Étape 3 — Modélisez et expérimentez avec plusieurs algorithmes

> Source : § "Étape 3" du PDF OpenClassrooms + exigences email Michaël.

## Objectif
Entraîner différents modèles de classification et comparer leurs performances sur des
métriques **métiers** et **classiques**. Tester plusieurs familles (forêts, boosting, MLP, etc.)
et construire une première version du pipeline d'apprentissage. Intégrer une **validation
croisée** pour évaluer la robustesse.

## Prérequis
- Dataset propre et prêt à l'entraînement (étape 1)
- Nature **déséquilibrée** du jeu de données comprise
- Variables cibles et explicatives identifiées
- Bibliothèques ML installées (étape 0)
- **MLflow paramétré** (étape 2)

## Résultat attendu
- Un ou plusieurs modèles entraînés, avec **validation croisée** et premières métriques d'évaluation

## Tâches

### 3.1 Définition de la fonction de coût métier
Prérequis pour l'étape 4 (*"Avoir défini une fonction de coût métier"*) ; on le fait dès
maintenant pour pouvoir l'utiliser comme métrique dès l'étape 3.
- [x] Implémenter `business_cost(y_true, y_pred, c_fn=10, c_fp=1)` dans `src/modeling/metrics.py`
  - Hypothèse de Michaël : **coût d'un FN = 10 × coût d'un FP**
  - Formule : `(c_fn * FN + c_fp * FP) / n` (normalisé par taille d'échantillon → comparable entre folds)
- [x] Tests unitaires (`tests/test_metrics.py`, **6 tests passent**) : cas trivial, FN only, FP only, équivalence 1 FN ≡ 10 FP, coûts custom, scorer renvoie négatif
- [x] Scorer sklearn réutilisable : `business_cost_scorer = make_scorer(business_cost, greater_is_better=False)` (utilisable directement dans `cross_val_score`, `GridSearchCV`)
- [x] Ancien `metier_cost` retiré de `src/tracking/mlflow_utils.py` ; notebook `04_mlflow_setup.ipynb` migré, la métrique MLflow est désormais `val_business_cost`

### 3.2 Modèles simples (baseline)
Reco PDF : *"Commencer par tester des modèles simples (Logistic Regression, Random Forest)"*
- [x] `DummyClassifier(strategy='stratified')` — ancre basse confirmée (OOF AUC = 0.499, bcost = 0.817)
- [x] `LogisticRegression` (Pipeline `SimpleImputer(median) + StandardScaler + LogReg(solver='liblinear', max_iter=1000)`) — **OOF AUC = 0.762, val AUC = 0.768, val recall+ = 0.04**
- [x] `RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_leaf=20)` — **OOF AUC = 0.741, val AUC = 0.746, val recall+ = 0.00** (prédit la classe 0 partout sans correction du déséquilibre → motive 3.4)
- [x] Runs MLflow `dummy_stratified_v1`, `logreg_baseline_v1`, `rf_baseline_v1` — tags `model_family`, `strategy=none`, `git_commit`, `dataset_version` ; métriques OOF + val + per-fold ; artefacts standards.

**Limitation runtime — sous-échantillonnage train**

Sur WSL2 8 GB, l'entraînement LogReg avec `solver='lbfgs'` ou `'saga'` sur les 246K rows × 800 features fait crasher le kernel (OOM-killer Linux, `anon-rss:6.1 GB` constaté dans `dmesg`). Solutions appliquées dans `notebook/05_modelisation.ipynb` :
- Cast `float64 → float32` au chargement (1.5 GB → 750 MB)
- Sous-échantillonnage **stratifié de X_train à 100K rows** pour LogReg / RF (stratification préservée à 8% défaut). X_val reste full size (61K) → évaluation holdout honnête.
- `LogReg` avec `solver='liblinear'` (C++ mono-thread, < 2 GB RAM) ; RF avec `n_jobs=2` au lieu de `-1` (limite les copies parallèles).

À reconsidérer en étape 3.3 / 3.4 : LightGBM et XGBoost peuvent eux tourner sur le full dataset (gestion native NaN, allocation moins gloutonne).

### 3.3 Modèles plus puissants
Reco PDF : *"Comparer ensuite avec des modèles plus puissants (XGBoost, LightGBM, MLP)"*
- [x] `XGBClassifier` (`n_estimators=200, max_depth=6, learning_rate=0.1, tree_method='hist'`, `scale_pos_weight≈11.4`) — **OOF AUC = 0.758, val AUC = 0.768, val business_cost = 0.526, val recall+ = 0.55** — run `xgb_balanced_v1`
- [x] `LGBMClassifier` (`n_estimators=200, num_leaves=31, learning_rate=0.1`, `scale_pos_weight≈11.4`) — **OOF AUC = 0.763, val AUC = 0.774 (meilleure de tous), val business_cost = 0.514, val recall+ = 0.59** — run `lgbm_balanced_v1`
- [ ] (optionnel) `MLPClassifier` — non réalisé (les deux boosting suffisent comme modèles puissants ; à reconsidérer si besoin)
- [x] Logger chaque run dans MLflow (tag `strategy=scale_pos_weight`)

**Note** : XGB/LGBM gèrent les NaN nativement (pas de `SimpleImputer`) et restent rapides (~146 s CV pour LGBM, ~14× plus rapide que LogReg balanced). Aucun signe d'overfitting (val_AUC ≈ OOF, tous < 0.82). LightGBM = meilleur pouvoir de classement de toute l'étape.

### 3.4 Gestion du déséquilibre des classes
Vigilance PDF : *"Ne pas gérer le déséquilibre des classes biaise l'apprentissage"*
- [x] Choisir et **tester** une stratégie (parmi) :
  - [x] `class_weight` (`'balanced'` pour LogReg / RF) — runs `logreg_balanced_v1`, `rf_balanced_v1`
  - [x] Pondération équivalente pour boosting (`scale_pos_weight≈11.4` pour XGBoost/LightGBM) — runs `xgb_balanced_v1`, `lgbm_balanced_v1` (cf. 3.3), tag `strategy=scale_pos_weight`
  - [ ] Sur-échantillonnage **SMOTE** via `imbalanced-learn` (dans un `imblearn.Pipeline` pour éviter le leakage en CV) — optionnel, non réalisé à ce stade
- [x] Comparer avec la version sans traitement (tableau ci-dessous)
- [x] Logger la stratégie comme tag MLflow (`strategy=class_weight` / `scale_pos_weight`)

**Résultats observés** (5-fold CV sur 100K rows + holdout 61K) :

| Run | val_AUC | val_business_cost | val_recall+ | Δ bcost vs baseline |
|---|---|---|---|---|
| `logreg_balanced_v1` | 0.7669 | **0.5152** | **0.6906** | **−33.8%** |
| `rf_balanced_v1`     | 0.7482 | 0.6217 | 0.3261 | −23.0% |
| `logreg_baseline_v1` | 0.7680 | 0.7781 | 0.0395 | — |
| `rf_baseline_v1`     | 0.7461 | 0.8073 | 0.0000 | — |

Lecture :
- **AUC quasi inchangée** dans les deux cas → `class_weight` ne change pas l'ordre des prédictions, juste le seuil effectif. Confirme que le levier `class_weight` agit sur le coût/recall, pas sur le pouvoir discriminant.
- **LogReg domine nettement RF** une fois équilibré : la pondération de la perte (gradient) est plus directe que la pondération des splits Gini de RF. Connu et confirmé ici.
- **Aucun signe d'overfitting** (val_AUC ≈ OOF_AUC à 0.001 près ; tous < 0.82, sous le seuil d'alerte Michaël).
- Temps de calcul : `liblinear` avec `class_weight` met ~34 min (vs ~25 min baseline), RF reste à ~3.5 min.

### 3.5 Validation croisée stratifiée
Reco PDF : *"Utiliser StratifiedKFold pour conserver la distribution de classes"*
- [x] `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` — implémenté dans `src/modeling/cv.py::cv_evaluate_and_log`, déjà appliqué à 3.2.
- [x] Pour chaque fold : `clone(estimator)`, fit sur le train du fold, predict_proba sur le val du fold → stockage dans `oof_proba`. Pas de leakage (les imputers / scalers se réajustent par fold dans le Pipeline).
- [x] Logging par fold dans MLflow : `fold_auc`, `fold_business_cost`, `fold_fit_time_s` avec `step=fold_idx` (visible comme courbe dans l'UI). Plus les agrégés `oof_auc`, `oof_auc_mean`, `oof_auc_std`, `oof_business_cost`.

### 3.6 Métriques à suivre (PDF)
Toutes loguées automatiquement par `cv_evaluate_and_log` (OOF + val) — cf. `src/modeling/cv.py:155-191`.
- [x] **AUC-ROC** (`oof_auc`, `val_auc`)
- [x] **Recall** sur la classe minoritaire (= classe 1, défauts) (`oof_recall_pos`, `val_recall_pos`)
- [x] **F1-score** (`oof_f1`, `val_f1`)
- [x] **Coût métier personnalisé** (FN > FP) — `business_cost` au seuil 0.5 (`oof_business_cost`, `val_business_cost`)
- [x] **Accuracy** (en contrôle, peu pertinente seule — consigne Michaël) (`oof_accuracy`, `val_accuracy`)
- [x] Confusion matrix (artefact PNG via `log_confusion_matrix`, préfixe `val`)

### 3.7 Tableau comparatif
- [x] Extraire les runs via `mlflow.search_runs` et les comparer dans un DataFrame (cellule récap de `05_modelisation.ipynb`, reconstruite depuis `mlflow.db` → robuste après redémarrage du kernel)
- [x] Trier par **score métier** croissant (priorité) puis **AUC OOF** descendant (contrôle)
- [x] Noter le temps d'entraînement (`cv_total_time_s`)
- [x] Identifier les 2-3 modèles à emmener à l'étape 4

**Comparatif des 7 runs** (trié par `business_cost` OOF — plus bas = mieux) :

| # | Run | strategy | oof_business_cost | val_AUC | val_recall+ | CV time |
|---|---|---|---|---|---|---|
| 🏆 | `logreg_balanced_v1` | class_weight | **0.526** | 0.767 | 0.69 | ~2046 s |
| ⭐ | `lgbm_balanced_v1` | scale_pos_weight | 0.533 | **0.774** | 0.59 | **~146 s** |
| | `xgb_balanced_v1` | scale_pos_weight | 0.545 | 0.768 | 0.55 | ~259 s |
| | `rf_balanced_v1` | class_weight | 0.640 | 0.748 | 0.33 | ~212 s |
| | `logreg_baseline_v1` | none | 0.780 | 0.768 | 0.04 | ~1306 s |
| | `rf_baseline_v1` | none | 0.807 | 0.746 | 0.00 | ~302 s |
| | `dummy_stratified_v1` | none | 0.813 | 0.503 | 0.09 | ~7 s |

**Candidats retenus pour l'étape 4** :
1. **LightGBM** (`lgbm_balanced_v1`) — meilleure AUC (0.774), coût quasi-optimal, ~14× plus rapide ⇒ meilleure marge une fois hyperparamètres **et seuil** optimisés.
2. **LogReg balanced** (`logreg_balanced_v1`) — meilleur `business_cost` brut, baseline interprétable à battre.

Rappel : le `business_cost` est calculé au **seuil 0.5** ; son optimisation (déplacement du seuil) fait partie de l'étape 4 et devrait encore baisser le coût.

## Points de vigilance (PDF)
- **Ne pas tester sans validation croisée** (variance sur un split unique, mauvaise estimation)
- **Ne pas comparer des modèles sur des métriques inadaptées** (accuracy seule sur classes déséquilibrées)
- **Oublier la stratification** sur les classes cibles
- **Ne pas gérer le déséquilibre** (utiliser `class_weight` ou sur-échantillonnage comme SMOTE)
- **Alerte Michaël** : si AUC > 0.82 → suspicion d'**overfitting**, investiguer (split, data leakage, régularisation)

## Outils (PDF)
- **Scikit-learn**
- **XGBoost**
- **LightGBM**
- **imbalanced-learn** (pour SMOTE)
- **MLflow** (tracking — étape 2)

## Conseils et références (hors tâches)
Les kernels Kaggle analysés dans [`analyse_kernels_kaggle.md`](analyse_kernels_kaggle.md) proposent :
- Des valeurs d'hyperparamètres de départ pour LogReg, RandomForest et LightGBM
- Des scores AUC de référence (leaderboard public) pour calibrer ses attentes
- Un pattern de boucle CV + logging

Ces éléments sont **indicatifs** et n'ajoutent pas de tâche obligatoire.

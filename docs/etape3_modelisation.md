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
- [ ] Implémenter `business_cost(y_true, y_pred, c_fn=10, c_fp=1)` dans `src/modeling/metrics.py`
  - Hypothèse de Michaël : **coût d'un FN = 10 × coût d'un FP**
- [ ] Tests unitaires minimaux (cas trivial `y_true == y_pred` → coût = 0)
- [ ] Préparer un **scorer sklearn** réutilisable (`make_scorer(..., greater_is_better=False)`)

### 3.2 Modèles simples (baseline)
Reco PDF : *"Commencer par tester des modèles simples (Logistic Regression, Random Forest)"*
- [ ] `DummyClassifier` — ancre basse
- [ ] `LogisticRegression`
- [ ] `RandomForestClassifier`
- [ ] Logger chaque run dans MLflow (params, metrics, artefacts)

### 3.3 Modèles plus puissants
Reco PDF : *"Comparer ensuite avec des modèles plus puissants (XGBoost, LightGBM, MLP)"*
- [ ] `XGBClassifier`
- [ ] `LGBMClassifier`
- [ ] (optionnel) `MLPClassifier`
- [ ] Logger chaque run dans MLflow

### 3.4 Gestion du déséquilibre des classes
Vigilance PDF : *"Ne pas gérer le déséquilibre des classes biaise l'apprentissage"*
- [ ] Choisir et **tester** une stratégie (parmi) :
  - [ ] `class_weight` (`'balanced'` pour LogReg / RF)
  - [ ] Pondération équivalente pour boosting (`scale_pos_weight` pour XGBoost/LightGBM)
  - [ ] Sur-échantillonnage **SMOTE** via `imbalanced-learn` (dans un `imblearn.Pipeline` pour éviter le leakage en CV)
- [ ] Comparer avec la version sans traitement
- [ ] Logger la stratégie comme tag MLflow

### 3.5 Validation croisée stratifiée
Reco PDF : *"Utiliser StratifiedKFold pour conserver la distribution de classes"*
- [ ] `StratifiedKFold` (5 splits, shuffle, random_state fixé)
- [ ] Pour chaque fold : fit, prédire proba sur validation → stocker OOF
- [ ] Logger l'AUC (et le score métier) par fold

### 3.6 Métriques à suivre (PDF)
- [ ] **AUC-ROC**
- [ ] **Recall** sur la classe minoritaire (= classe 1, défauts)
- [ ] **F1-score**
- [ ] **Coût métier personnalisé** (FN > FP) — avec `business_cost` au seuil 0.5
- [ ] **Accuracy** (en contrôle, peu pertinente seule — consigne Michaël)
- [ ] Confusion matrix (artefact)

### 3.7 Tableau comparatif
- [ ] Extraire les runs via `MlflowClient` et les comparer dans un DataFrame
- [ ] Trier par **score métier** croissant (priorité) puis **AUC OOF** descendant (contrôle)
- [ ] Noter le temps d'entraînement
- [ ] Identifier les 2-3 modèles à emmener à l'étape 4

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

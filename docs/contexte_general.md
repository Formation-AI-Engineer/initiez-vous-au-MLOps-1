# Contexte Général du Projet 6 — Scoring Crédit "Prêt à dépenser" (MLOps partie 1/2)

## Contexte métier

**Client** : **Prêt à dépenser** — société financière proposant des **crédits à la consommation** à une clientèle **sans historique** (ou avec un historique très limité) de prêt.

**Problème** : L'entreprise souhaite se doter d'un outil de **scoring crédit** capable de prédire automatiquement la **probabilité de défaut de paiement** d'un client et de classer la demande en **accordée** ou **refusée**. Au-delà du modèle, le manager veut inaugurer une démarche **MLOps** pour industrialiser le cycle de vie du modèle et pouvoir le faire évoluer régulièrement.

**Interlocuteur principal** :
- **Michaël** — Manager Data Scientist, commanditaire et relais métier

## Rôle

Data Scientist au sein de Prêt à dépenser. Mission en trois volets :

1. **Construire et optimiser** un modèle de classification binaire prédisant le risque de défaut.
2. **Rendre le modèle interprétable** (feature importance globale + locale) pour qu'un chargé d'études comprenne chaque score.
3. **Mettre en place une chaîne MLOps** de bout en bout avec **MLflow** : tracking d'expérimentations, model registry, serving.

## Données

Source : **Home Credit Default Risk** (compétition Kaggle)
Accès : téléchargement manuel depuis <https://www.kaggle.com/competitions/home-credit-default-risk/data>

Le dataset est composé de **7 fichiers CSV** reliés par `SK_ID_CURR` (client) et `SK_ID_BUREAU` / `SK_ID_PREV` (prêts) :

| Fichier | Niveau | Description |
|---------|--------|-------------|
| `application_train.csv` | 1 ligne / client | Table principale avec la cible `TARGET` (0 = remboursé, 1 = défaut) |
| `application_test.csv` | 1 ligne / client | Même structure, sans `TARGET` (jeu de test Kaggle) |
| `bureau.csv` | N / client | Historique de crédits chez d'autres institutions (Credit Bureau) |
| `bureau_balance.csv` | M / crédit Bureau | Historique mensuel des crédits Bureau |
| `previous_application.csv` | N / client | Anciennes demandes de crédit Home Credit |
| `POS_CASH_balance.csv` | M / prêt précédent | Snapshots mensuels des crédits point de vente / cash |
| `credit_card_balance.csv` | M / carte | Snapshots mensuels des cartes de crédit |
| `installments_payments.csv` | N / prêt précédent | Historique détaillé des remboursements d'échéances |

**Volumétrie** : ~307 511 clients dans `application_train`, et plusieurs millions de lignes dans les tables secondaires.

## Variable cible

`TARGET` (dans `application_train.csv`) :
- **0** = le client a remboursé son prêt sans incident
- **1** = le client a connu un défaut de paiement

**Problème de classification binaire fortement déséquilibré** : environ **92 % de 0** et **8 % de 1**. Stratification et pondération des classes sont indispensables.

## Objectifs de l'analyse

1. **Préparation / feature engineering** — produire un dataset propre, fusionné et enrichi à partir des 7 fichiers. S'inspirer de kernels Kaggle existants :
   - EDA : [*Start Here: A Gentle Introduction*](https://www.kaggle.com/code/willkoehrsen/start-here-a-gentle-introduction/notebook)
   - Feature engineering : [*LightGBM with Simple Features*](https://www.kaggle.com/code/jsaguiar/lightgbm-with-simple-features/script)
2. **Modélisation multi-algos** — comparer baseline (Dummy, LogReg), forêts, boosting (XGBoost, LightGBM), éventuellement MLP, sous **validation croisée stratifiée**.
3. **Optimisation** — hyperparamètres via `GridSearchCV` et/ou `Optuna`, puis **optimisation du seuil de décision** selon le coût métier.
4. **Interprétation** — feature importance native + permutation + **SHAP** (global et local).
5. **MLOps** — tracking MLflow, model registry, serving.

## Contraintes et points de vigilance métier

### Coût métier asymétrique

Le coût d'un **faux négatif (FN)** — un mauvais client prédit comme bon, crédit accordé, perte en capital — est estimé **10 fois supérieur** à celui d'un **faux positif (FP)** — un bon client refusé, manque à gagner en marge.

→ Construire un **score métier** :
```
coût = 10 × FN + 1 × FP   (puis normaliser)
```
Le modèle et le **seuil de décision** doivent minimiser ce coût. Le seuil par défaut 0.5 est *quasi-certainement* sous-optimal et doit être ajusté en balayant la plage [0.05, 0.95] sur l'ensemble de validation.

### Métriques à suivre en parallèle

- **Score métier** (cible principale)
- **AUC-ROC** (contrôle / comparaison externe avec Kaggle)
- **Recall classe 1** (capacité à détecter les défauts)
- **F1-score**
- **Accuracy** (mesure trompeuse seule, à garder par contrôle)

### Surapprentissage

Score d'alerte posé par Michaël : si **AUC > 0.82** (score du top 1 Kaggle), **suspicion d'overfitting** — inspecter le split CV, le data leakage potentiel, la régularisation.

### Déséquilibre des classes

Choisir une stratégie et la justifier :
- `class_weight="balanced"` (le plus propre avec logreg / forêts / XGBoost)
- `scale_pos_weight` (XGBoost / LightGBM)
- **SMOTE** via `imbalanced-learn` (sur-échantillonnage synthétique)
- Sous-échantillonnage de la classe majoritaire (risque de perte d'info)

### MLOps — exigences Michaël

- **Tracking MLflow** systématique dans le notebook d'entraînement (hyperparamètres, métriques, artefacts).
- **UI MLflow** fonctionnelle (`mlflow ui`).
- **Model Registry** : le meilleur modèle doit être enregistré, versionné, promu Staging → Production.
- **Serving** : tester `mlflow models serve` et une requête `/invocations`.

## Livrables attendus

1. `pyproject.toml` + environnement virtuel reproductible (uv)
2. Notebooks Jupyter documentés : EDA, feature engineering, modélisation, interprétation
3. Instance MLflow avec expériences tracées + modèle dans le registry
4. Démonstration serving (capture + exemple d'appel)
5. Synthèse / README pour l'équipe métier

## Points d'attention techniques

- **Joinures lourdes** : les fichiers secondaires ont des millions de lignes — agréger (groupby + mean/min/max/sum par `SK_ID_CURR` ou `SK_ID_PREV`) avant jointure, typer les colonnes (`int32`, `float32`) pour économiser la RAM.
- **Data leakage** : ne pas utiliser `SK_ID_CURR` comme feature, ne pas laisser fuiter la cible via un feature engineering post-hoc.
- **Anomalies connues** : `DAYS_EMPLOYED = 365243` est une valeur sentinelle à traiter comme NaN.
- **Encodages** : label-encoding pour les boosting models, one-hot-encoding pour linéaires (attention au nombre de colonnes).
- **Reproductibilité** : fixer `random_state` partout, logger la version des features dans MLflow (tag).
- **MLflow isolé** : toujours lancer depuis `.venv` du projet (pas de pollution des versions).

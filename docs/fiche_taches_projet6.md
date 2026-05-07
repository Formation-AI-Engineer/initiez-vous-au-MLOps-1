# Fiche de suivi — Projet 6

**Sujet** : Élaborez un modèle de scoring crédit (Home Credit Default Risk)
**Finalité** : Classification binaire (défaut de paiement) + démarche MLOps avec MLflow
**Structure officielle** : 4 étapes du PDF OpenClassrooms + une étape 0 de préparation d'environnement.

## Documents du projet

| Document | Description |
|----------|-------------|
| [`contexte_general.md`](contexte_general.md) | Contexte métier, données, enjeux |
| [`analyse_kernels_kaggle.md`](analyse_kernels_kaggle.md) | Synthèse des 2 kernels Kaggle (Koehrsen EDA + Aguiar LightGBM) et plan d'adaptation |
| [`etape0_preparation_environnement.md`](etape0_preparation_environnement.md) | Environnement Python + données brutes |
| [`etape1_preparation_donnees.md`](etape1_preparation_donnees.md) | EDA, nettoyage, feature engineering, jointure, split |
| [`etape2_tracking_mlflow.md`](etape2_tracking_mlflow.md) | Tracking d'expérimentations + UI MLflow |
| [`etape3_modelisation.md`](etape3_modelisation.md) | Multi-algos + CV stratifiée + gestion du déséquilibre |
| [`etape4_optimisation_seuil_metier.md`](etape4_optimisation_seuil_metier.md) | Hyperparamètres + seuil métier + SHAP + Registry + Serving |

## Livrables

| Livrable | Étape | Statut |
|----------|-------|--------|
| `pyproject.toml` + env virtuel (uv) | 0 | [x] |
| Données brutes dans `data/` | 0 | [x] |
| Premier commit git | 0 | [ ] |
| Notebook EDA | 1 | [ ] |
| Notebook nettoyage / fusion / encodage / features | 1 | [~] (1.3 fait, 1.4-1.7 à venir) |
| Dataset préparé (parquet dans `data/processed/`) | 1 | [ ] |
| Modules `src/features/` (code réutilisable pour la pipeline) | 1 | [ ] |
| Tracking MLflow opérationnel + capture UI | 2 | [ ] |
| Convention de nommage runs / tags documentée | 2 | [ ] |
| Fonction `business_cost` + scorer sklearn (`src/modeling/metrics.py`) | 3 | [ ] |
| Notebook modélisation multi-algos avec CV | 3 | [ ] |
| Tableau comparatif des modèles (AUC, score métier, recall1, F1) | 3 | [ ] |
| Notebook optimisation hyperparamètres + seuil | 4 | [ ] |
| Vérification de robustesse (CV du seuil + stabilité) | 4 | [ ] |
| Courbe coût métier vs seuil | 4 | [ ] |
| Notebook interprétabilité (SHAP global + local) | 4 | [ ] |
| Modèle enregistré dans le Model Registry (Production) | 4 | [ ] |
| Serving MLflow testé + exemple d'appel | 4 | [ ] |
| Fiche d'auto-évaluation OpenClassrooms complétée | 4 | [ ] |
| `README.md` final (résultats, reproduction) | 4 | [ ] |

## Vision d'ensemble

```
Étape 0 ──► Étape 1 ──► Étape 2 ──► Étape 3 ──► Étape 4
   │           │            │            │            │
  env        données     tracking    modélisation  optim + seuil
              +EDA       MLflow      multi-algos   + robustesse
                         + UI        + CV          + SHAP
                                     + business_cost + Registry
                                                   + Serving
```

## Points de vigilance transverses (PDF + email Michaël)

- **Déséquilibre des classes** : stratification + stratégie de pondération obligatoires (PDF étape 3).
- **Score métier** : FN = 10 × FP (email Michaël). Le seuil 0.5 par défaut n'est pas l'optimum (PDF étape 4).
- **Alerte overfitting** : AUC > 0.82 = suspicion à investiguer (email Michaël).
- **MLflow isolé** dans le `.venv` ; `mlruns/` et `mlartifacts/` sont gitignorés (PDF étape 2).
- **Tester la robustesse** du modèle et du seuil avant de conclure (PDF étape 4).

## Précision sur les kernels Kaggle

Les deux kernels cités dans l'énoncé ([Koehrsen EDA](https://www.kaggle.com/code/willkoehrsen/start-here-a-gentle-introduction) et [Aguiar LightGBM](https://www.kaggle.com/code/jsaguiar/lightgbm-with-simple-features)) sont **optionnels** — Michaël les recommande comme **inspiration**, pas comme obligation :

> *"C'est optionnel, mais nous vous encourageons à le faire afin de vous permettre de vous focaliser sur l'élaboration du modèle, son optimisation et sa compréhension."*

Les **tâches** de ce projet viennent **exclusivement** des **étapes du PDF** et de **l'email Michaël**. L'analyse détaillée des deux kernels et les recommandations pratiques qui en découlent sont dans [`analyse_kernels_kaggle.md`](analyse_kernels_kaggle.md), à mobiliser selon besoin.

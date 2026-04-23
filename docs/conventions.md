# Conventions du projet

Court recueil des décisions d'organisation prises en cours de projet. À consulter avant d'ajouter du code ou de créer un nouveau notebook.

## Organisation du code : notebooks vs `src/`

### Principe général (MLOps)

- Les **notebooks** sont des outils d'**exploration et de présentation**, pas la source de vérité du pipeline.
- La **logique réutilisable** (transformations, features, entraînement) vit dans des modules Python sous `src/`, testables et appelables depuis un notebook ou un script batch.
- Un notebook doit pouvoir être **rerun end-to-end** de façon autonome (pas de dépendance à un autre notebook ouvert).

### Découpage par phase

**Phase EDA (tâches 1.1 et 1.2) → un notebook par tâche.**
Chaque notebook est une investigation indépendante répondant à une question précise, sans continuité d'état avec les autres.

| Tâche | Notebook |
|-------|----------|
| 1.1 Inspection des fichiers | `notebook/01_inspection.ipynb` |
| 1.2 Analyse de la variable cible | `notebook/02_target_analysis.ipynb` |

**Phase transformation (tâches 1.3 à 1.7) → un seul notebook pipeline + extraction progressive dans `src/preprocessing/`.**

Raisons :
- Ces étapes partagent un **état qui évolue** (le même DataFrame est nettoyé → encodé → fusionné → enrichi). Les scinder obligerait à sauvegarder/recharger les intermédiaires entre chaque notebook.
- Les fonctions extraites dans `src/preprocessing/` serviront aussi à transformer les données d'inférence en étape 3 (modélisation) et à l'étape serving.

Structure cible :
```
notebook/
  03_preprocessing.ipynb      # orchestration + visualisation, fin
src/
  preprocessing/
    clean.py                  # tâche 1.3 — valeurs manquantes, anomalies
    encode.py                 # tâche 1.4 — encodage catégoriel
    fusion.py                 # tâche 1.5 — agrégations + joins
    features.py               # tâche 1.6 — nouvelles features domaine
    split.py                  # tâche 1.7 — X/y, drop IDs, split stratifié
```

Le notebook reste fin : il importe ces fonctions et les enchaîne, avec commentaires et contrôles visuels entre chaque étape.

### Notebooks de modélisation (étape 3+)

Mêmes principes : les fonctions d'entraînement, d'évaluation et de logging MLflow vont dans `src/modeling/`, le notebook pilote et affiche.

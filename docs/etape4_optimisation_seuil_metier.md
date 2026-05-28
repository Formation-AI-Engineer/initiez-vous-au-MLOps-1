# Étape 4 — Optimisez les hyperparamètres et le seuil métier

> Source : § "Étape 4" du PDF OpenClassrooms + exigences email Michaël (model registry + serving + feature importance local/global).

## Objectif
Optimiser les **hyperparamètres** des modèles pour maximiser leurs performances selon
des critères métier. Définir un **seuil de décision optimal** basé sur le coût des erreurs.
**Minimiser le coût métier total** (FN > FP).

Compléter la démarche MLOps exigée par Michaël :
**Model Registry** + **Serving** + **interprétabilité (feature importance globale et locale)**.

## Prérequis
- Plusieurs modèles entraînés (étape 3)
- Performances de base comparées (étape 3.7)
- **Notion de coût d'erreur comprise**
- **Fonction de coût métier définie** (faite à l'étape 3.1 : `business_cost`)

## Résultat attendu
- Un **modèle** avec **hyperparamètres optimisés** et **seuil métier ajusté**
- Interprétabilité globale + locale livrée (mission Michaël point 2)
- Modèle enregistré dans le MLflow **Model Registry** (email Michaël)
- **Serving** MLflow testé (email Michaël)

## Tâches

> **Avancement (notebook `06_optimisation.ipynb`)** : exécuté → ✅ 4.1 · ✅ 4.2 · ⚠️ 4.3 (robustesse via OOF↔holdout) · ✅ 4.4. Code écrit, **en attente d'un Run All complet** → ⏳ 4.5 SHAP · ⏳ 4.6 Model Registry · ⏳ 4.7 Serving · ⏳ 4.8 (checklist livrables, items manuels). Les cases ci-dessous seront cochées après relecture des outputs d'exécution.

### 4.1 Optimisation des hyperparamètres
Reco PDF : *"Utiliser GridSearchCV ou Optuna pour l'optimisation"*
- [x] **GridSearchCV** sur un grid raisonnable pour les 2-3 modèles candidats
  - `cv = StratifiedKFold`
  - Scorer = AUC (threshold-free) **ou** score métier au seuil 0.5
  - *Fait sur LightGBM : grid 8 combos, StratifiedKFold(3), scoring `roc_auc` (24 fits).*
- [ ] (optionnel) **Optuna** pour un balayage plus fin du meilleur modèle
- [x] Logger systématiquement dans MLflow (params + metrics)
  - *`best_params` + `gridsearch_best_auc_cv` loggés dans le run final `lgbm_tuned_full_v1`.*

### 4.2 Optimisation du seuil de décision
Reco PDF : *"Tester différents seuils de classification (de 0.1 à 0.9)"* + *"Tracer la courbe coût vs. seuil pour choisir le meilleur"*
- [x] Récupérer les probabilités **OOF** du meilleur modèle (`cross_val_predict` 5-fold)
- [x] **Balayer les seuils** de 0.1 à 0.9 (pas fin recommandé : 0.01) — *fait sur 0.01→0.99*
- [x] Pour chaque seuil, calculer le **coût métier** avec la fonction définie
- [x] **Tracer** `coût métier vs seuil` et identifier l'optimum
- [x] Justifier le choix du seuil (ne **pas** garder 0.5 sans justification — vigilance PDF)
  - *Optimum OOF = **0.49** (gain marginal de 0.3 % vs 0.5 — courbe coût quasi-plate autour de 0.5, à commenter).*
- [x] Stocker `best_threshold` comme paramètre MLflow du modèle final

### 4.3 Test de robustesse
Vigilance PDF : *"Choisir un modèle sans tester sa robustesse"*
- [x] Vérifier la stabilité du seuil optimal (ex. CV : seuil optimal par fold, écart-type)
  - *Fait autrement : comparaison seuil OOF train (0.49) vs seuil holdout (0.54), écart 0.05 → seuil généralise. La variante "seuil par fold + écart-type" reste possible si besoin.*
- [ ] (optionnel) Bootstrap sur le split de validation
- [x] Logger la stabilité dans MLflow — *`threshold_shift_vs_holdout = 0.05`.*

### 4.4 Évaluation finale
- [x] Évaluer le modèle + seuil optimaux sur le **split de validation** (tenu à l'écart à l'étape 1)
  - *Modèle final ré-entraîné sur le train complet (246K) puis évalué @ seuil 0.49.*
- [x] Reporter : score métier, AUC, recall classe 1, F1, accuracy, matrice de confusion
  - *Holdout : AUC 0.783 · business_cost 0.498 · recall⁺ 0.719 · F1 0.283 · acc 0.706.*
- [x] **Alerte Michaël** : si AUC > 0.82, investiguer l'overfit — *AUC 0.783 < 0.82 → OK.*

### 4.5 Interprétabilité (mission Michaël point 2)
Mission : *"Analyser les features qui contribuent le plus au modèle, d'une manière générale (feature importance globale) et au niveau d'un client (feature importance locale)"*
- [ ] **Importance globale** : feature importance native du modèle (ex. `feature_importances_`) et/ou `permutation_importance`
- [ ] **Importance locale** : explications individuelles (ex. SHAP waterfall pour 2 exemples représentatifs — un bon client, un mauvais)
- [ ] Vérifier la cohérence métier des top features (pas d'IDs, pas de leakage)
- [ ] Sauvegarder les figures dans `outputs/interpretability/`

### 4.6 Model Registry MLflow (email Michaël)
Exigence : *"Réaliser avec MLFlow un stockage centralisé des modèles dans un 'model registry'"*
- [ ] Enregistrer le meilleur run comme modèle versionné
- [ ] Promouvoir la version : `None` → `Staging` → `Production`
- [ ] Ajouter description, tags, signature (schéma input/output)

### 4.7 Serving MLflow (email Michaël)
Exigence : *"Tester le serving MLFlow"*
- [ ] Lancer le serving local (`mlflow models serve`)
- [ ] Tester un appel sur `/invocations`
- [ ] Valider la forme de la réponse
- [ ] Documenter l'appel

### 4.8 Vérification finale (PDF — section "Vérifiez votre travail")
- [ ] Télécharger et compléter la **fiche d'auto-évaluation** OpenClassrooms
- [ ] Mettre à jour le `README.md` (résultats + reproduction)
- [ ] Captures d'écran UI MLflow (tracking + registry)
- [ ] Point avec le mentor

## Points de vigilance (PDF)
- **Garder le seuil par défaut (0.5)** sans justification
- **Oublier de tracer le score métier** en fonction du seuil
- **Optimiser uniquement sur l'AUC ou l'accuracy**
- **Oublier d'adapter les métriques au business**
- **Choisir un modèle sans tester sa robustesse**
- **Alerte Michaël** : AUC > 0.82 = suspicion d'overfitting

## Outils (PDF)
- **Scikit-learn GridSearchCV**
- **Optuna**

Outils additionnels pour les exigences Michaël :
- **SHAP** (interprétabilité locale)
- **MLflow** (Model Registry + Serving)

## Conseils et références (hors tâches)
Les kernels Kaggle ([`analyse_kernels_kaggle.md`](analyse_kernels_kaggle.md)) proposent des hyperparamètres LightGBM issus d'une optimisation bayésienne externe — utilisables comme **point de départ** pour GridSearchCV/Optuna, mais à ré-optimiser avec **notre** fonction de coût métier (FN = 10 × FP).

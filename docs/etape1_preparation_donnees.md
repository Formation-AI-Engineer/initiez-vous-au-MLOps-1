# Étape 1 — Préparez, nettoyez et enrichissez les données

## Objectif
Découvrir et préparer les données nécessaires à la construction du modèle de scoring :
nettoyage, fusion des sources, encodage des variables, création de nouvelles features.
Constituer **un dataset propre et enrichi, prêt pour l'entraînement**. Analyser la qualité
des variables et les **déséquilibres de classes**.

## Prérequis
- Étape 0 terminée (env + données brutes dans `data/`)
- Données brutes explorées
- Formats et valeurs manquantes vérifiés
- Colonnes clés pour les jointures identifiées
- Enjeux métiers pris en compte (déséquilibre des classes notamment)

## Résultat attendu
- **Un jeu de données propre, fusionné et enrichi**, prêt à être utilisé pour l'entraînement

## Tâches

### 1.1 Inspection des fichiers — **TERMINÉ**
- [x] Charger **chaque fichier séparément** et inspecter ses colonnes
  → code : [`src/eda/inspection.py`](../src/eda/inspection.py) + notebook [`notebook/01_inspection.ipynb`](../notebook/01_inspection.ipynb)
- [x] Vérifier les dimensions (`.shape`), les types (`.dtypes`), les statistiques (`.describe()`)
- [x] Identifier les **valeurs manquantes** par colonne (top 15 par table dans le notebook)
- [x] Identifier les **doublons** (**0 doublons** de lignes identiques sur toutes les tables ; les "doublons sur ID" des tables longitudinales sont **attendus**)
- [x] Identifier les **colonnes clés** pour les jointures : `SK_ID_CURR` (client), `SK_ID_BUREAU` (crédit bureau), `SK_ID_PREV` (prêt antérieur)
- [ ] Distinguer variables numériques / catégorielles **nominales** / catégorielles **ordinales**
  → Numériques et nominales identifiées par `dtypes`. **L'ordinalité** (ex. `REGION_RATING_CLIENT`, `NAME_EDUCATION_TYPE`) demande une expertise métier → traité au moment de l'encodage en **1.4**.

### 1.2 Analyse de la variable cible et du déséquilibre — **TERMINÉ**
- [x] Visualiser la **distribution de la classe cible**
  → notebook : [`notebook/02_target_analysis.ipynb`](../notebook/02_target_analysis.ipynb)
- [x] Documenter le taux de déséquilibre (prérequis enjeux métiers)
  → **~8.1 % de défauts** (TARGET=1) sur 307 511 clients, soit un ratio ≈ **11 pour 1**. Implications (métrique métier, stratification, class weights/SMOTE, StratifiedKFold) documentées dans la synthèse du notebook.

### 1.3 Nettoyage
- [ ] Traiter les valeurs manquantes :
  - [ ] Documenter chaque stratégie (imputation, flag, conservation)
  - [ ] **Justifier** chaque choix (*"Imputer sans documenter ni justifier"*)
  - [ ] **Éviter** de supprimer trop rapidement les colonnes à forte % de NaN : explorer les possibilités d'imputation
- [ ] Traiter les doublons si présents
- [ ] Documenter toute anomalie détectée et la correction appliquée

### 1.4 Encodage des variables catégorielles
- [ ] Choisir la stratégie d'encodage **adaptée au type de modèle prévu** :
  - Modèles linéaires → one-hot
  - Modèles basés sur arbres (RF, XGBoost, LightGBM) → label/one-hot selon tolérance
  - Variables **ordinales** : préserver l'ordre (pas de one-hot)
- [ ] Documenter le choix et ses raisons (*"Encoder sans faire attention au type de modèle prévu (ordinal vs. nominal)"*)

### 1.5 Fusion des sources
- [ ] Utiliser **Pandas** pour fusionner les jeux de données
- [ ] Gérer les duplications ou pertes de lignes
- [ ] Vérifier la forme du DataFrame final (nombre de lignes attendu, pas de lignes perdues par erreur)

### 1.6 Création de nouvelles features
- [ ] **Créer de nouvelles features** à partir des variables existantes si nécessaire
- [ ] Documenter chaque feature ajoutée (formule, intuition métier)

### 1.7 Préparation finale pour la modélisation
- [ ] Séparer `X` et `y`
- [ ] Retirer les identifiants (pas de data leakage via IDs)
- [ ] Split **stratifié** (étape 3 fera la CV stratifiée ; ici on sort un split train/val final pour l'étape 4)
- [ ] Sauvegarder le dataset préparé (ex. parquet dans `data/processed/`)

## Points de vigilance
- Oublier de vérifier les **doublons**
- Supprimer des **colonnes** sans analyser leur **importance métier**
- **Imputer** sans documenter ni justifier
- **Fusionner** sans gérer les duplications ou pertes de lignes
- **Encoder** sans faire attention au type de modèle prévu (ordinal vs. nominal)

## Outils
- **Pandas**
- **Matplotlib** et **Seaborn** pour la visualisation
- **Scikit-learn** pour le preprocessing
- **Missingno** pour visualiser les valeurs manquantes

## Conseils et références (hors tâches)
Les kernels Kaggle recommandés par Michaël ont été analysés dans [`analyse_kernels_kaggle.md`](analyse_kernels_kaggle.md). On y trouve des **suggestions concrètes** (non imposées) sur :
- Les anomalies spécifiques au dataset Home Credit à traiter
- Des propositions de features domaine (ratios crédit/revenu, durée, etc.)
- Des patterns d'agrégation pour les tables secondaires (clé client)

Ces éléments sont **optionnels** et ne constituent pas des tâches obligatoires — à mobiliser selon les choix faits en cours de réalisation.

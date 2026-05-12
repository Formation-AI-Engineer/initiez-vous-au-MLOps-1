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
- [x] Distinguer variables numériques / catégorielles **nominales** / catégorielles **ordinales**
  → Numériques et nominales identifiées par `dtypes`. **L'ordinalité** (ex. `REGION_RATING_CLIENT`, `NAME_EDUCATION_TYPE`) demande une expertise métier → tranchée au moment de l'encodage en **1.4** (mapping ordinal entier 0..4 pour `NAME_EDUCATION_TYPE`, le reste traité en nominal).

### 1.2 Analyse de la variable cible et du déséquilibre — **TERMINÉ**
- [x] Visualiser la **distribution de la classe cible**
  → notebook : [`notebook/02_target_analysis.ipynb`](../notebook/02_target_analysis.ipynb)
- [x] Documenter le taux de déséquilibre (prérequis enjeux métiers)
  → **~8.1 % de défauts** (TARGET=1) sur 307 511 clients, soit un ratio ≈ **11 pour 1**. Implications (métrique métier, stratification, class weights/SMOTE, StratifiedKFold) documentées dans la synthèse du notebook.

### 1.3 Nettoyage — **TERMINÉ**
- [x] Traiter les valeurs manquantes :
  - [x] Documenter chaque stratégie (imputation, flag, conservation)
    → politique par tranches de % NaN documentée dans le notebook et `src/preprocessing/clean.py`
  - [x] **Justifier** chaque choix
  - [x] **Éviter** de supprimer trop rapidement les colonnes à forte % de NaN
    → seuil de drop fixé à **≥ 99 %** ; les 49 colonnes à 40-80 % de NaN d'`application_train` (blocs habitat) sont **conservées** (NaN structurel, géré nativement par LightGBM, imputé en pipeline pour modèles linéaires en 1.4)
- [x] Traiter les doublons si présents → 0 doublon strict (déjà constaté en 1.1, re-vérifié post-corrections)
- [x] Documenter toute anomalie détectée et la correction appliquée
  → code : [`src/preprocessing/clean.py`](../src/preprocessing/clean.py) + notebook [`notebook/03_preprocessing.ipynb`](../notebook/03_preprocessing.ipynb)

**Résultats mesurés** :

| Table | Action | Effet |
|-------|--------|-------|
| `application_train` | `DAYS_EMPLOYED == 365243` → NaN + flag `DAYS_EMPLOYED_ANOM` | **55 374 lignes** flaguées (~18 %) |
| `application_train` | Drop des lignes `CODE_GENDER == 'XNA'` | 4 lignes supprimées (0.0013 %) → 307 507 lignes |
| `application_train` | Drop colonnes ≥ 99 % NaN | **0 colonne** (max ~70 %) |
| `application_test` | Mêmes corrections (cohérence schema) | 9 274 lignes flaguées, 0 XNA |
| `previous_application` | Sentinelle `365243` → NaN sur 5 colonnes DAYS_* | jusqu'à **934 444 lignes** sur `DAYS_FIRST_DRAWING` (56 %) |
| `previous_application` | Drop colonnes ≥ 99 % NaN | 2 colonnes : `RATE_INTEREST_PRIMARY`, `RATE_INTEREST_PRIVILEGED` (99.64 % NaN) |
| Autres tables (`bureau*`, `POS_CASH`, `credit_card`, `installments`) | Aucune action | Pas d'anomalie connue, aucune colonne ≥ 99 % NaN, NaN dilués par agrégations en 1.5 |

**À noter** : aucune imputation matérialisée en 1.3. Elle est repoussée au pipeline d'encodage en 1.4 car le choix dépend du modèle cible (LightGBM gère NaN, modèles linéaires non).

### 1.4 Encodage des variables catégorielles — **TERMINÉ**
- [x] Choisir la stratégie d'encodage **adaptée au type de modèle prévu**
  → code : [`src/preprocessing/encode.py`](../src/preprocessing/encode.py) + section 1.4 du notebook [`notebook/03_preprocessing.ipynb`](../notebook/03_preprocessing.ipynb)
- [x] Documenter le choix et ses raisons

**Stratégie multi-modèle** (un seul jeu encodé compatible LogReg + RF + XGBoost + LightGBM, plus simple à versionner pour MLflow) :

| Type | Colonnes | Méthode | Justification |
|------|----------|---------|---------------|
| Ordinal | `NAME_EDUCATION_TYPE` (1 col) | Mapping entier 0..4 | Ordre métier (`Lower secondary < Secondary < Incomplete higher < Higher education < Academic degree`) porteur d'info ; le one-hot la perdrait. |
| Binaire complète | `CODE_GENDER`, `FLAG_OWN_CAR`, `FLAG_OWN_REALTY` (3 cols) | `pd.factorize` → 0/1 | Pas de NaN après cleaning, économise 1 col par variable vs one-hot. |
| Nominal | 12 colonnes object restantes | `pd.get_dummies(dummy_na=True)` | Pattern Aguiar : NaN devient une modalité explicite, signal informatif pour le modèle. |

**Résultats mesurés** :
- `application_train` : 123 → **251 colonnes** (0 object résiduel, +128 dummies dont 12 colonnes `_nan`)
- `application_test` : 250 colonnes après alignement sur les colonnes du train
- 3 modalités présentes uniquement dans le train détectées (`NAME_FAMILY_STATUS_Unknown`, `NAME_INCOME_TYPE_Maternity leave`, `TARGET`) → la fonction `align_columns` reindex le test à 0 sur ces colonnes
- Distribution `NAME_EDUCATION_TYPE` après encoding : 71 % en classe 1 (Secondary), 24 % en classe 3 (Higher), 0.05 % en classe 4 (Academic) — cohérent avec l'ordre métier

**Outputs persistés (parquet dans `data/processed/`)** :
- `application_train_clean.parquet`, `application_test_clean.parquet`, `previous_application_clean.parquet` (post-1.3)
- `application_train_encoded.parquet`, `application_test_encoded.parquet` (post-1.4)
- Le `data/processed/` est gitignoré (volume + reproductible depuis les CSV bruts).

### 1.5 Fusion des sources — **TERMINÉ**
- [x] Utiliser **Pandas** pour fusionner les jeux de données
  → code : [`src/preprocessing/fusion.py`](../src/preprocessing/fusion.py) + section 1.5 du notebook [`notebook/03_preprocessing.ipynb`](../notebook/03_preprocessing.ipynb)
- [x] Gérer les duplications ou pertes de lignes
  → `merge_all` vérifie après chaque left join que `len(merged) == n_app` (lève `ValueError` sinon) ; assertions notebook sur unicité `SK_ID_CURR`, présence de `TARGET` côté train, absence côté test
- [x] Vérifier la forme du DataFrame final (nombre de lignes attendu, pas de lignes perdues par erreur)
  → **307 507 lignes train conservées** (= input post-1.3), **48 744 lignes test conservées** (= input)

**Stratégie d'agrégation** (pattern Aguiar, granularité finale : 1 ligne = 1 client) :

| Source | Lignes brutes | Méthode | Sortie agrégée (clients × cols) |
|--------|--------------:|---------|--------------------------------:|
| `bureau` + `bureau_balance` | 1 716 428 + 27 299 925 | Double agrégation (`SK_ID_BUREAU` → `SK_ID_CURR`), agg explicite + segmentations `ACTIVE_` / `CLOSED_` | 305 811 × 116 |
| `previous_application` | 1 670 214 | Agg explicite + feature dérivée `APP_CREDIT_PERC` + segmentations `APPROVED_` / `REFUSED_` | 338 857 × 249 |
| `POS_CASH_balance` | 10 001 358 | Agg ciblée (`SK_DPD`, `SK_DPD_DEF`, `MONTHS_BALANCE`) + one-hot `mean` | 337 252 × 18 |
| `installments_payments` | 13 605 401 | 4 features dérivées ligne-à-ligne (`PAYMENT_PERC`, `PAYMENT_DIFF`, `DPD`, `DBD`) puis agg | 339 587 × 26 |
| `credit_card_balance` | 3 840 312 | Agrégation générique `[min, max, mean, sum, var]` sur toutes les colonnes | 103 558 × 141 |

**Résultats du merge final** (left join sur `SK_ID_CURR`) :

| Dataset | Shape avant | Shape après | Δ colonnes |
|---------|------------:|------------:|-----------:|
| `application_train_encoded` | 307 507 × 251 | **307 507 × 801** | +550 |
| `application_test_encoded` | 48 744 × 250 | **48 744 × 800** | +550 |

**Couverture par source** (% de clients avec ≥ 1 valeur non-NaN sur l'agrégat) :

| Source | Train | Test |
|--------|------:|-----:|
| `bureau` | 85.68 % | 86.82 % |
| `prev` | 94.51 % | 97.93 % |
| `pos` | 94.12 % | 98.08 % |
| `inst` | 94.84 % | 98.36 % |
| `cc` | 28.26 % | 34.16 % |

La couverture faible de `credit_card_balance` (~30 %) est attendue (seuls les clients ayant une carte crédit chez Home Credit y figurent) ; les NaN du merge restent gérables par LightGBM (nativement) ou par imputation amont pour les modèles linéaires.

**Outputs persistés** : `application_train_merged.parquet`, `application_test_merged.parquet` dans `data/processed/` (gitignoré).

### 1.6 Création de nouvelles features — **TERMINÉ**
- [x] **Créer de nouvelles features** à partir des variables existantes si nécessaire
  → code : [`src/features/domain.py`](../src/features/domain.py) + section 1.6 du notebook [`notebook/03_preprocessing.ipynb`](../notebook/03_preprocessing.ipynb)
- [x] Documenter chaque feature ajoutée (formule, intuition métier)

**Deux niveaux de feature engineering** dans le projet :

1. **Features ligne-à-ligne sur tables longitudinales** (déjà créées dans `fusion.py` car nécessaires **avant agrégation**) :

| Source | Feature | Formule |
|--------|---------|---------|
| `previous_application` | `APP_CREDIT_PERC` | `AMT_APPLICATION / AMT_CREDIT` |
| `installments_payments` | `PAYMENT_PERC` | `AMT_PAYMENT / AMT_INSTALMENT` |
| `installments_payments` | `PAYMENT_DIFF` | `AMT_INSTALMENT − AMT_PAYMENT` |
| `installments_payments` | `DPD` | `max(0, DAYS_ENTRY_PAYMENT − DAYS_INSTALMENT)` |
| `installments_payments` | `DBD` | `max(0, DAYS_INSTALMENT − DAYS_ENTRY_PAYMENT)` |

2. **Features domaine sur `application`** (créées en 1.6, granularité déjà 1 ligne / client, union dédupliquée Aguiar + Koehrsen) :

| Feature | Formule | Intuition |
|---------|---------|-----------|
| `CREDIT_INCOME_PERCENT` | `AMT_CREDIT / AMT_INCOME_TOTAL` | Endettement global |
| `ANNUITY_INCOME_PERCENT` | `AMT_ANNUITY / AMT_INCOME_TOTAL` | Taux d'effort mensuel |
| `CREDIT_TERM` | `AMT_ANNUITY / AMT_CREDIT` | Inverse de la durée du prêt |
| `DAYS_EMPLOYED_PERCENT` | `DAYS_EMPLOYED / DAYS_BIRTH` | Stabilité professionnelle |
| `INCOME_PER_PERSON` | `AMT_INCOME_TOTAL / CNT_FAM_MEMBERS` | Revenu disponible par foyer |

**Résultats mesurés** :
- `application_train` : 801 → **806 colonnes** (+5)
- `application_test` : 800 → **805 colonnes** (+5)
- Aucun ±inf résiduel (remplacés par NaN par sécurité dans la fonction)
- `DAYS_EMPLOYED_PERCENT` : 18.0 % de NaN (cohérent avec les ~55 k lignes flaguées par `DAYS_EMPLOYED_ANOM` en 1.3 — l'info est portée par le flag, pas par un faux ratio)
- Distribution `CREDIT_INCOME_PERCENT` : médiane 3.27, max 84.7 (queue lourde — quelques clients empruntent jusqu'à 84× leur revenu annuel, signal fort)
- Distribution `ANNUITY_INCOME_PERCENT` : médiane 16.3 % (taux d'effort médian raisonnable)

**Outputs persistés** : `application_train_features.parquet`, `application_test_features.parquet` dans `data/processed/`.

### 1.7 Préparation finale pour la modélisation — **TERMINÉ**
- [x] Séparer `X` et `y`
  → code : [`src/preprocessing/split.py`](../src/preprocessing/split.py) + section 1.7 du notebook [`notebook/03_preprocessing.ipynb`](../notebook/03_preprocessing.ipynb)
- [x] Retirer les identifiants (pas de data leakage via IDs)
  → `SK_ID_CURR` retiré côté `X` train/val/test ; conservé séparément côté test pour la réattache des prédictions en étape 4
- [x] Split **stratifié** (étape 3 fera la CV stratifiée ; ici on sort un split train/val final pour l'étape 4)
  → `train_test_split(stratify=y, test_size=0.2, random_state=42)` — taux de défaut quasi-identique entre splits (écart < 0.0001 pp)
- [x] Sauvegarder le dataset préparé (ex. parquet dans `data/processed/`)

**Résultats mesurés** :

| Output | Shape | Taux défaut |
|--------|------:|------------:|
| `X_train.parquet` / `y_train.parquet` | 246 005 × 804 | 8.0730 % |
| `X_val.parquet` / `y_val.parquet` | 61 502 × 804 | 8.0729 % |
| `X_test.parquet` (inférence) | 48 744 × 804 | n/a (pas de `TARGET`) |
| `test_ids.parquet` (SK_ID_CURR séparés) | 48 744 × 1 | — |

**Stratification vérifiée** : 8.0730 % train ≈ 8.0729 % val ≈ 8.0730 % total (écart < 0.001 pp, condition nécessaire pour que la métrique métier de l'étape 4 soit stable).

---

## Étape 1 terminée

Le pipeline 1.3 → 1.7 est **rejouable de bout en bout** depuis les CSV bruts ; chaque section dispose d'un checkpoint parquet pour rejouer indépendamment. Prochaines étapes : [Étape 2 — Tracking MLflow](etape2_tracking_mlflow.md) puis modélisation (étape 3) à partir des `X_train` / `y_train` produits ici.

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

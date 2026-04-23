# Analyse des kernels Kaggle de référence

Michaël recommande de s'inspirer de deux kernels. La consigne est explicite : *"vous devez analyser ce ou ces kernels et les adapter pour vous assurer qu'ils répondent aux besoins de votre mission"*. Ce document en fait la synthèse **à partir du code source** (les deux kernels ont été copiés à la racine du projet : `start-here-a-gentle-introduction.ipynb` et `lightgbm_with_simple_features.py`), identifie ce qui est **réutilisable tel quel**, ce qui doit être **adapté**, et ce qui **ne répond pas** à nos enjeux (score métier, MLflow).

---

## 1. Kernel EDA — *Start Here: A Gentle Introduction* (Will Koehrsen)

Fichier local : `start-here-a-gentle-introduction.ipynb` (124 cellules, ~62 code / 62 markdown).

### Structure du notebook

1. **Imports** (numpy, pandas, sklearn.preprocessing.LabelEncoder, matplotlib, seaborn)
2. **Read in Data** — `application_train.csv` (307 511 × 122) et `application_test.csv`
3. **EDA** — distribution cible, missing values, column types
4. **Encoding Categorical Variables** — Label puis One-Hot
5. **Aligning Training and Testing** — `align(join='inner')`
6. **Anomalies** — `DAYS_BIRTH`, `DAYS_EMPLOYED == 365243`
7. **Correlations** — top ± 15 avec `TARGET`, focus `EXT_SOURCE_*` et `DAYS_BIRTH`
8. **KDE plots** + **age binning** (10 bins de 20 à 70 ans)
9. **Pairs Plot** (`sns.PairGrid`) sur `EXT_SOURCE_1/2/3` + `YEARS_BIRTH`
10. **Feature Engineering** : Polynomial features + Domain features
11. **Baseline** : Logistic Regression + Random Forest
12. **Light GBM** (en annexe) pour boost du score

### Méthodes concrètes (code vérifié)

**Cadrage**
- Cible binaire `TARGET` (0 = remboursé, 1 = défaut) → ROC-AUC comme métrique compétition.

**Missing values** — fonction `missing_values_table(df)` qui :
- calcule `df.isnull().sum()` + % total,
- renvoie un tableau trié décroissant par % de NaN, filtré sur colonnes non-complètes.

**Inspection colonnes**
- `app_train.dtypes.value_counts()` → décompte numérique / object / bool.
- `app_train.select_dtypes('object').apply(pd.Series.nunique, axis=0)` → nombre de modalités par colonne catégorielle.

**Encodage** (règle **vérifiée dans le code**)
```python
for col in app_train:
    if app_train[col].dtype == 'object':
        if len(list(app_train[col].unique())) <= 2:
            le.fit(app_train[col])
            app_train[col] = le.transform(app_train[col])
            app_test[col]  = le.transform(app_test[col])
# Puis :
app_train = pd.get_dummies(app_train)
app_test  = pd.get_dummies(app_test)
# Alignement obligatoire après get_dummies :
app_train, app_test = app_train.align(app_test, join='inner', axis=1)
```
→ **≤ 2 modalités → LabelEncoder**, **> 2 → one-hot**.

**Anomalies**
| Anomalie | Action |
|----------|--------|
| `DAYS_BIRTH` négatif (convention du dataset) | `abs()` + conversion en années (`/365`) pour la viz |
| `DAYS_EMPLOYED == 365243` (≈ 1000 ans) | `DAYS_EMPLOYED_ANOM = (col == 365243)` (flag), puis `replace({365243: np.nan})`. **Observation** : les lignes anormales ont un **taux de défaut plus bas** que les autres → l'info est informative, d'où le flag. |
| `CODE_GENDER == 'XNA'` | Non traité ici (c'est le kernel Aguiar qui le supprime) |

**Corrélations** (top trouvés dans le code)
- `app_train.corr()['TARGET'].sort_values()` → les 15 plus positives / négatives.
- Corrélations négatives fortes (bonnes features prédictives) : **`EXT_SOURCE_1/2/3`**, **`DAYS_BIRTH`** (après abs).
- Corrélations positives : `DAYS_EMPLOYED` (avant correction), `REGION_RATING_CLIENT_W_CITY`.

**Visualisations**
- `sns.kdeplot` par valeur de `TARGET` (séparation des distributions).
- `pd.cut(YEARS_BIRTH, bins=np.linspace(20, 70, num=11))` → bins d'âge → barplot du taux de défaut par tranche : **> 10 %** pour les 3 plus jeunes, **< 5 %** pour la plus âgée.
- `sns.heatmap` sur la corrélation des `EXT_SOURCE_*`.
- `sns.PairGrid` (scatter upper / KDE diag / KDE lower) sur les 3 EXT_SOURCE + YEARS_BIRTH.

**Feature engineering**
- **Polynomial features** via `PolynomialFeatures(degree=3)` appliqué à `EXT_SOURCE_1/2/3 + DAYS_BIRTH` → 35 nouvelles features (pré-imputées à la médiane).
- **Domain features** (cités dans le markdown comme inspirés d'Aguiar) :
  - `CREDIT_INCOME_PERCENT = AMT_CREDIT / AMT_INCOME_TOTAL`
  - `ANNUITY_INCOME_PERCENT = AMT_ANNUITY / AMT_INCOME_TOTAL`
  - `CREDIT_TERM = AMT_ANNUITY / AMT_CREDIT`
  - `DAYS_EMPLOYED_PERCENT = DAYS_EMPLOYED / DAYS_BIRTH`

**Baselines** (scores leaderboard publics cités dans le notebook)
- `LogisticRegression(C=0.0001)` + `MinMaxScaler` + `Imputer(strategy='median')` → **AUC ≈ 0.671**
- `RandomForestClassifier(n_estimators=100, random_state=50)` → **AUC ≈ 0.678**
- Random Forest + polynomial features → pas de gain significatif
- Random Forest + domain features → pas de gain significatif non plus
- LightGBM (en dernière partie) → gain substantiel (> 0.75)

### Ce qu'on garde, adapte, ignore

| Élément | Décision | Raison |
|---------|----------|--------|
| Fonction `missing_values_table` | **Garder** (réécrire) | Utile en EDA |
| `dtypes.value_counts()` + `nunique` par col object | **Garder** | Inspection standard |
| Règle d'encodage (≤ 2 → Label, > 2 → get_dummies) | **Garder** | Simple et efficace |
| `align(join='inner')` train/test | **Ignorer** | Pas de `test.csv` Kaggle à aligner — on fait un split interne stratifié |
| Flag + NaN pour `DAYS_EMPLOYED == 365243` | **Garder** | Bonne pratique : flag préserve l'info |
| `abs(DAYS_BIRTH)` + conversion années | **Garder** | Lisibilité uniquement (ne change pas la modélisation) |
| Corrélation `TARGET` + KDE par classe | **Garder** | Sert à identifier les features discriminantes |
| Age binning + taux de défaut par tranche | **Garder** | Bel élément de restitution |
| 4 features domaine | **Garder** | Recoupe le kernel Aguiar |
| Polynomial features (degree=3) | **À tester, pas prioritaire** | Gain marginal côté Kernel, LightGBM capte les interactions nativement |
| `Imputer` (deprecated) | **Remplacer** | `SimpleImputer` de `sklearn.impute` |
| Baseline LogReg + RF | **Garder** | Mais **logger chaque run dans MLflow** (non fait par le kernel) |
| Optimisation sur AUC seule | **Adapter** | Ajouter **score métier** (FN = 10 × FP) + seuil optimisé |
| Soumission Kaggle | **Ignorer** | Pas notre objectif |

---

## 2. Kernel Feature Engineering + Modèle — *LightGBM with Simple Features* (Aguiar)

Fichier local : `lightgbm_with_simple_features.py` (358 lignes, 10 fonctions).

### Architecture du script

```
one_hot_encoder(df, nan_as_category=True)           # helper: pd.get_dummies avec dummy_na
application_train_test(num_rows, nan_as_category)   # table principale + 5 features domaine
bureau_and_balance(num_rows, nan_as_category)       # bureau.csv + bureau_balance.csv
previous_applications(num_rows, nan_as_category)    # previous_application.csv
pos_cash(num_rows, nan_as_category)                 # POS_CASH_balance.csv
installments_payments(num_rows, nan_as_category)    # installments_payments.csv
credit_card_balance(num_rows, nan_as_category)      # credit_card_balance.csv
kfold_lightgbm(df, num_folds, stratified, debug)    # CV + LightGBM + sub
display_importances(feature_importance_df)          # barplot top-40
main(debug)                                         # orchestre
```

Toutes les tables secondaires sont **agrégées par `SK_ID_CURR`** et jointes à la table principale par **left join**.

### Décisions vérifiées dans le code

**One-hot helper**
```python
def one_hot_encoder(df, nan_as_category=True):
    categorical_columns = [c for c in df.columns if df[c].dtype == 'object']
    df = pd.get_dummies(df, columns=categorical_columns, dummy_na=nan_as_category)
    return df, new_columns
```
→ `dummy_na=True` crée une colonne dédiée aux NaN (LightGBM aime ce signal explicite).

**Application table**
- Charge `application_train.csv` + `application_test.csv`, les concatène (`df.append(test_df)`) pour feature engineering conjoint (la cible est `NaN` sur le test).
- **Filtre `CODE_GENDER != 'XNA'`** (4 lignes).
- **`pd.factorize`** (pas LabelEncoder) sur les 3 binaires : `CODE_GENDER`, `FLAG_OWN_CAR`, `FLAG_OWN_REALTY`.
- Puis **one-hot** sur tout le reste.
- **`DAYS_EMPLOYED.replace(365243, np.nan)`** (sans flag ici, contrairement à Koehrsen).
- **5 features domaine créées** :
  - `DAYS_EMPLOYED_PERC = DAYS_EMPLOYED / DAYS_BIRTH`
  - `INCOME_CREDIT_PERC = AMT_INCOME_TOTAL / AMT_CREDIT` (**inverse** de Koehrsen)
  - `INCOME_PER_PERSON = AMT_INCOME_TOTAL / CNT_FAM_MEMBERS`
  - `ANNUITY_INCOME_PERC = AMT_ANNUITY / AMT_INCOME_TOTAL`
  - `PAYMENT_RATE = AMT_ANNUITY / AMT_CREDIT`

**Bureau + Bureau_balance**
- `bureau_balance` : agg `{'MONTHS_BALANCE': ['min','max','size']}` + mean sur one-hot, groupé par `SK_ID_BUREAU`, puis joint à `bureau`.
- `bureau` : dict d'agrégations **explicite et spécifique par colonne** (ex. `'AMT_CREDIT_SUM': ['max','mean','sum']`, `'DAYS_CREDIT': ['min','max','mean','var']`).
- **Segmentation Active vs Closed** : `bureau[bureau['CREDIT_ACTIVE_Active'] == 1]` et `CREDIT_ACTIVE_Closed == 1`, agrégations numériques séparées → colonnes préfixées `ACTIVE_*` et `CLOSED_*`.
- Résultat final préfixé `BURO_*`.

**Previous applications**
- Remplace `365243` par NaN sur 5 colonnes DAYS (`DAYS_FIRST_DRAWING`, `DAYS_FIRST_DUE`, `DAYS_LAST_DUE_1ST_VERSION`, `DAYS_LAST_DUE`, `DAYS_TERMINATION`).
- Nouvelle feature : `APP_CREDIT_PERC = AMT_APPLICATION / AMT_CREDIT`.
- Agrégations numériques + catégorielles (mean).
- **Segmentation Approved vs Refused** : colonnes préfixées `APPROVED_*` et `REFUSED_*`.
- Résultat final préfixé `PREV_*`.

**POS_CASH balance**
- Agg sur `MONTHS_BALANCE`, `SK_DPD`, `SK_DPD_DEF` + mean sur one-hot.
- Ajoute `POS_COUNT` (nombre de lignes POS par client).
- Préfixe `POS_*`.

**Installments payments**
- **4 features créées** : `PAYMENT_PERC = AMT_PAYMENT / AMT_INSTALMENT`, `PAYMENT_DIFF = AMT_INSTALMENT − AMT_PAYMENT`, `DPD = max(0, DAYS_ENTRY_PAYMENT − DAYS_INSTALMENT)`, `DBD = max(0, DAYS_INSTALMENT − DAYS_ENTRY_PAYMENT)`.
- Agg riches sur ces dérivées + `AMT_INSTALMENT`, `AMT_PAYMENT`.
- Ajoute `INSTAL_COUNT`.
- Préfixe `INSTAL_*`.

**Credit card balance**
- Supprime `SK_ID_PREV` puis **agg générique** `['min','max','mean','sum','var']` sur **toutes les colonnes** restantes.
- Ajoute `CC_COUNT`.
- Préfixe `CC_*`.

**Entraînement LightGBM**
- `df[df['TARGET'].notnull()]` → train, `df[df['TARGET'].isnull()]` → test.
- **Important** : la version actuelle utilise **`KFold(n_splits=10, shuffle=True, random_state=1001)`** — **non stratifié** (commentaire en tête : *"Use standard KFold CV (not stratified)"*). Un flag `stratified` permet de basculer.
- Features exclues : `['TARGET','SK_ID_CURR','SK_ID_BUREAU','SK_ID_PREV','index']`.
- **Hyperparamètres LightGBM issus d'une optimisation bayésienne (kernel Tilii)** :
  ```python
  LGBMClassifier(
      nthread=4, n_estimators=10000, learning_rate=0.02,
      num_leaves=34, colsample_bytree=0.9497036, subsample=0.8715623,
      max_depth=8, reg_alpha=0.041545473, reg_lambda=0.0735294,
      min_split_gain=0.0222415, min_child_weight=39.3259775)
  ```
- `fit` avec `eval_set=[(train_x, train_y), (valid_x, valid_y)]`, `eval_metric='auc'`, `early_stopping_rounds=200`.
- Predictions OOF + moyennées sur le test.
- Sauvegarde feature importances (top 40) + CSV soumission.

**Score leaderboard** : annoncé **AUC ≈ 0.79** par la communauté sur ce kernel (le titre d'un kernel dérivé est explicitement *"Updated 0.792 LB — LightGBM with Simple Features"*).

### Ce qu'on garde, adapte, ignore

| Élément | Décision | Raison |
|---------|----------|--------|
| Helper `one_hot_encoder` avec `dummy_na=True` | **Garder** | Pattern propre et utile |
| Découpage 6 fonctions (une par table secondaire) | **Garder** (adapter noms pour `src/features/`) | Architecture modulaire et lisible |
| Concat train+test pour FE conjoint | **Adapter** | Pas de besoin du test Kaggle → faire le FE sur `train` seul, puis split interne stratifié |
| `pd.factorize` sur les 3 binaires | **Garder** | Équivalent LabelEncoder, plus simple |
| Agrégations **explicites par colonne** (Bureau, Previous) | **Garder** | Choix judicieux basé sur l'interprétabilité |
| Agrégation **générique** sur Credit Card | **Garder** | Acceptable car on ne connaît pas l'importance a priori |
| Segmentation Active/Closed (Bureau) et Approved/Refused (Previous) | **Garder** | Apporte du signal métier clair |
| Features dérivées dans Installments (`DPD`, `DBD`, `PAYMENT_DIFF`, `PAYMENT_PERC`) | **Garder** | Directement liées au défaut → fort pouvoir prédictif |
| 5 features domaine dans Application | **Garder** + enrichir avec les 4 de Koehrsen | Synergies |
| `KFold` non stratifié | **Remplacer par `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`** | Consigne Michaël + classes déséquilibrées |
| `n_splits=10` | **Réduire à 5** | Gain temps / reproductibilité |
| Hyperparamètres LightGBM optimisés ailleurs | **Point de départ, mais ré-optimiser** | Consigne : **GridSearchCV ou Optuna** (on refait via Optuna avec notre **score métier**) |
| `early_stopping_rounds=200` | **Garder** | Bonne pratique boosting |
| Pas de gestion explicite du déséquilibre | **Adapter** | Ajouter `scale_pos_weight` (LightGBM) ou `class_weight='balanced'` (LogReg/RF), **documenter le choix** |
| Optimisation sur AUC | **Remplacer** | Score métier custom (FN=10×FP) + AUC en contrôle |
| Seuil 0.5 implicite | **Remplacer** | Balayage seuils + courbe coût/seuil → seuil optimal métier |
| Pas de tracking | **Ajouter** | Tout logger **MLflow** : params, metrics (AUC, score métier, recall1, F1), artefacts (courbes, feature importances), modèle (`mlflow.lightgbm.log_model`), signature, tags |
| Soumission Kaggle | **Ignorer** | Pas notre livrable |

---

## 3. Plan d'adaptation pour notre mission

### Architecture `src/` inspirée du kernel Aguiar
```
src/
├── data/
│   └── load.py              # read_csv par fichier, typage compact (float32, int32)
├── features/
│   ├── application.py       # application_train_test() adapté (sans test.csv)
│   ├── bureau.py            # bureau_and_balance()
│   ├── previous.py          # previous_applications()
│   ├── pos_cash.py          # pos_cash()
│   ├── installments.py      # installments_payments()
│   ├── credit_card.py       # credit_card_balance()
│   ├── domain.py            # 5-10 features ratio métier
│   └── build_dataset.py     # orchestre merge + split stratifié + save parquet
├── modeling/
│   ├── metrics.py           # business_cost(y_true, y_pred, c_fn=10, c_fp=1), AUC, F1
│   ├── threshold.py         # balayage seuil + courbe coût/seuil
│   ├── train.py             # boucle CV + MLflow logging
│   └── optimize.py          # GridSearchCV + Optuna
└── mlops/
    ├── registry.py          # promotion Staging → Production dans MLflow
    └── serve.py             # script de test du serving
```

### Ce que les kernels ne couvrent PAS (à construire)

1. **Score métier custom** — aucun des deux ne pondère FN vs FP.
2. **Optimisation du seuil** — les kernels restent sur le seuil 0.5 implicite (ils produisent des probas pour la leaderboard AUC).
3. **Gestion explicite du déséquilibre** via `class_weight='balanced'` ou SMOTE (le kernel Aguiar compte uniquement sur LightGBM).
4. **SHAP / interprétabilité locale** — seul `feature_importances_` natif est utilisé.
5. **MLflow tracking + registry + serving** — aucune trace.
6. **Reproductibilité** (seed global, pipeline sklearn, versioning des features via tags MLflow).

Ces 6 points constituent la **vraie valeur ajoutée** de notre livrable par rapport aux kernels.

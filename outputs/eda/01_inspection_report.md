# Inspection des fichiers — Tâche 1.1

Source : 8 fichiers du dataset *Home Credit Default Risk*.

## Observations clés

- **0 doublons** (lignes identiques) sur les 8 fichiers.
- Les tables `bureau_balance`, `POS_CASH_balance`, `credit_card_balance` et `installments_payments` présentent des *doublons sur les colonnes ID* : c'est **attendu** car ce sont des tables **longitudinales** (un ID loan/client → plusieurs lignes mensuelles ou individuelles). Ces tables devront être **agrégées** avant jointure avec `application_train`.
- Les colonnes clés pour les jointures sont uniformes : `SK_ID_CURR` (client), `SK_ID_BUREAU` (crédit bureau), `SK_ID_PREV` (prêt antérieur Home Credit).
- `application_train/test` présentent ~68 % de NaN sur les features habitat (`COMMONAREA_*`, `NONLIVINGAPARTMENTS_*`, `LIVINGAPARTMENTS_*`).
- Dans `previous_application`, `RATE_INTEREST_PRIMARY` et `RATE_INTEREST_PRIVILEGED` sont à 99.6 % de NaN (quasi-inutilisables).
- Les tables `POS_CASH_balance` et `installments_payments` sont quasi-complètes (< 0.3 % de NaN).
- `ORGANIZATION_TYPE` a **58 valeurs uniques** — risque d'explosion du one-hot, à gérer en étape 1.4.

## Vue d'ensemble

| Fichier | Taille (Mo) | Lignes | Colonnes | Mémoire (Mo) | IDs | Doublons | Cols num | Cols object |
|---------|-------------|--------|----------|--------------|-----|----------|----------|-------------|
| `application_train.csv` | 166.1 | 307,511 | 122 | 562.8 | SK_ID_CURR | 0 | 106 | 16 |
| `application_test.csv` | 26.6 | 48,744 | 121 | 88.9 | SK_ID_CURR | 0 | 105 | 16 |
| `bureau.csv` | 170.0 | 1,716,428 | 17 | 537.0 | SK_ID_CURR, SK_ID_BUREAU | 0 | 14 | 3 |
| `bureau_balance.csv` | 375.6 | 27,299,925 | 3 | 2020.2 | SK_ID_BUREAU | 0 | 2 | 1 |
| `previous_application.csv` | 405.0 | 1,670,214 | 37 | 1993.0 | SK_ID_PREV, SK_ID_CURR | 0 | 21 | 16 |
| `POS_CASH_balance.csv` | 392.7 | 10,001,358 | 8 | 1192.5 | SK_ID_PREV, SK_ID_CURR | 0 | 7 | 1 |
| `credit_card_balance.csv` | 424.6 | 3,840,312 | 23 | 918.2 | SK_ID_PREV, SK_ID_CURR | 0 | 22 | 1 |
| `installments_payments.csv` | 723.1 | 13,605,401 | 8 | 870.7 | SK_ID_PREV, SK_ID_CURR | 0 | 8 | 0 |

## `application_train.csv`

- **Dimensions** : 307,511 lignes × 122 colonnes
- **Mémoire chargée** : 562.8 Mo
- **Types** : {'float64': 65, 'int64': 41, 'object': 16}
- **Colonnes ID** : SK_ID_CURR
- **Doublons (toutes colonnes)** : 0
- **Doublons sur colonnes ID** : 0
- **Colonnes avec NaN** : 67 / 122

### Top 15 colonnes avec NaN

| Colonne | n_missing | % missing |
|---------|-----------|-----------|
| `COMMONAREA_MEDI` | 214,865 | 69.87 % |
| `COMMONAREA_MODE` | 214,865 | 69.87 % |
| `COMMONAREA_AVG` | 214,865 | 69.87 % |
| `NONLIVINGAPARTMENTS_MODE` | 213,514 | 69.43 % |
| `NONLIVINGAPARTMENTS_MEDI` | 213,514 | 69.43 % |
| `NONLIVINGAPARTMENTS_AVG` | 213,514 | 69.43 % |
| `FONDKAPREMONT_MODE` | 210,295 | 68.39 % |
| `LIVINGAPARTMENTS_AVG` | 210,199 | 68.35 % |
| `LIVINGAPARTMENTS_MEDI` | 210,199 | 68.35 % |
| `LIVINGAPARTMENTS_MODE` | 210,199 | 68.35 % |
| `FLOORSMIN_MEDI` | 208,642 | 67.85 % |
| `FLOORSMIN_MODE` | 208,642 | 67.85 % |
| `FLOORSMIN_AVG` | 208,642 | 67.85 % |
| `YEARS_BUILD_MODE` | 204,488 | 66.5 % |
| `YEARS_BUILD_MEDI` | 204,488 | 66.5 % |

### Nombre de valeurs uniques par colonne catégorielle (object)

| Colonne | n_unique |
|---------|----------|
| `ORGANIZATION_TYPE` | 58 |
| `OCCUPATION_TYPE` | 18 |
| `NAME_INCOME_TYPE` | 8 |
| `NAME_TYPE_SUITE` | 7 |
| `WALLSMATERIAL_MODE` | 7 |
| `WEEKDAY_APPR_PROCESS_START` | 7 |
| `NAME_FAMILY_STATUS` | 6 |
| `NAME_HOUSING_TYPE` | 6 |
| `NAME_EDUCATION_TYPE` | 5 |
| `FONDKAPREMONT_MODE` | 4 |
| `HOUSETYPE_MODE` | 3 |
| `CODE_GENDER` | 3 |
| `FLAG_OWN_CAR` | 2 |
| `NAME_CONTRACT_TYPE` | 2 |
| `FLAG_OWN_REALTY` | 2 |
| `EMERGENCYSTATE_MODE` | 2 |

## `application_test.csv`

- **Dimensions** : 48,744 lignes × 121 colonnes
- **Mémoire chargée** : 88.9 Mo
- **Types** : {'float64': 65, 'int64': 40, 'object': 16}
- **Colonnes ID** : SK_ID_CURR
- **Doublons (toutes colonnes)** : 0
- **Doublons sur colonnes ID** : 0
- **Colonnes avec NaN** : 64 / 121

### Top 15 colonnes avec NaN

| Colonne | n_missing | % missing |
|---------|-----------|-----------|
| `COMMONAREA_AVG` | 33,495 | 68.72 % |
| `COMMONAREA_MODE` | 33,495 | 68.72 % |
| `COMMONAREA_MEDI` | 33,495 | 68.72 % |
| `NONLIVINGAPARTMENTS_AVG` | 33,347 | 68.41 % |
| `NONLIVINGAPARTMENTS_MODE` | 33,347 | 68.41 % |
| `NONLIVINGAPARTMENTS_MEDI` | 33,347 | 68.41 % |
| `FONDKAPREMONT_MODE` | 32,797 | 67.28 % |
| `LIVINGAPARTMENTS_MODE` | 32,780 | 67.25 % |
| `LIVINGAPARTMENTS_AVG` | 32,780 | 67.25 % |
| `LIVINGAPARTMENTS_MEDI` | 32,780 | 67.25 % |
| `FLOORSMIN_MEDI` | 32,466 | 66.61 % |
| `FLOORSMIN_AVG` | 32,466 | 66.61 % |
| `FLOORSMIN_MODE` | 32,466 | 66.61 % |
| `OWN_CAR_AGE` | 32,312 | 66.29 % |
| `YEARS_BUILD_MODE` | 31,818 | 65.28 % |

### Nombre de valeurs uniques par colonne catégorielle (object)

| Colonne | n_unique |
|---------|----------|
| `ORGANIZATION_TYPE` | 58 |
| `OCCUPATION_TYPE` | 18 |
| `NAME_INCOME_TYPE` | 7 |
| `NAME_TYPE_SUITE` | 7 |
| `WALLSMATERIAL_MODE` | 7 |
| `WEEKDAY_APPR_PROCESS_START` | 7 |
| `NAME_HOUSING_TYPE` | 6 |
| `NAME_FAMILY_STATUS` | 5 |
| `NAME_EDUCATION_TYPE` | 5 |
| `FONDKAPREMONT_MODE` | 4 |
| `HOUSETYPE_MODE` | 3 |
| `FLAG_OWN_REALTY` | 2 |
| `NAME_CONTRACT_TYPE` | 2 |
| `CODE_GENDER` | 2 |
| `FLAG_OWN_CAR` | 2 |
| `EMERGENCYSTATE_MODE` | 2 |

## `bureau.csv`

- **Dimensions** : 1,716,428 lignes × 17 colonnes
- **Mémoire chargée** : 537.0 Mo
- **Types** : {'float64': 8, 'int64': 6, 'object': 3}
- **Colonnes ID** : SK_ID_CURR, SK_ID_BUREAU
- **Doublons (toutes colonnes)** : 0
- **Doublons sur colonnes ID** : 0
- **Colonnes avec NaN** : 7 / 17

### Top 15 colonnes avec NaN

| Colonne | n_missing | % missing |
|---------|-----------|-----------|
| `AMT_ANNUITY` | 1,226,791 | 71.47 % |
| `AMT_CREDIT_MAX_OVERDUE` | 1,124,488 | 65.51 % |
| `DAYS_ENDDATE_FACT` | 633,653 | 36.92 % |
| `AMT_CREDIT_SUM_LIMIT` | 591,780 | 34.48 % |
| `AMT_CREDIT_SUM_DEBT` | 257,669 | 15.01 % |
| `DAYS_CREDIT_ENDDATE` | 105,553 | 6.15 % |
| `AMT_CREDIT_SUM` | 13 | 0.0 % |

### Nombre de valeurs uniques par colonne catégorielle (object)

| Colonne | n_unique |
|---------|----------|
| `CREDIT_TYPE` | 15 |
| `CREDIT_ACTIVE` | 4 |
| `CREDIT_CURRENCY` | 4 |

## `bureau_balance.csv`

- **Dimensions** : 27,299,925 lignes × 3 colonnes
- **Mémoire chargée** : 2020.2 Mo
- **Types** : {'int64': 2, 'object': 1}
- **Colonnes ID** : SK_ID_BUREAU
- **Doublons (toutes colonnes)** : 0
- **Doublons sur colonnes ID** : 26482530
- **Colonnes avec NaN** : 0 / 3

### Nombre de valeurs uniques par colonne catégorielle (object)

| Colonne | n_unique |
|---------|----------|
| `STATUS` | 8 |

## `previous_application.csv`

- **Dimensions** : 1,670,214 lignes × 37 colonnes
- **Mémoire chargée** : 1993.0 Mo
- **Types** : {'object': 16, 'float64': 15, 'int64': 6}
- **Colonnes ID** : SK_ID_PREV, SK_ID_CURR
- **Doublons (toutes colonnes)** : 0
- **Doublons sur colonnes ID** : 0
- **Colonnes avec NaN** : 16 / 37

### Top 15 colonnes avec NaN

| Colonne | n_missing | % missing |
|---------|-----------|-----------|
| `RATE_INTEREST_PRIVILEGED` | 1,664,263 | 99.64 % |
| `RATE_INTEREST_PRIMARY` | 1,664,263 | 99.64 % |
| `AMT_DOWN_PAYMENT` | 895,844 | 53.64 % |
| `RATE_DOWN_PAYMENT` | 895,844 | 53.64 % |
| `NAME_TYPE_SUITE` | 820,405 | 49.12 % |
| `DAYS_LAST_DUE` | 673,065 | 40.3 % |
| `DAYS_FIRST_DRAWING` | 673,065 | 40.3 % |
| `DAYS_FIRST_DUE` | 673,065 | 40.3 % |
| `DAYS_TERMINATION` | 673,065 | 40.3 % |
| `NFLAG_INSURED_ON_APPROVAL` | 673,065 | 40.3 % |
| `DAYS_LAST_DUE_1ST_VERSION` | 673,065 | 40.3 % |
| `AMT_GOODS_PRICE` | 385,515 | 23.08 % |
| `AMT_ANNUITY` | 372,235 | 22.29 % |
| `CNT_PAYMENT` | 372,230 | 22.29 % |
| `PRODUCT_COMBINATION` | 346 | 0.02 % |

### Nombre de valeurs uniques par colonne catégorielle (object)

| Colonne | n_unique |
|---------|----------|
| `NAME_GOODS_CATEGORY` | 28 |
| `NAME_CASH_LOAN_PURPOSE` | 25 |
| `PRODUCT_COMBINATION` | 17 |
| `NAME_SELLER_INDUSTRY` | 11 |
| `CODE_REJECT_REASON` | 9 |
| `CHANNEL_TYPE` | 8 |
| `NAME_TYPE_SUITE` | 7 |
| `WEEKDAY_APPR_PROCESS_START` | 7 |
| `NAME_PORTFOLIO` | 5 |
| `NAME_YIELD_GROUP` | 5 |
| `NAME_CONTRACT_TYPE` | 4 |
| `NAME_PAYMENT_TYPE` | 4 |
| `NAME_CLIENT_TYPE` | 4 |
| `NAME_CONTRACT_STATUS` | 4 |
| `NAME_PRODUCT_TYPE` | 3 |
| `FLAG_LAST_APPL_PER_CONTRACT` | 2 |

## `POS_CASH_balance.csv`

- **Dimensions** : 10,001,358 lignes × 8 colonnes
- **Mémoire chargée** : 1192.5 Mo
- **Types** : {'int64': 5, 'float64': 2, 'object': 1}
- **Colonnes ID** : SK_ID_PREV, SK_ID_CURR
- **Doublons (toutes colonnes)** : 0
- **Doublons sur colonnes ID** : 9065033
- **Colonnes avec NaN** : 2 / 8

### Top 15 colonnes avec NaN

| Colonne | n_missing | % missing |
|---------|-----------|-----------|
| `CNT_INSTALMENT_FUTURE` | 26,087 | 0.26 % |
| `CNT_INSTALMENT` | 26,071 | 0.26 % |

### Nombre de valeurs uniques par colonne catégorielle (object)

| Colonne | n_unique |
|---------|----------|
| `NAME_CONTRACT_STATUS` | 9 |

## `credit_card_balance.csv`

- **Dimensions** : 3,840,312 lignes × 23 colonnes
- **Mémoire chargée** : 918.2 Mo
- **Types** : {'float64': 15, 'int64': 7, 'object': 1}
- **Colonnes ID** : SK_ID_PREV, SK_ID_CURR
- **Doublons (toutes colonnes)** : 0
- **Doublons sur colonnes ID** : 3736005
- **Colonnes avec NaN** : 9 / 23

### Top 15 colonnes avec NaN

| Colonne | n_missing | % missing |
|---------|-----------|-----------|
| `AMT_PAYMENT_CURRENT` | 767,988 | 20.0 % |
| `AMT_DRAWINGS_ATM_CURRENT` | 749,816 | 19.52 % |
| `AMT_DRAWINGS_OTHER_CURRENT` | 749,816 | 19.52 % |
| `AMT_DRAWINGS_POS_CURRENT` | 749,816 | 19.52 % |
| `CNT_DRAWINGS_ATM_CURRENT` | 749,816 | 19.52 % |
| `CNT_DRAWINGS_POS_CURRENT` | 749,816 | 19.52 % |
| `CNT_DRAWINGS_OTHER_CURRENT` | 749,816 | 19.52 % |
| `AMT_INST_MIN_REGULARITY` | 305,236 | 7.95 % |
| `CNT_INSTALMENT_MATURE_CUM` | 305,236 | 7.95 % |

### Nombre de valeurs uniques par colonne catégorielle (object)

| Colonne | n_unique |
|---------|----------|
| `NAME_CONTRACT_STATUS` | 7 |

## `installments_payments.csv`

- **Dimensions** : 13,605,401 lignes × 8 colonnes
- **Mémoire chargée** : 870.7 Mo
- **Types** : {'float64': 5, 'int64': 3}
- **Colonnes ID** : SK_ID_PREV, SK_ID_CURR
- **Doublons (toutes colonnes)** : 0
- **Doublons sur colonnes ID** : 12607649
- **Colonnes avec NaN** : 2 / 8

### Top 15 colonnes avec NaN

| Colonne | n_missing | % missing |
|---------|-----------|-----------|
| `DAYS_ENTRY_PAYMENT` | 2,905 | 0.02 % |
| `AMT_PAYMENT` | 2,905 | 0.02 % |

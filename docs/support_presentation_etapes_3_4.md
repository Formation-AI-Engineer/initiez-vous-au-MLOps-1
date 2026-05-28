# Support de présentation — Étapes 3 & 4 (modélisation + optimisation)

> **Comment l'utiliser** : garde ce fichier ouvert dans un panneau à côté de tes notebooks
> (`05_modelisation.ipynb` puis `06_optimisation.ipynb`). Chaque bloc suit l'ordre de tes
> cellules. Pour chaque section : **💬 ce que tu dis** · **📊 le chiffre à citer** · **❓ si on te
> demande pourquoi**. Les chiffres sont arrondis ; lis la valeur exacte dans l'output de la cellule
> si on te la demande.

---

## 0. Pitch d'ouverture (30 s, avant d'ouvrir le 1er notebook)

💬 « L'objectif métier : prédire le **risque de défaut** d'un client Home Credit. Deux particularités
guident toute la démarche :
1. le jeu est **déséquilibré** — seulement ~8 % de défauts ;
2. les deux erreurs n'ont **pas le même coût** : rater un défaut (un faux négatif, on prête à
   quelqu'un qui ne rembourse pas) coûte bien plus cher qu'une fausse alerte (un faux positif, on
   refuse un bon client). On retient l'hypothèse de Michaël : **un FN coûte 10× un FP**.

→ Conséquence directe : je ne pilote **pas** sur l'accuracy, mais sur une **fonction de coût métier**
que j'ai définie moi-même. Tout le reste découle de là. »

❓ *« Pourquoi 10 ? »* → C'est l'hypothèse métier fournie (ordre de grandeur : un crédit perdu coûte
beaucoup plus qu'un client refusé). C'est un **paramètre** de ma fonction `business_cost(c_fn=10,
c_fp=1)` : si le métier change le ratio, je relance, rien d'autre à toucher.

---

# PARTIE A — Notebook `05_modelisation.ipynb` (étape 3)

> Le fil rouge de ce notebook : **un protocole commun** (CV stratifiée + holdout + MLflow) appliqué à
> 7 modèles, pour montrer que **le levier décisif n'est pas l'algo mais la gestion du déséquilibre**.

## A.1 — La fonction de coût métier (rappel, cellule de garde)

💬 « Avant tout modèle, j'ai défini la métrique de référence : `business_cost = (10·FN + 1·FP) / n`.
Elle est dans `src/modeling/metrics.py`, **testée unitairement** (6 tests), et exposée comme scorer
sklearn réutilisable dans `cross_val_score`/`GridSearchCV`. »

📊 Normalisée par `n` → comparable entre folds et entre modèles. Plus bas = mieux.

❓ *« Pourquoi normaliser par n ? »* → Pour que le coût d'un fold de 20K et d'un holdout de 61K soient
sur la même échelle.

## A.2 — Le protocole (cellule setup + définition des pipelines)

💬 « Chaque modèle est évalué de la même façon : **5-fold StratifiedKFold** sur le train (prédictions
**OOF** — out-of-fold), puis fit sur tout le train et **évaluation holdout** sur `X_val`, qui n'est
jamais vu pendant l'entraînement. Tout est encapsulé dans un **Pipeline** : imputation + scaling sont
recalculés *à l'intérieur de chaque fold* → **pas de fuite de données**. »

❓ *« Pourquoi stratifié ? »* → Pour garder les ~8 % de défauts dans chaque fold ; sinon un fold
pourrait être très pauvre en positifs et fausser l'estimation.
❓ *« C'est quoi l'OOF ? »* → Chaque ligne du train reçoit une proba prédite par un modèle qui ne l'a
**pas** vue à l'entraînement → estimation honnête sans toucher au holdout.

## A.3 — Les 3 baselines (Runs 1-2-3 : Dummy, LogReg, RF)

💬 « Je commence simple, comme recommandé. Trois enseignements en regardant les observations 📊 sous
chaque run : »

📊 À citer :
- **Dummy stratified** : AUC ≈ 0.50, business_cost ≈ 0.81. C'est mon **plancher**.
- **LogReg baseline** : AUC = 0.76 (vrai signal !) **mais recall défauts = 4 %**, cost ≈ 0.78.
- **RF baseline** : AUC = 0.74, **recall défauts = 0 %** (prédit « pas de défaut » pour tout le
  monde au seuil 0.5).

💬 **Le moment clé à souligner** : « Regardez le piège — le Dummy a une **accuracy de 0.85** et la
LogReg de 0.92. Si je jugeais à l'accuracy, je dirais que ça marche très bien. Or le recall sur les
défauts est quasi nul : le modèle ne sert à **rien** côté métier. C'est exactement pourquoi je pilote
sur le `business_cost` et pas l'accuracy. »

❓ *« Pourquoi RF est sous LogReg ? »* → La forêt non réglée n'exploite pas mieux les 800 features
ici, et au seuil 0.5 sur 8 % de positifs elle dégénère complètement.

## A.4 — Gestion du déséquilibre (Runs 4-5 : LogReg & RF `balanced`)

💬 « Maintenant je corrige le déséquilibre avec `class_weight='balanced'` : sklearn pondère la classe
minoritaire (poids ≈ 11.4 pour 8 % de défauts). C'est le levier décisif. »

📊 À citer (LogReg balanced 🏆) :
- business_cost : **0.78 → 0.53** (−33 %)
- recall défauts : **4 % → 68 %** (×18)
- **AUC quasi inchangée** (0.762 → 0.761)
- accuracy : 0.92 → 0.71 (baisse **assumée**)

💬 **Le point conceptuel à marteler** : « L'AUC ne bouge presque pas — c'est normal et c'est le cœur
de l'idée. `class_weight` ne change **pas le pouvoir de classement** du modèle, il déplace le **point
de fonctionnement** : le modèle ose enfin prédire la classe 1. La baisse d'accuracy est le prix
**voulu** : j'accepte plus de fausses alertes (×1) pour couper les défauts ratés (×10). »

📊 RF balanced : cost 0.64, recall 33 % → **nettement dominé** par LogReg balanced.

❓ *« Pourquoi LogReg balanced > RF balanced ? »* → Pondérer directement la perte (gradient) est plus
efficace que pondérer les splits Gini de la forêt. Observé et cohérent ici.

## A.5 — Boosting (Runs 6-7 : XGBoost & LightGBM `scale_pos_weight`)

💬 « Je passe aux modèles state-of-the-art sur données tabulaires. Équivalent du `balanced` côté
boosting : `scale_pos_weight ≈ 11.4`. Avantage : XGB et LGBM gèrent les **NaN nativement** (pas
d'imputer) et sont rapides. »

📊 À citer :
- **XGBoost** : AUC 0.768, cost 0.545, recall 0.52 — meilleur **F1** (bon compromis).
- **LightGBM** ⭐ : **meilleure AUC de tous = 0.774**, cost 0.533 (2ᵉ), recall 0.59, et surtout
  **~146 s de CV contre ~2046 s pour LogReg balanced → ~14× plus rapide**.

❓ *« Pourquoi LightGBM ne bat-il pas LogReg sur le coût ? »* → Sans tuning, le boosting brut a un
recall un peu plus bas (0.59 vs 0.68) ; comme mon coût favorise le recall, LogReg garde l'avantage
*au seuil 0.5*. Mais c'est temporaire : LightGBM a la meilleure AUC donc **plus de marge** une fois
le seuil et les hyperparamètres optimisés (= étape 4).

## A.6 — Tableau récap & choix du candidat (dernière cellule)

💬 « Synthèse des 7 runs, triés sur le business_cost. Trois conclusions :
1. **Le rééquilibrage est LE levier** : il fait chuter le coût de ~0.80 à ~0.53, bien plus que
   l'écart entre familles de modèles.
2. **AUC ≠ valeur métier** : je pilote sur le coût, pas sur l'AUC ni l'accuracy.
3. **Deux finalistes** : LogReg balanced (meilleur coût brut) et LightGBM (meilleure AUC, 14× plus
   rapide). **Je retiens LightGBM pour l'étape 4** — sa meilleure AUC lui donne plus de marge une
   fois optimisé. »

📊 Si on veut voir l'UI : `mlflow ui --backend-store-uri sqlite:///mlflow.db` → comparaison des 7 runs,
tags `model_family`/`strategy`/`git_commit`/`dataset_version`, courbe `fold_auc` par fold.

---

# PARTIE B — Notebook `06_optimisation.ipynb` (étape 4)

> Le fil rouge : on prend LightGBM et on optimise en **deux temps séparés** — d'abord la *qualité de
> classement* (hyperparams, sur l'AUC), puis le *point de décision* (le seuil, sur le coût métier).
> Puis on livre la démarche MLOps : interprétabilité, registry, serving.

## B.1 — Cadrage (cellule markdown d'intro)

💬 « Candidat retenu : LightGBM. Je l'optimise en deux étapes distinctes, et je vais expliquer
**pourquoi séparées** : »

❓ **La question qui peut tomber — apprends cette réponse :** *« Pourquoi tuner sur l'AUC puis le
seuil séparément, et pas directement sur le coût ? »*
→ « Le `business_cost` dépend du seuil. Si je tunais les hyperparamètres en mesurant le coût à 0.5,
je mélangerais deux leviers. Je règle donc d'abord la **qualité de classement** (l'AUC, qui est
*threshold-free* et robuste), puis j'optimise le **point de fonctionnement** (le seuil) là où ça
compte vraiment pour le métier. »

## B.2 — Tuning des hyperparamètres (4.1, GridSearchCV)

💬 « `GridSearchCV` sur un grid compact de 8 combinaisons, centré sur les leviers les plus impactants
de LightGBM (`num_leaves`, `learning_rate`), avec des valeurs encadrant celles des kernels Kaggle
que j'ai ré-optimisées avec **ma** CV. Scoring = AUC. CV à 3 folds ici (au lieu de 5) pour diviser le
temps par ~1.7 — le modèle final sera ré-évalué proprement. »

📊 24 fits, ~15-20 min. `best_params` et `gridsearch_best_auc_cv` loggés dans le run final.

❓ *« Pourquoi GridSearch et pas Optuna ? »* → Optuna était optionnel ; sur un grid de 8 combos bien
ciblé, GridSearch suffit et reste lisible. Optuna serait le prochain pas pour un balayage plus fin.

## B.3 — Optimisation du seuil métier (4.2)

💬 « Je récupère les probas **OOF** du modèle tuné (`cross_val_predict`, donc honnêtes), je balaie le
seuil de 0.01 à 0.99 et je garde celui qui **minimise le business_cost**. Je trace la courbe coût vs
seuil. »

📊 À citer :
- Optimum OOF ≈ **0.49** (et **pas** 0.5 — vigilance de l'énoncé : ne jamais garder 0.5 sans
  justification).
- La courbe est **quasi-plate autour de 0.5** : le gain à 0.49 est marginal (~0.3 %), à commenter
  honnêtement.

❓ *« Le gain est minuscule, pourquoi s'embêter ? »* → Justement, montrer la courbe **prouve** que 0.5
n'est pas magique et que mon point de fonctionnement est choisi, pas subi. Et l'optimum est en
dessous de 0.5, ce qui est cohérent avec un FN qui coûte 10×.

## B.4 — Robustesse du seuil (4.3)

💬 « Test de robustesse : je compare le seuil optimal sur l'OOF du train (**0.49**) à celui qui
minimiserait le coût sur le **holdout** (**0.54**). L'écart n'est que de **0.05** → le seuil
**généralise**, ma décision est robuste. »

⚠️ **Point méthodo à mettre en avant** : « J'évalue ensuite au seuil **OOF (0.49)**, surtout pas au
seuil holdout 0.54 — sinon je choisirais le seuil *sur* le jeu de test, c'est une fuite de
sélection. »

## B.5 — Modèle final + évaluation holdout (4.4)

💬 « Je garde les hyperparamètres de 4.1 et le seuil de 4.2, mais je **ré-entraîne sur le train
complet (246K)** pour exploiter toutes les données — LightGBM y tient (NaN natifs, faible empreinte
mémoire). Évaluation finale sur le holdout 61K, jamais vu. »

📊 Résultats holdout @ seuil 0.49 (lis les valeurs exactes dans l'output) :
- AUC ≈ **0.78**
- business_cost ≈ **0.50**
- recall défauts ≈ **0.72**
- F1 ≈ 0.28 · accuracy ≈ 0.71

💬 « **AUC 0.78 < 0.82** → pas de suspicion d'overfit (c'était l'alerte de Michaël). Et on a tenu la
promesse de l'étape 3 : LightGBM optimisé passe sous le coût de LogReg balanced. »

❓ *« Pourquoi ré-entraîner sur le train complet alors que le tuning était sur 100K ? »* → Le
sous-échantillon servait à comparer vite les runs et tenir dans la RAM. Une fois les
hyperparamètres figés, j'utilise toutes les données pour le modèle de production.

❓ *« F1 et accuracy sont bas, c'est grave ? »* → Non, c'est **assumé** : j'optimise le coût métier,
qui privilégie le recall sur les défauts. Un F1/accuracy élevé signifierait que je laisse passer des
défauts.

## B.6 — Logging MLflow du modèle final (run `lgbm_tuned_full_v1`)

💬 « Je loggue tout : hyperparams, `best_threshold` (le paramètre clé du déploiement), métriques
holdout au seuil retenu, artefacts (matrice de confusion, ROC, PR, rapport), et le **modèle sérialisé
avec sa signature** — prêt pour le registry. »

📌 Détail soigné à mentionner si on regarde le code : « J'ai re-typé les colonnes entières en float64
dans la signature, car LightGBM accepte les NaN mais une colonne typée int dans le schéma MLflow ne
peut pas porter de NaN — sinon l'enforcement de schéma casserait au serving. »

❓ *« C'est quoi ce warning pickle/skops ? »* → Avis de sécurité générique de MLflow : le format
pickle peut exécuter du code à la désérialisation. Le risque ne concerne qu'un fichier modèle
**altéré par un tiers**, ce qui ne s'applique pas à un modèle que je produis et recharge en local.
Sans conséquence ici.

## B.7 — Interprétabilité SHAP (4.5)

💬 « Mission de Michaël : expliquer le modèle à deux niveaux avec **SHAP** (valeurs de Shapley,
cohérentes au global et au local), sur un échantillon de 2 000 clients du holdout :
- **Globale** (`summary_plot` bar + beeswarm) : quelles features pèsent le plus globalement.
- **Locale** (`waterfall`) : pourquoi *ce* client précis est accepté ou refusé — un bon, un mauvais. »

💬 **Contrôle métier à souligner** : « Je vérifie que le top des features a du **sens** — les sources
externes `EXT_SOURCE`, les annuités, les montants — et qu'aucun **identifiant** (`SK_ID_*`) ni fuite
ne domine le modèle. C'est mon garde-fou anti-leakage. »

❓ *« C'est quoi le warning SHAP "list of ndarray" ? »* → Purement informatif : pour un classifieur
binaire LightGBM, SHAP renvoie une liste `[classe 0, classe 1]`. Mon helper `_binary_tree_shap`
prend bien la classe 1 (le défaut). Sans impact, mes figures sont correctes.

## B.8 — Model Registry (4.6)

💬 « J'enregistre le modèle final dans le **Model Registry** MLflow sous un nom versionné
(`home-credit-scoring-lgbm`), avec description, tags métier et un **alias `production`**. »

📌 À préciser (montre que tu connais les versions) : « En MLflow 3.x, les *stages*
`None → Staging → Production` sont **dépréciés** au profit des **alias** (`@production`). Le cycle de
promotion demandé par l'énoncé est matérialisé par l'alias + un tag `stage`. »

## B.9 — Serving (4.7)

💬 « Je teste le serving REST. `mlflow models serve` est un process séparé, donc dans un terminal :

```bash
mlflow models serve -m "models:/home-credit-scoring-lgbm@production" --port 5001 --env-manager local
```

Puis un appel HTTP sur `/invocations` au format `dataframe_split`. La réponse est la **probabilité de
défaut** ; la décision finale = `proba >= 0.49`. »

📌 « La cellule fait d'abord une validation locale (`pyfunc.predict`, qui tourne dans le Run All), puis
tente l'appel HTTP sans planter si le serveur n'est pas lancé. »

## B.10 — Bilan (4.8)

💬 « Pour résumer la démarche MLOps livrée : GridSearch → seuil métier optimisé → robustesse
OOF↔holdout → éval holdout → interprétabilité SHAP globale+locale → Model Registry avec alias
production → serving REST testé. Tout est tracé dans MLflow et reproductible. »

---

## Annexe — Questions transverses qui peuvent surgir dans la discussion

| Question | Réponse courte |
|---|---|
| Pourquoi sous-échantillonner à 100K ? | Contrainte RAM (WSL 8 GB) : LogReg lbfgs/saga sur 246K×800 fait crasher le kernel. Sous-échantillon **stratifié** (8 % préservés) + float32 + `liblinear`. Le holdout reste full (61K) → éval honnête. |
| Pourquoi `liblinear` pour la LogReg ? | Solveur C++ mono-thread, < 2 GB RAM, supporte `class_weight`. lbfgs/saga explosaient la mémoire. |
| Pourquoi un backend SQLite pour MLflow ? | `sqlite:///mlflow.db` requis pour le Model Registry (le backend fichier `mlruns/` ne le supporte pas). |
| Comment tu évites le data leakage ? | (1) Préprocessing dans le Pipeline → refit par fold. (2) Probas OOF via cross-val. (3) Holdout jamais vu. (4) Seuil choisi sur OOF, pas sur le holdout. (5) Contrôle SHAP : pas d'ID dans le top features. |
| Pourquoi ne pas avoir fait SMOTE ? | Optionnel. `class_weight`/`scale_pos_weight` donnent déjà l'effet voulu sans dépendance externe ni risque de leakage en CV. SMOTE serait une variante à tester ensuite. |
| Et le MLPClassifier ? | Optionnel aussi ; les deux boosting couvrent largement le besoin « modèle puissant ». |
| Le score final te paraît bon ? | AUC 0.78 est cohérent avec les leaderboards Kaggle (0.78-0.80 sur full data) ; je suis légèrement en dessous car tuning sur sous-échantillon. L'objectif n'était pas le top Kaggle mais une **démarche MLOps complète et un coût métier optimisé**. |

## Phrase de conclusion

💬 « Le message clé du projet : sur un problème déséquilibré à coûts asymétriques, **la métrique et le
seuil comptent autant que l'algorithme**. J'ai construit un protocole reproductible et tracé, montré
que le rééquilibrage est le levier décisif, choisi LightGBM pour sa marge, optimisé hyperparams puis
seuil séparément, et livré la chaîne MLOps de bout en bout — interprétabilité, registry et serving. »

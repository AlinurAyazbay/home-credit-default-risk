# Home Credit Default Risk: predicting loan default

Data Mining final project, KBTU (Dec 2026). Team: Birzhan Artykbay, Alinur Ayazbay, Maksat Sailau.

**Question.** From the application alone, how likely is a client with little or no credit history to have payment difficulties?

**Data.** Public Kaggle dataset [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data), file `application_train.csv`: 307,511 applications, 122 columns, 8.07% defaults. The data is not included here; download it from Kaggle and put it next to the notebook.

## Results (test set, used once at the end)

| Metric | Value |
|---|---|
| Best model | LightGBM |
| ROC-AUC | **0.771** (95% bootstrap CI 0.762-0.778) |
| PR-AUC | 0.264 |
| Riskiest 10% of applicants | hold **35% of all defaults** (28.5% default rate, 3.5x the 8.07% average) |

LightGBM beat logistic regression and random forest by +0.018 to +0.024 AUC (95% bootstrap CI of the difference above zero in every comparison).

## What we did
- **Leakage-safe pipeline:** split 70/15/15 first; every learned step (medians, caps, scaling, encoding, PCA, feature selection) is fitted on the training set only.
- **Data errors:** the `DAYS_EMPLOYED = 365243` code (18% of rows, almost all pensioners) kept as a flag, because that group defaults less (5.4% vs 8.7%).
- **Statistics:** t-tests, chi-square and ANOVA with effect sizes (Cohen's d, Cramer's V), since with 215K rows almost everything is "significant".
- **Feature engineering:** 18 new features; the mean of the three external scores (AUC 0.717) beats the best single score (0.678). 43 building features compressed to 9 PCA components keeping 91% of the variance.
- **Models:** baselines, logistic regression, KNN, decision tree, random forest, LightGBM; class imbalance handled with class weights, undersampling and threshold tuning on validation.
- **Interpretation:** permutation importance, effect plots and an error analysis of missed defaults.

## Run
Open `home_credit_default_risk.ipynb` in Jupyter or Colab, place `application_train.csv` next to it, then Run All.

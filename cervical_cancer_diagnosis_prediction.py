'''
Cervical Cancer Diagnosis Prediction

Dataset:
Cervical Cancer (Risk Factors) Dataset

Objective:
Predict diagnosis of cervical cancer using demographic information, habits, and historic medical records of patients.

Models:
- Logistic Regression (L2)
- Random Forest

Evaluation:
- 5-fold Stratified Cross-Validation
- F1 Score

Best Result:
Random Forest achieved a mean cross-validation F1 score of approximately 0.13.
'''

import pandas as pd
import matplotlib.pyplot as plt
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.max_colwidth', None)
pd.set_option('display.width', None)
pd.set_option('display.expand_frame_repr', False)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import f_classif
from sklearn.model_selection import StratifiedKFold


# 1. Problem definition

# Predicting diagnosis of cervical cancer using demographic information, habits, and historic medical records of
# patients.


# 2. Data loading

df = pd.read_csv('risk_factors_cervical_cancer.csv')
print(df.head())


# 3. Exploration

print(df.info()) # mostly object type but some of them needs to be converted into either NaN or integers.

print(df.isnull().sum().sort_values(ascending=False).head(20))

print(df.shape) # (858, 36)

print(df.columns.tolist()) # Hinselmann, Schiller, Citology, and Biopsy are the potential targets.


# 4. Preprocessing

df = df.replace("?", pd.NA) # replacing '?' entries with NaN.
df = df.apply(lambda x: pd.to_numeric(x, errors="coerce"))
print(df.head())

print(df.isnull().sum().sort_values(ascending=False).head(20))

# dropping columns with excessive missingness
df = df.drop([
    "STDs: Time since first diagnosis",
    "STDs: Time since last diagnosis"
], axis=1)

print(df.isnull().sum().sort_values(ascending=False).head(20))

df = df.fillna(df.median()) # NaN values are imputed with median of the corresponding column.

print(df.isnull().sum().sum()) # No NaN values.

y = df['Biopsy']
X = df.drop([
    'Biopsy',
    'Hinselmann',
    'Schiller',
    'Citology',
    'Dx:Cancer',
    'Dx:CIN',
    'Dx:HPV',
    'Dx'
], axis=1)

print(df["Biopsy"].value_counts()) # 0: 803; 1: 55
majority_baseline = df["Biopsy"].value_counts(normalize=True).max()
print('Majority baseline:', majority_baseline)

# 5. Baseline Models

# Logistic Regression with L2 Regularization (default)
pipeline_l2 = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(penalty="l2", max_iter=1000))
])

# Random Forest
rf_model = RandomForestClassifier(random_state=42)

# Logistic Regression models linear relationships, while Random Forest can capture non-linear patterns.


# 6. Feature Selection

# Selecting the 10 most informative predictors using ANOVA F-statistic.

selector = SelectKBest(
    score_func=f_classif,
    k=10
)

X_selected = selector.fit_transform(X, y)

selected_features = X.columns[selector.get_support()]

print("Selected Features:")
print(selected_features.tolist())


# 7. Evaluation (F1 score)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# F1 score is used because the target variable is highly imbalanced (93.6% negative vs 6.4% positive cases).

scores_lr_all = cross_val_score(
    pipeline_l2,
    X,
    y,
    cv=cv,
    scoring="f1"
)

scores_rf_all = cross_val_score(
    rf_model,
    X,
    y,
    cv=cv,
    scoring="f1"
)

scores_lr_selected = cross_val_score(
    pipeline_l2,
    X_selected,
    y,
    cv=cv,
    scoring="f1"
)

scores_rf_selected = cross_val_score(
    rf_model,
    X_selected,
    y,
    cv=cv,
    scoring="f1"
)

results = pd.DataFrame({
    "Model": [
        "Logistic Regression (All Features)",
        "Logistic Regression (Top 10 Features)",
        "Random Forest (All Features)",
        "Random Forest (Top 10 Features)"
    ],
    "Mean CV F1": [
        scores_lr_all.mean(),
        scores_lr_selected.mean(),
        scores_rf_all.mean(),
        scores_rf_selected.mean()
    ]
})

results = results.sort_values("Mean CV F1", ascending=False)

print(results)

results.plot(
    x="Model",
    y="Mean CV F1",
    kind="bar"
)

plt.show()


# 8. Conclusion

# Random Forest achieved the highest mean cross-validation F1 score (~0.13).
# Feature selection reduced the number of predictors from 26 to 10 while maintaining comparable performance.
# Logistic Regression failed to identify the minority class, likely due to the strong class imbalance in the dataset.
# Selected features were primarily related to smoking history, contraceptive use, and sexually transmitted diseases,
# which are known cervical cancer risk factors.


# 9. Limitations

# Strong class imbalance (93.6% vs 6.4%)
# Missing values required imputation
# Only two machine learning models were evaluated
# No independent test set was available
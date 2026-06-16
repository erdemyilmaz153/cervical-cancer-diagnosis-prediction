# Cervical Cancer Diagnosis Prediction

## Objective
- Predict diagnosis of cervical cancer using demographic information, habits, and historic medical records of patients.

## Dataset
- Cervical Cancer (Risk Factors) Dataset (UCI Machine Learning Repository)

## Models Used
- Logistic Regression (L2)
- Random Forest

## Feature Selection
- SelectKBest with ANOVA F-statistic (f_classif) was used to identify the 10 most informative predictors.

## Evaluation Method
- 5-fold Stratified Cross-Validation
- F1 Score

## Results
| Model | Mean CV F1 |
|---------|---------:|
| Random Forest (All Features) | 0.126 |
| Random Forest (Top 10 Features) | 0.107 |
| Logistic Regression (All Features) | 0.000 |
| Logistic Regression (Top 10 Features) | 0.000 |

## Best Result
- Random Forest achieved the highest mean cross-validation F1 score (~0.13). Feature selection reduced the number of predictors from 26 to 10 while maintaining comparable performance.

## Interpretation
- Selected features were primarily related to smoking history, contraceptive use, and sexually transmitted diseases, which are known cervical cancer risk factors.

## Limitations
- Strong class imbalance (93.6% vs 6.4%)
- Missing values required imputation
- Only two machine learning models were evaluated
- No independent test set was available
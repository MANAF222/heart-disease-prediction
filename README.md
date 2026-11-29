# Heart Disease Prediction

Machine learning project (Module 3) by Abdul Manaf-004055.

## Problem
Predict whether a patient has heart disease from 11 clinical features, so a clinician can decide who needs further tests first. This is a binary classification problem, and recall matters because a missed patient is the costlier mistake.

## Dataset
[Heart Failure Prediction (Kaggle)](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction): 918 patients, 11 features, label `HeartDisease` (0 or 1). 172 Cholesterol values and 1 RestingBP value were recorded as 0, which is impossible, so they are treated as missing.

## Method
- 80/20 stratified train/test split (`random_state=42`)
- Baseline: always predict the most common class (accuracy 0.553)
- `Pipeline` with `ColumnTransformer`: median imputation + `StandardScaler` for numeric columns, most-frequent imputation + `OneHotEncoder` for categorical columns, so nothing leaks from validation or test data
- 5-fold stratified cross-validation on four models: Logistic Regression, KNN, Random Forest, Gradient Boosting

## Results
Random Forest was chosen for the best cross-validated F1 (0.876).

| Metric (test set, 184 patients) | Score |
|---|---|
| Accuracy | 0.880 |
| Precision | 0.885 |
| Recall | 0.902 |
| F1 | 0.893 |

Confusion matrix: 70 true negatives, 12 false alarms, 10 missed patients, 92 true positives.

Errors are almost twice as common when cholesterol was missing (18.6% vs 9.9%). A missing-value flag is a likely improvement.

## Files
- `Heart_Disease_Prediction.ipynb`: full notebook with outputs
- `AbdulManaf_ML_Project.pptx`: presentation slides

## How to run
Open the notebook in Google Colab and choose Runtime > Run all. The dataset downloads automatically with `kagglehub`.

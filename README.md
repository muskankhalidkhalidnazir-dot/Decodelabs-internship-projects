# DecodeLabs Data Science Internship

## Repository structure
```
README.md
requirements.txt
Project_1/   -> Advanced EDA & Feature Engineering
Project_2/   -> Fraud Detection Pipeline (Supervised Learning)
```

## Project 1 - Advanced EDA & Feature Engineering
`Project_1/project1_eda_feature_engineering.py`
- Missing-value rules (drop / median / group-wise / KNN), Mean vs KNN comparison
- IQR winsorization, 8 engineered features, one-hot encoding, collinearity removal, validation

## Project 2 - Fraud Detection Pipeline (Supervised Learning)
`Project_2/project2_fraud_detection.py`
- Stratified split before any scaling or SMOTE (no data leakage)
- imblearn Pipelines: Scaler -> SMOTE -> Logistic Regression, and SMOTE -> Random Forest
- GridSearchCV (5-fold) with SMOTE applied inside each fold
- Evaluated with Precision, Recall, F1, ROC-AUC and PR-AUC (Accuracy is not used)

## How to run
```
pip install -r requirements.txt
python Project_1/project1_eda_feature_engineering.py
python Project_2/project2_fraud_detection.py
```
Project 2 uses `creditcard.csv` (Kaggle Credit Card Fraud Detection, target `Class`) if it is in the
folder you run from; otherwise it generates a demo dataset.

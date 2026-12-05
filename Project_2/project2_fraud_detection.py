"""
DecodeLabs Data Science - Project 2: Supervised Learning (Fraud Detection Pipeline)
===================================================================================
What this script does (follows the "Zero-Leakage Protocol" from the project slides):
  1. Loads credit-card style data (real Kaggle file if present, otherwise a generated demo set)
  2. Stratified 80/20 train/test split BEFORE any scaling or SMOTE
  3. Shows the "Illusion of Accuracy" with a model that always predicts "Legitimate"
  4. Builds imblearn Pipelines:  LR = Scaler -> SMOTE -> LogisticRegression
                                 RF = SMOTE -> RandomForest
  5. Tunes both with GridSearchCV (5-fold stratified CV, SMOTE applied inside every fold)
  6. Evaluates on the untouched test set using Precision, Recall, F1, ROC-AUC (no Accuracy)
  7. Saves plots, a results table and the best model

Google Colab: run this first in a cell ->   !pip install imbalanced-learn
Own data: put 'creditcard.csv' (Kaggle "Credit Card Fraud Detection", target column 'Class')
          next to this script / in the Colab files panel. Otherwise demo data is generated.
"""

# ----------------------------------------------------------------------------
# 0. IMPORTS
# ----------------------------------------------------------------------------
import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import joblib

from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve, precision_recall_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline          # NOT sklearn's Pipeline (see slides)
except ImportError as e:
    raise SystemExit(
        "imbalanced-learn is not installed.\n"
        "In Colab run:  !pip install imbalanced-learn\n"
        "Locally run:   pip install imbalanced-learn"
    ) from e

warnings.filterwarnings("ignore")
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 50)

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
DATA_PATH = "creditcard.csv"   # real dataset if this file exists, else demo data
TARGET = "Class"               # 1 = fraud, 0 = legitimate
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
MAX_ROWS = 40000               # stratified subsample so tuning finishes quickly. None = use all rows
DEMO_ROWS = 40000
DEMO_FRAUD_RATE = 0.005        # demo data only (real data is ~0.17%)


# ----------------------------------------------------------------------------
# 1. DATA
# ----------------------------------------------------------------------------
def make_demo_data(n=DEMO_ROWS, fraud_rate=DEMO_FRAUD_RATE, seed=RANDOM_STATE):
    """Generated stand-in for the credit-card dataset (V1..V28, Time, Amount, Class)."""
    X, y = make_classification(
        n_samples=n, n_features=28, n_informative=12, n_redundant=4,
        n_clusters_per_class=2, weights=[1 - fraud_rate, fraud_rate],
        class_sep=1.2, flip_y=0.0, random_state=seed)
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 29)])
    df["Time"] = rng.integers(0, 172800, n).astype(float)
    # Heavy-tailed amounts on a very different scale than V1..V28 (why LR needs a scaler)
    df["Amount"] = np.where(y == 1, rng.lognormal(4.8, 1.3, n), rng.lognormal(3.6, 1.2, n)).round(2)
    df[TARGET] = y
    return df


def load_data():
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        print(f"Loaded real dataset: {DATA_PATH}")
    else:
        df = make_demo_data()
        print(f"'{DATA_PATH}' not found -> using generated demo data")
    if TARGET not in df.columns:
        raise SystemExit(f"Target column '{TARGET}' not found. Columns: {list(df.columns)}")
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    if MAX_ROWS and len(df) > MAX_ROWS:
        df, _ = train_test_split(df, train_size=MAX_ROWS, stratify=df[TARGET],
                                 random_state=RANDOM_STATE)
        df = df.reset_index(drop=True)
        print(f"Stratified subsample to {MAX_ROWS} rows (set MAX_ROWS = None to use everything)")
    return df


# ----------------------------------------------------------------------------
# 2. METRICS (no Accuracy - by design)
# ----------------------------------------------------------------------------
def evaluate(name, model, X_test, y_test):
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "Model": name,
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, proba),
        "PR-AUC": average_precision_score(y_test, proba),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }, proba


def show_plot(fig, filename):
    fig.tight_layout()
    fig.savefig(filename, dpi=120)
    print(f"Saved {filename}")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


# ----------------------------------------------------------------------------
# 3. MAIN
# ----------------------------------------------------------------------------
def main():
    t0 = time.time()
    print("=" * 78)
    print("STEP 1: LOAD DATA")
    df = load_data()
    counts = df[TARGET].value_counts().sort_index()
    print(f"Shape: {df.shape}")
    print(f"Legitimate: {counts[0]} ({counts[0] / len(df):.2%}) | Fraud: {counts[1]} ({counts[1] / len(df):.2%})")

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["Legitimate", "Fraud"], [counts[0], counts[1]], color=["#2a9d8f", "#e76f51"])
    ax.set_yscale("log"); ax.set_title("Class distribution (log scale)"); ax.set_ylabel("Transactions")
    show_plot(fig, "class_distribution.png")

    print("\nSTEP 2: STRATIFIED TRAIN/TEST SPLIT (before any scaling or SMOTE)")
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    print(f"Train: {X_train.shape} (fraud {y_train.mean():.3%}) | Test: {X_test.shape} (fraud {y_test.mean():.3%})")

    print("\nSTEP 3: THE ILLUSION OF ACCURACY")
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    dummy_acc = float((dummy.predict(X_test) == y_test).mean())
    dummy_rec = recall_score(y_test, dummy.predict(X_test), zero_division=0)
    print(f"A model that ALWAYS says 'Legitimate' scores {dummy_acc:.2%} accuracy "
          f"but catches {dummy_rec:.0%} of fraud (recall = {dummy_rec:.2f}).")
    print("-> Accuracy is discarded. We evaluate with Precision, Recall, F1 and ROC-AUC only.")

    results, probas = [], {}
    base_row, base_proba = evaluate("Baseline (always legitimate)", dummy, X_test, y_test)
    results.append(base_row)

    print("\nSTEP 4: NO-SMOTE REFERENCE (Logistic Regression, scaler only)")
    ref_lr = Pipeline([("scaler", StandardScaler()),
                       ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))])
    ref_lr.fit(X_train, y_train)
    row, probas["LR without SMOTE"] = evaluate("Logistic Regression (no SMOTE)", ref_lr, X_test, y_test)
    results.append(row)
    print(f"Recall {row['Recall']:.3f} | Precision {row['Precision']:.3f} | ROC-AUC {row['ROC-AUC']:.3f}")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    print("\nSTEP 5: LOGISTIC REGRESSION  [Scaler -> SMOTE -> LR]  + GridSearchCV")
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),                       # lives INSIDE the pipeline
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    lr_grid = {"smote__k_neighbors": [3, 5, 7], "classifier__C": [0.01, 0.1, 1.0]}
    lr_search = GridSearchCV(lr_pipe, lr_grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True)
    t = time.time()
    lr_search.fit(X_train, y_train)
    print(f"Best params: {lr_search.best_params_}")
    print(f"Best CV ROC-AUC: {lr_search.best_score_:.4f}  ({time.time() - t:.0f}s)")
    row, probas["Logistic Regression + SMOTE"] = evaluate(
        "Logistic Regression + SMOTE", lr_search.best_estimator_, X_test, y_test)
    results.append(row)

    print("\nSTEP 6: RANDOM FOREST  [SMOTE -> RF]  + GridSearchCV (no scaler needed)")
    rf_pipe = Pipeline([
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("classifier", RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    rf_grid = {"smote__k_neighbors": [3, 5], "classifier__max_depth": [10, 20]}
    rf_search = GridSearchCV(rf_pipe, rf_grid, scoring="roc_auc", cv=cv, n_jobs=1, refit=True)
    t = time.time()
    rf_search.fit(X_train, y_train)
    print(f"Best params: {rf_search.best_params_}")
    print(f"Best CV ROC-AUC: {rf_search.best_score_:.4f}  ({time.time() - t:.0f}s)")
    row, probas["Random Forest + SMOTE"] = evaluate(
        "Random Forest + SMOTE", rf_search.best_estimator_, X_test, y_test)
    results.append(row)

    print("\nSTEP 7: FINAL EVALUATION ON THE UNTOUCHED TEST SET")
    res = pd.DataFrame(results)
    show_cols = ["Model", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
    print(res[show_cols].round(4).to_string(index=False))
    print("\nConfusion-matrix counts:")
    print(res[["Model", "TP", "FP", "FN", "TN"]].to_string(index=False))
    res.round(4).to_csv("model_comparison.csv", index=False)
    print("Saved model_comparison.csv")

    # best model = highest ROC-AUC among the two tuned SMOTE models
    tuned = res[res["Model"].isin(["Logistic Regression + SMOTE", "Random Forest + SMOTE"])]
    best_name = tuned.sort_values("ROC-AUC", ascending=False).iloc[0]["Model"]
    best_model = lr_search.best_estimator_ if best_name.startswith("Logistic") else rf_search.best_estimator_
    print(f"\nBest tuned model by ROC-AUC: {best_name}")
    joblib.dump(best_model, "best_fraud_model.joblib")
    print("Saved best_fraud_model.joblib")

    print("\nSTEP 8: PLOTS")
    # ROC curves
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Random guess")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves (test set)"); ax.legend(loc="lower right", fontsize=8)
    show_plot(fig, "roc_curves.png")

    # Precision-Recall curves
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in probas.items():
        prec, rec, _ = precision_recall_curve(y_test, p)
        ax.plot(rec, prec, label=f"{name} (AP={average_precision_score(y_test, p):.3f})")
    ax.axhline(y_test.mean(), color="k", linestyle="--", label="No-skill")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves (test set)"); ax.legend(fontsize=8)
    show_plot(fig, "precision_recall_curves.png")

    # Confusion matrices of the two tuned models
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name in zip(axes, ["Logistic Regression + SMOTE", "Random Forest + SMOTE"]):
        pred = (probas[name] >= 0.5).astype(int)
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred legit", "Pred fraud"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Actual legit", "Actual fraud"])
        ax.set_title(name, fontsize=10)
    show_plot(fig, "confusion_matrices.png")

    # Metric comparison bars
    plot_df = res[res["Model"] != "Baseline (always legitimate)"].set_index("Model")[
        ["Precision", "Recall", "F1", "ROC-AUC"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_df.plot(kind="bar", ax=ax, rot=15)
    ax.set_ylim(0, 1.05); ax.set_title("Model comparison (test set)")
    ax.legend(loc="lower right", fontsize=8)
    show_plot(fig, "metric_comparison.png")

    print(f"\nDONE in {time.time() - t0:.0f}s. SMOTE was applied only inside training folds - zero leakage.")
    return res


if __name__ == "__main__":
    results_df = main()

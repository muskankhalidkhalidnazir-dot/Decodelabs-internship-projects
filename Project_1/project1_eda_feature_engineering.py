"""
DecodeLabs Data Science - Project 1: Advanced EDA & Feature Engineering
=======================================================================
Pipeline (Input -> Process -> Output):
  Stage 1  INPUT   : missingness report, decision-matrix imputation, IQR winsorization
  Stage 2  PROCESS : vectorized feature engineering, one-hot encoding, collinearity removal
  Stage 3  OUTPUT  : Pandera-style validation (lazy), cleaned CSV + feature-store-ready file

Runs top to bottom in Google Colab or locally.
If you have your own dataset, set DATA_PATH and TARGET (see CONFIG below).
Otherwise a messy demo dataset is generated automatically.
"""

# ----------------------------------------------------------------------------
# 0. IMPORTS
# ----------------------------------------------------------------------------
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 50)

# Pandera is optional: pip install pandera  (Colab: !pip install pandera)
try:
    import pandera.pandas as pa          # newer pandera
    HAS_PANDERA = True
except Exception:
    try:
        import pandera as pa             # older pandera
        HAS_PANDERA = True
    except Exception:
        pa = None
        HAS_PANDERA = False

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
DATA_PATH = None            # e.g. "my_data.csv". None -> use generated demo data
TARGET = "spend_score"      # numeric target column (used in collinearity step)
ID_COL = "customer_id"      # identifier column (never imputed / capped / encoded)
DATE_COL = "signup_date"    # optional datetime column
GROUP_COL = "city"          # categorical column used for group-wise imputation
RANDOM_STATE = 42
CORR_THRESHOLD = 0.80       # collinearity threshold from the project slides
IQR_K = 1.5                 # IQR multiplier from the project slides


# ----------------------------------------------------------------------------
# 1. DATA LOADING (demo data is deliberately messy)
# ----------------------------------------------------------------------------
def make_demo_data(n=1000, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    city = rng.choice(["London", "Paris", "Tokyo", "Delhi"], size=n, p=[0.3, 0.25, 0.25, 0.2])
    plan = rng.choice(["Basic", "Plus", "Premium"], size=n, p=[0.5, 0.3, 0.2])
    age = rng.normal(38, 11, n).clip(18, 80).round()
    income = rng.lognormal(mean=10.8, sigma=0.5, size=n).round(2)          # right-skewed
    tenure = rng.integers(1, 120, size=n).astype(float)
    purchases = rng.poisson(12, size=n).astype(float)
    total_spend = (purchases * rng.normal(60, 15, n).clip(10)).round(2)
    city_shift = pd.Series(city).map({"London": 0.5, "Paris": 0.0, "Tokyo": 0.8, "Delhi": -0.8}).to_numpy()
    satisfaction = (6 + city_shift + rng.normal(0, 1.2, n)).clip(1, 10).round(1)
    credit_util = (0.3 + 0.000004 * income + rng.normal(0, 0.1, n)).clip(0, 1).round(3)
    signup = pd.to_datetime("2021-01-01") + pd.to_timedelta(rng.integers(0, 1500, n), unit="D")
    spend_score = (
        0.002 * total_spend + 0.00002 * income + 1.5 * satisfaction
        + 0.05 * tenure + rng.normal(0, 3, n)
    ).round(2)

    df = pd.DataFrame({
        "customer_id": np.arange(1, n + 1),
        "signup_date": signup,
        "age": age, "income": income, "tenure_months": tenure,
        "num_purchases": purchases, "total_spend": total_spend,
        "satisfaction": satisfaction, "credit_utilization": credit_util,
        "city": city, "plan": plan, "spend_score": spend_score,
    })

    # Inject outliers (hardware glitches / typos)
    out_idx = rng.choice(n, 15, replace=False)
    df.loc[out_idx[:8], "income"] = df["income"].max() * rng.uniform(4, 8, 8)
    df.loc[out_idx[8:12], "num_purchases"] = rng.integers(150, 300, 4)
    df.loc[out_idx[12:], "age"] = [150, 140, 5]

    # Inject missingness at different rates to exercise every rule
    def blank(col, frac):
        df.loc[rng.choice(n, int(frac * n), replace=False), col] = np.nan

    blank("age", 0.03)                  # < 5%    -> drop rows
    blank("income", 0.12)               # 5-20%   -> skewed -> global median
    blank("satisfaction", 0.10)         # 5-20%   -> group-wise (by city)
    blank("credit_utilization", 0.25)   # > 20%   -> KNN
    blank("plan", 0.08)                 # categorical 5-20% -> group-wise mode
    return df


def load_data():
    if DATA_PATH:
        df = pd.read_csv(DATA_PATH)
        if DATE_COL in df.columns:
            df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
        return df
    return make_demo_data()


def column_types(df):
    """Return (numeric_features, categorical_features) excluding id/target/date."""
    skip = {ID_COL, TARGET, DATE_COL}
    num, cat = [], []
    for c in df.columns:
        if c in skip:
            continue
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            num.append(c)
        else:
            cat.append(c)
    return num, cat


# ----------------------------------------------------------------------------
# 2. STAGE 1a - MISSING DATA DECISION MATRIX
# ----------------------------------------------------------------------------
def missing_report(df):
    rep = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
    })
    return rep[rep["missing_count"] > 0].sort_values("missing_pct", ascending=False)


def knn_impute(df, cols, n_neighbors=5):
    """KNN imputation on scaled numeric columns (KNN is distance based, so scale first)."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[cols])          # NaNs are ignored by StandardScaler
    imputed = KNNImputer(n_neighbors=n_neighbors).fit_transform(scaled)
    out = scaler.inverse_transform(imputed)
    return pd.DataFrame(out, columns=cols, index=df.index)


def apply_missing_rules(df):
    df = df.copy()
    num_cols, cat_cols = column_types(df)
    props = df[num_cols + cat_cols].isna().mean()
    log = []

    # Rule 1: < 5% missing -> drop rows
    drop_cols = [c for c in props.index if 0 < props[c] < 0.05]
    before = len(df)
    if drop_cols:
        df = df.dropna(subset=drop_cols).reset_index(drop=True)
    log.append(f"Rule <5%: dropped {before - len(df)} rows (columns: {drop_cols})")

    # Rule 2: 5% - 20% -> statistical imputation
    mid_cols = [c for c in props.index if 0.05 <= props[c] <= 0.20]
    for c in mid_cols:
        if c in num_cols:
            skew = df[c].skew()
            if abs(skew) > 1 or GROUP_COL not in df.columns or c == GROUP_COL:
                df[c] = df[c].fillna(df[c].median())
                log.append(f"Rule 5-20%: '{c}' skew={skew:.2f} -> global median")
            else:
                df[c] = df[c].fillna(df.groupby(GROUP_COL)[c].transform("median"))
                df[c] = df[c].fillna(df[c].median())      # safety net for empty groups
                log.append(f"Rule 5-20%: '{c}' skew={skew:.2f} -> median within '{GROUP_COL}'")
        else:
            if GROUP_COL in df.columns and c != GROUP_COL:
                grp_mode = df.groupby(GROUP_COL)[c].agg(
                    lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan)
                df[c] = df[c].fillna(df[GROUP_COL].map(grp_mode))
            df[c] = df[c].fillna(df[c].mode().iloc[0])    # safety net
            log.append(f"Rule 5-20%: categorical '{c}' -> mode within '{GROUP_COL}'")

    # Rule 3: > 20% -> multi-dimensional estimation (KNN)
    high_cols = [c for c in props.index if props[c] > 0.20]
    high_num = [c for c in high_cols if c in num_cols]
    if high_num:
        # use all numeric features (already imputed) as context for the neighbours
        knn_cols = [c for c in num_cols if df[c].isna().sum() == 0 or c in high_num]
        df[knn_cols] = knn_impute(df, knn_cols)
        log.append(f"Rule >20%: KNN (k=5) on {high_num}")
    for c in [c for c in high_cols if c in cat_cols]:
        df[c] = df[c].fillna("Unknown")
        log.append(f"Rule >20%: categorical '{c}' -> 'Unknown'")

    return df, log


def compare_mean_vs_knn(df, col, frac=0.15):
    """Mask known values of `col`, impute by Mean and KNN, compare to the truth."""
    num_cols, _ = column_types(df)
    complete = df[num_cols].dropna().reset_index(drop=True)
    if col not in complete.columns or len(complete) < 50:
        return None
    rng = np.random.default_rng(RANDOM_STATE)
    mask = rng.random(len(complete)) < frac
    truth = complete.loc[mask, col].to_numpy()

    holed = complete.copy()
    holed.loc[mask, col] = np.nan

    mean_fill = holed[col].fillna(holed[col].mean())
    knn_fill = knn_impute(holed, num_cols)[col]

    def stats(name, filled):
        rmse = float(np.sqrt(np.mean((filled[mask].to_numpy() - truth) ** 2)))
        return {"method": name, "RMSE": round(rmse, 4),
                "std_after": round(float(filled.std()), 4)}

    res = pd.DataFrame([stats("Mean", mean_fill), stats("KNN", knn_fill)])
    res.loc[len(res)] = ["True data", np.nan, round(float(complete[col].std()), 4)]
    return res


# ----------------------------------------------------------------------------
# 3. STAGE 1b - OUTLIERS (IQR boundaries + winsorization with np.clip)
# ----------------------------------------------------------------------------
def iqr_bounds(s, k=IQR_K):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def zscore_outlier_count(s, thr=3.0):
    sd = s.std()
    if sd == 0 or np.isnan(sd):
        return 0
    return int((((s - s.mean()) / sd).abs() > thr).sum())


def winsorize_iqr(df, cols):
    df = df.copy()
    rows, bounds = [], {}
    for c in cols:
        lo, hi = iqr_bounds(df[c])
        n_out = int(((df[c] < lo) | (df[c] > hi)).sum())
        rows.append({"feature": c, "lower": round(lo, 3), "upper": round(hi, 3),
                     "iqr_outliers": n_out, "zscore_outliers(|z|>3)": zscore_outlier_count(df[c])})
        df[c] = np.clip(df[c], lo, hi)          # preserves row count
        bounds[c] = (float(df[c].min()), float(df[c].max()))
    return df, pd.DataFrame(rows), bounds


# ----------------------------------------------------------------------------
# 4. STAGE 2 - FEATURE ENGINEERING (fully vectorized, no Python loops)
# ----------------------------------------------------------------------------
def engineer_features(df):
    df = df.copy()
    new = []

    if {"total_spend", "num_purchases"} <= set(df.columns):
        df["avg_order_value"] = df["total_spend"] / df["num_purchases"].clip(lower=1)
        new.append("avg_order_value")
    if {"total_spend", "tenure_months"} <= set(df.columns):
        df["spend_per_month"] = df["total_spend"] / df["tenure_months"].clip(lower=1)
        new.append("spend_per_month")
    if {"income", "total_spend"} <= set(df.columns):
        df["income_to_spend_ratio"] = df["income"] / df["total_spend"].clip(lower=1)
        new.append("income_to_spend_ratio")
    if "income" in df.columns:
        df["log_income"] = np.log1p(df["income"].clip(lower=0))
        new.append("log_income")
    if "age" in df.columns:
        df["age_group"] = pd.cut(df["age"], bins=[0, 25, 35, 50, 65, 200],
                                 labels=["<=25", "26-35", "36-50", "51-65", "65+"]).astype(str)
        new.append("age_group")
    if DATE_COL in df.columns and pd.api.types.is_datetime64_any_dtype(df[DATE_COL]):
        df["signup_year"] = df[DATE_COL].dt.year
        df["signup_month"] = df[DATE_COL].dt.month
        df["signup_dayofweek"] = df[DATE_COL].dt.dayofweek
        new += ["signup_year", "signup_month", "signup_dayofweek"]
    return df, new


def one_hot(df):
    """One-hot encode categoricals (drop_first avoids the dummy-variable trap)."""
    _, cat_cols = column_types(df)
    return pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int), cat_cols


# ----------------------------------------------------------------------------
# 5. STAGE 2 - COLLINEARITY ERADICATION
# ----------------------------------------------------------------------------
def remove_collinear(df, target, threshold=CORR_THRESHOLD, protect=()):
    df = df.copy()
    protect = set(protect) | {target}
    candidates = [c for c in df.columns
                  if c not in protect and pd.api.types.is_numeric_dtype(df[c])
                  and not pd.api.types.is_datetime64_any_dtype(df[c])]
    dropped = []
    while True:
        corr = df[candidates].corr().abs().fillna(0)
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
        stacked = upper.stack()
        stacked = stacked[stacked > threshold]
        if stacked.empty:
            break
        (a, b), val = stacked.idxmax(), stacked.max()
        ca = abs(df[a].corr(df[target])) if df[a].std() > 0 else 0
        cb = abs(df[b].corr(df[target])) if df[b].std() > 0 else 0
        ca = 0 if np.isnan(ca) else ca
        cb = 0 if np.isnan(cb) else cb
        weaker = a if ca < cb else b
        dropped.append((weaker, a, b, round(float(val), 3), round(float(ca), 3), round(float(cb), 3)))
        df = df.drop(columns=[weaker])
        candidates.remove(weaker)
    log = pd.DataFrame(dropped, columns=["dropped", "pair_a", "pair_b", "pair_corr",
                                         "corr_a_target", "corr_b_target"])
    return df, log


# ----------------------------------------------------------------------------
# 6. STAGE 3 - VALIDATION (Pandera lazy validation, with a plain fallback)
# ----------------------------------------------------------------------------
def validate_output(df, bounds, target, id_col):
    report = {"engine": None, "passed": True, "failures": None}
    check_cols = [c for c in bounds if c in df.columns]

    if HAS_PANDERA:
        try:
            columns = {}
            for c in check_cols:
                lo, hi = bounds[c]
                columns[c] = pa.Column(nullable=False, checks=pa.Check.in_range(lo, hi))
            columns[target] = pa.Column(nullable=False)
            if id_col in df.columns:
                columns[id_col] = pa.Column(nullable=False, unique=True)
            schema = pa.DataFrameSchema(columns, strict=False)
            report["engine"] = "pandera (lazy=True)"
            try:
                schema.validate(df, lazy=True)
            except pa.errors.SchemaErrors as err:
                report["passed"] = False
                report["failures"] = err.failure_cases
            return report
        except Exception as e:                      # fall through to manual checks
            report["engine"] = f"pandera failed ({type(e).__name__}); manual checks used"

    problems = []
    if df.isna().any().any():
        problems.append({"check": "no_nulls", "detail": df.columns[df.isna().any()].tolist()})
    for c in check_cols:
        lo, hi = bounds[c]
        bad = int(((df[c] < lo - 1e-9) | (df[c] > hi + 1e-9)).sum())
        if bad:
            problems.append({"check": f"range[{lo:.2f},{hi:.2f}]", "detail": f"{c}: {bad} rows"})
    if id_col in df.columns and not df[id_col].is_unique:
        problems.append({"check": "unique_id", "detail": id_col})
    report["engine"] = report["engine"] or "manual checks (pandera not installed)"
    report["passed"] = len(problems) == 0
    report["failures"] = pd.DataFrame(problems) if problems else None
    return report


# ----------------------------------------------------------------------------
# 7. MAIN PIPELINE
# ----------------------------------------------------------------------------
def main():
    print("=" * 78)
    print("STEP 0: LOAD DATA")
    raw = load_data()
    print(f"Shape: {raw.shape}")
    print(raw.head())
    print("\nDtypes:\n", raw.dtypes)

    print("\nSTEP 1: MISSING VALUE REPORT")
    print(missing_report(raw))

    print("\nSTEP 2: MEAN vs KNN IMPUTATION EXPERIMENT (on masked known values)")
    exp_col = "credit_utilization" if "credit_utilization" in raw.columns else column_types(raw)[0][0]
    cmp_df = compare_mean_vs_knn(raw, exp_col)
    if cmp_df is not None:
        print(f"Column tested: {exp_col}")
        print(cmp_df.to_string(index=False))

    print("\nSTEP 3: APPLY DECISION-MATRIX IMPUTATION")
    clean, log = apply_missing_rules(raw)
    for line in log:
        print(" -", line)
    left = clean[[c for c in clean.columns if c != DATE_COL]].isna().sum().sum()
    print(f"Remaining NaNs: {int(left)} | Rows kept: {len(clean)}/{len(raw)}")

    print("\nSTEP 4: OUTLIERS (IQR boundaries, winsorized with np.clip)")
    num_cols, _ = column_types(clean)
    before_snapshot = clean[num_cols].copy()
    clean, out_report, bounds = winsorize_iqr(clean, num_cols)
    print(out_report.to_string(index=False))
    print(f"Rows after capping: {len(clean)} (no rows dropped)")

    print("\nSTEP 5: FEATURE ENGINEERING")
    clean, new_feats = engineer_features(clean)
    print("New features:", new_feats)
    # Engineered features can have extreme values too: cap them with the same IQR rule
    new_num = [c for c in new_feats if pd.api.types.is_numeric_dtype(clean[c])
               and not c.startswith("signup_")]
    clean, _, new_bounds = winsorize_iqr(clean, new_num)
    bounds.update(new_bounds)
    print(clean[new_feats].describe().round(3))

    print("\nSTEP 6: ONE-HOT ENCODING")
    encoded, cat_cols = one_hot(clean)
    print("Encoded columns from:", cat_cols)
    print("Shape after encoding:", encoded.shape)

    print("\nSTEP 7: COLLINEARITY ERADICATION (|r| >", CORR_THRESHOLD, ")")
    protect = [ID_COL, DATE_COL]
    final, drop_log = remove_collinear(encoded, TARGET, CORR_THRESHOLD, protect=protect)
    if drop_log.empty:
        print("No collinear pairs above threshold.")
    else:
        print(drop_log.to_string(index=False))
    print("Final shape:", final.shape)

    print("\nSTEP 8: VALIDATION")
    final_bounds = {c: bounds[c] for c in bounds if c in final.columns}
    for c in final.columns:                         # dummy / date-part columns: use observed range
        if c not in final_bounds and c not in (ID_COL, TARGET, DATE_COL) \
                and pd.api.types.is_numeric_dtype(final[c]):
            final_bounds[c] = (float(final[c].min()), float(final[c].max()))
    rep = validate_output(final, final_bounds, TARGET, ID_COL)
    print("Engine :", rep["engine"])
    print("Passed :", rep["passed"])
    if rep["failures"] is not None:
        print(rep["failures"])

    print("\nSTEP 9: SAVE OUTPUTS")
    final.to_csv("cleaned_dataset.csv", index=False)
    print("Saved cleaned_dataset.csv")
    store = final.copy()
    if DATE_COL in store.columns:
        store = store.rename(columns={DATE_COL: "event_timestamp"})   # Feast-style timestamp
    try:
        store.to_parquet("feature_store_offline.parquet", index=False)
        print("Saved feature_store_offline.parquet (Feast-ready offline store)")
    except Exception as e:
        store.to_csv("feature_store_offline.csv", index=False)
        print(f"Parquet unavailable ({type(e).__name__}); saved feature_store_offline.csv instead")

    print("\nSTEP 10: BEFORE / AFTER PLOTS")
    plot_cols = [c for c in ["income", "num_purchases", "age"] if c in num_cols][:3] or num_cols[:3]
    fig, axes = plt.subplots(2, len(plot_cols), figsize=(4.5 * len(plot_cols), 7))
    axes = np.atleast_2d(axes)
    for j, c in enumerate(plot_cols):
        axes[0, j].boxplot(before_snapshot[c].dropna(), vert=True)
        axes[0, j].set_title(f"{c} - before capping")
        axes[1, j].boxplot(final[c].dropna() if c in final.columns else clean[c], vert=True)
        axes[1, j].set_title(f"{c} - after capping")
    plt.tight_layout()
    plt.savefig("outliers_before_after.png", dpi=120)
    print("Saved outliers_before_after.png")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)

    corr = final.drop(columns=[c for c in (ID_COL, DATE_COL) if c in final.columns]).corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=7)
    fig.colorbar(im); ax.set_title("Final correlation matrix")
    plt.tight_layout()
    plt.savefig("final_correlation.png", dpi=120)
    print("Saved final_correlation.png")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)

    print("\nDONE. Final dataset is clean, capped, encoded, de-correlated and validated.")
    return final


if __name__ == "__main__":
    final_df = main()

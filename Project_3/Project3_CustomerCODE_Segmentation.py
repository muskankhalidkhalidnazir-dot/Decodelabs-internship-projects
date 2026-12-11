# # Project 3: Unsupervised Learning (Customer Segmentation)
# **DecodeLabs Industrial Training Kit - Data Science - Batch 2026**
# 
# Pipeline (IPO architecture): **1. Scale -> 2. Compress (PCA) -> 3. Cluster (K-Means) -> 4. Translate (Personas)**
# 
# How to run: click **Runtime -> Run all**. Nothing needs to be uploaded - the notebook builds a 1,000-customer retail dataset with 24 columns. To use your own CSV, set `USE_OWN_CSV = True` in the first code cell.

# ============================================================
# 0. SETUP & CONFIGURATION
# ============================================================
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3D projection)

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

# ---------- settings you can change ----------
RANDOM_STATE   = 42
N_COMPONENTS   = 3            # project requirement: reduce 20+ columns to 2 or 3 dimensions
K_RANGE        = range(2, 11) # candidate cluster counts
K_OVERRIDE     = None         # set e.g. 4 to force a K, otherwise chosen automatically
USE_OWN_CSV    = False        # True -> you will be asked to upload your own CSV
# Column names used for persona naming (change if your CSV uses other names)
AGE_COL, INCOME_COL, SCORE_COL, GENDER_COL = "Age", "Annual_Income_k", "Spending_Score", "Gender"
# ---------------------------------------------

np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams.update({"figure.dpi": 110, "axes.titleweight": "bold", "axes.titlesize": 13})
PALETTE = ["#C8553D", "#E0A526", "#4F6D8F", "#3B8B6E", "#7A5C99", "#8C8C8C", "#D17B9A", "#2E4057", "#9C6B30", "#5BA3A0"]
print("Setup complete.")

# ## 1. Load the data
# The synthetic retail dataset has **24 columns**: demographics, spending behaviour, channel usage and engagement. It is built from four hidden customer groups so the clustering has real structure to discover, and it contains realistic noise and a few missing values.

def make_retail_data(n=1000, seed=RANDOM_STATE):
    """Synthetic retail customers with 24 behavioural columns and 4 hidden groups."""
    rng = np.random.default_rng(seed)
    # (age mean/sd, income k$ mean/sd, spending score mean/sd, P(female))
    groups = [
        dict(age=(41, 7), inc=(88, 11), sc=(17, 8), fem=0.48),   # affluent, low spend
        dict(age=(33, 6), inc=(87, 11), sc=(82, 8), fem=0.54),   # affluent, high spend
        dict(age=(25, 4), inc=(26, 8),  sc=(79, 9), fem=0.60),   # young, low income, high spend
        dict(age=(45, 8), inc=(26, 8),  sc=(21, 9), fem=0.42),   # older, low income, low spend
    ]
    g = rng.choice(len(groups), size=n, p=[0.25, 0.26, 0.24, 0.25])
    age  = np.array([rng.normal(*groups[i]["age"]) for i in g]).clip(18, 70)
    inc  = np.array([rng.normal(*groups[i]["inc"]) for i in g]).clip(10, 140)
    sc   = np.array([rng.normal(*groups[i]["sc"]) for i in g]).clip(1, 100)
    fem  = np.array([rng.random() < groups[i]["fem"] for i in g]).astype(int)

    aff, eng, yth = (inc - 55) / 35, (sc - 50) / 30, (40 - age) / 12   # latent drivers
    nz = lambda s: rng.normal(0, s, n)

    df = pd.DataFrame({
        "Age": age.round(0),
        "Gender": np.where(fem == 1, "Female", "Male"),
        "Annual_Income_k": inc.round(1),
        "Spending_Score": sc.round(0),
        "Online_Orders_per_Month": (3 + 2.2*eng + 1.2*yth + nz(0.8)).clip(0),
        "Store_Visits_per_Month":  (3 + 1.6*eng - 0.4*yth + nz(0.8)).clip(0),
        "Avg_Basket_Value":        (70 + 45*aff + 12*eng + nz(8)).clip(5),
        "Annual_Spend_k":          (6 + 5*aff + 5*eng + nz(1.0)).clip(0.3),
        "Discount_Usage_Rate":     (0.45 - 0.2*aff + 0.12*eng + 0.05*yth + nz(0.05)).clip(0, 1),
        "Loyalty_Points_k":        (4 + 2.5*aff + 2.5*eng + nz(0.7)).clip(0),
        "Days_Since_Last_Purchase":(30 - 14*eng + nz(5)).clip(1),
        "Cart_Abandon_Rate":       (0.45 - 0.12*eng + 0.08*yth + nz(0.05)).clip(0, 1),
        "Return_Rate":             (0.10 + 0.03*aff + 0.03*yth + nz(0.02)).clip(0, 1),
        "Electronics_Spend":       (800 + 450*aff + 200*eng + nz(120)).clip(0),
        "Fashion_Spend":           (600 + 100*aff + 400*eng + 150*yth + nz(110)).clip(0),
        "Home_Spend":              (500 + 350*aff - 50*yth + nz(100)).clip(0),
        "Grocery_Spend":           (900 + 150*aff - 80*yth + nz(120)).clip(0),
        "Beauty_Spend":            (250 + 60*aff + 180*eng + nz(60)).clip(0),
        "Mobile_App_Sessions":     (12 + 8*eng + 5*yth + nz(2.5)).clip(0),
        "Email_Open_Rate":         (0.30 + 0.10*eng - 0.04*yth + nz(0.05)).clip(0, 1),
        "Support_Tickets":         (1.5 - 0.5*eng + 0.3*aff + nz(0.6)).clip(0),
        "Reviews_Written":         (3 + 2.5*eng + nz(1.0)).clip(0),
        "Wishlist_Items":          (8 + 6*eng + 2*yth + nz(2.0)).clip(0),
        "Premium_Member":          (rng.random(n) < (0.45 + 0.30*aff*0.5 + 0.25*eng*0.5).clip(0.03, 0.97)).astype(int),
    })
    # realistic dirty data: a few missing values
    for col in ["Avg_Basket_Value", "Days_Since_Last_Purchase", "Email_Open_Rate"]:
        df.loc[rng.choice(n, size=15, replace=False), col] = np.nan
    return df.round(3)

if USE_OWN_CSV:
    from google.colab import files
    up = files.upload()
    df_raw = pd.read_csv(next(iter(up)))
else:
    df_raw = make_retail_data()

print(f"Shape: {df_raw.shape[0]:,} customers x {df_raw.shape[1]} columns")
display(df_raw.head())

# ## 2. Quick data check and cleaning
# Drops ID-like columns, fills missing values with the median, and turns text columns (such as Gender) into 0/1 so every column is numeric.

df = df_raw.copy()

# drop identifier-style columns if present
id_cols = [c for c in df.columns if c.lower() in ("customerid", "customer_id", "id", "index")]
df = df.drop(columns=id_cols)

print("Missing values per column (only columns with gaps):")
miss = df.isna().sum()
print(miss[miss > 0].to_string() if miss.any() else "none")

# fill gaps: median for numbers, most common value for text
for c in df.columns:
    if pd.api.types.is_numeric_dtype(df[c]):
        df[c] = df[c].fillna(df[c].median())
    else:
        df[c] = df[c].fillna(df[c].mode()[0])

# keep a readable copy, then encode text columns for the model
df_readable = df.copy()
X = pd.get_dummies(df, drop_first=True, dtype=int)
if "Gender_Male" in X.columns:           # make 1 = Female so it reads naturally
    X["Female"] = 1 - X.pop("Gender_Male")

print(f"\nModel matrix: {X.shape[0]:,} rows x {X.shape[1]} numeric features (target: 20+)")

# correlation overview shows why PCA helps (many features move together)
plt.figure(figsize=(10, 8))
sns.heatmap(X.corr(), cmap="vlag", center=0, square=True, cbar_kws={"shrink": 0.7},
            xticklabels=True, yticklabels=True)
plt.title("Feature correlation matrix")
plt.xticks(fontsize=7); plt.yticks(fontsize=7)
plt.tight_layout(); plt.show()

# ## 3. Step 1 - SCALE (standardization)
# K-Means uses Euclidean distance, so a column measured in thousands (income) would drown out a column measured in single digits (purchases per month). `StandardScaler` converts every column to mean 0 and standard deviation 1: `z = (x - mean) / std`.

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

check = pd.DataFrame({"mean": X_scaled.mean(axis=0).round(3), "std": X_scaled.std(axis=0).round(3)},
                     index=X.columns)
print("After scaling every column has mean ~0 and std ~1:")
print(check.describe().loc[["min", "max"]].round(3).to_string())

# ## 4. Step 2 - COMPRESS (PCA)
# First the **95% rule** is checked on all components to see how much information is spread across the 20+ columns. Then PCA is reduced to the **2-3 dimensions** the project requires, and the variance retained is reported.

pca_full = PCA(random_state=RANDOM_STATE).fit(X_scaled)
cum_var = np.cumsum(pca_full.explained_variance_ratio_)
n95 = int(np.argmax(cum_var >= 0.95) + 1)
n_req = N_COMPONENTS

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
comps = np.arange(1, len(cum_var) + 1)
ax[0].plot(comps, cum_var, marker="o", color="#2E4057")
ax[0].axhline(0.95, ls="--", color="#E0A526", label="95% threshold")
ax[0].axvline(n95, ls=":", color="#E0A526")
ax[0].scatter([n95], [cum_var[n95 - 1]], s=120, color="#E0A526", zorder=5, label=f"95% reached at {n95} components")
ax[0].scatter([n_req], [cum_var[n_req - 1]], s=120, color="#C8553D", zorder=5,
              label=f"{n_req} components keep {cum_var[n_req-1]:.1%}")
ax[0].set(title="Cumulative explained variance (the 95% rule)", xlabel="Number of principal components",
          ylabel="Cumulative explained variance", ylim=(0, 1.02))
ax[0].legend(loc="lower right")

ax[1].bar(comps, pca_full.explained_variance_ratio_, color="#4F6D8F")
ax[1].set(title="Variance explained by each component", xlabel="Principal component", ylabel="Explained variance ratio")
plt.tight_layout(); plt.show()

print(f"Original features: {X.shape[1]}")
print(f"Components needed for 95% variance: {n95}")
print(f"Components used for clustering/plots: {n_req} -> keeps {cum_var[n_req-1]:.1%} of the variance")

# final PCA used for clustering
pca = PCA(n_components=N_COMPONENTS, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_scaled)
print("Variance per kept component:", np.round(pca.explained_variance_ratio_, 3))

# which original columns drive each component
loadings = pd.DataFrame(pca.components_.T, index=X.columns,
                        columns=[f"PC{i+1}" for i in range(N_COMPONENTS)])
print("\nTop 5 features driving each component:")
for pc in loadings.columns:
    top = loadings[pc].abs().sort_values(ascending=False).head(5).index.tolist()
    print(f"  {pc}: {', '.join(top)}")

# ## 5. Step 3 - CLUSTER: prove the best K
# K-Means cannot decide how many clusters exist, so two diagnostics are used:
# - **Elbow Method** - where the Within-Cluster Sum of Squares (WCSS) stops dropping sharply.
# - **Silhouette Score** - how well each customer fits its own cluster versus the nearest other one (closer to +1 is better).

def find_elbow(ks, wcss):
    """Point of maximum curvature: the point farthest from the straight line joining the curve's ends."""
    x = np.array(list(ks), float); y = np.array(wcss, float)
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y - y.min()) / (y.max() - y.min())
    return int(x[np.argmax(1 - xn - yn)])

ks, wcss, sil, dbi = [], [], [], []
for k in K_RANGE:
    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X_pca)
    ks.append(k); wcss.append(km.inertia_)
    sil.append(silhouette_score(X_pca, km.labels_))
    dbi.append(davies_bouldin_score(X_pca, km.labels_))

k_elbow = find_elbow(ks, wcss)
k_sil   = ks[int(np.argmax(sil))]
K = K_OVERRIDE if K_OVERRIDE else k_sil

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].plot(ks, wcss, marker="o", color="#2E4057")
ax[0].scatter([k_elbow], [wcss[ks.index(k_elbow)]], s=170, facecolors="none", edgecolors="#C8553D", linewidths=2.5,
              label=f"Elbow at K = {k_elbow}")
ax[0].set(title="Diagnostic 1: Elbow Method", xlabel="Number of clusters (K)", ylabel="WCSS (inertia)")
ax[0].legend()

ax[1].plot(ks, sil, marker="o", color="#3B8B6E")
ax[1].scatter([k_sil], [max(sil)], s=170, facecolors="none", edgecolors="#C8553D", linewidths=2.5,
              label=f"Best silhouette at K = {k_sil} ({max(sil):.3f})")
ax[1].set(title="Diagnostic 2: Silhouette Score", xlabel="Number of clusters (K)", ylabel="Average silhouette score")
ax[1].legend()
plt.tight_layout(); plt.show()

scores = pd.DataFrame({"K": ks, "WCSS": np.round(wcss, 1), "Silhouette": np.round(sil, 4),
                       "Davies-Bouldin (lower=better)": np.round(dbi, 4)}).set_index("K")
display(scores)

print(f"Elbow suggests K = {k_elbow}; Silhouette suggests K = {k_sil}.")
print("Both methods agree." if k_elbow == k_sil else "Methods differ slightly - silhouette is used as the tie-breaker.")
print(f"==> Final number of clusters: K = {K}")

# Final model
kmeans = KMeans(n_clusters=K, n_init=30, random_state=RANDOM_STATE).fit(X_pca)
labels = kmeans.labels_

final_sil = silhouette_score(X_pca, labels)
print(f"Final silhouette score: {final_sil:.3f}  (near +1 = well separated, near 0 = overlapping)")
print(f"Davies-Bouldin index : {davies_bouldin_score(X_pca, labels):.3f}  (lower is better)")
print("\nCluster sizes:")
print(pd.Series(labels).value_counts().sort_index().rename("customers").to_string())

# ## 6. Visualise the clusters in PCA space

cent = kmeans.cluster_centers_
fig = plt.figure(figsize=(15, 6))

# 2D view
ax = fig.add_subplot(1, 2, 1)
for c in range(K):
    m = labels == c
    ax.scatter(X_pca[m, 0], X_pca[m, 1], s=22, alpha=0.65, color=PALETTE[c % len(PALETTE)], label=f"Cluster {c}")
ax.scatter(cent[:, 0], cent[:, 1], marker="X", s=330, c="black", edgecolors="white", linewidths=1.5, label="Centroids", zorder=5)
ax.set(title="Customer clusters in 2D PCA space",
       xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})", ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
ax.legend()

# 3D view
if N_COMPONENTS >= 3:
    ax3 = fig.add_subplot(1, 2, 2, projection="3d")
    for c in range(K):
        m = labels == c
        ax3.scatter(X_pca[m, 0], X_pca[m, 1], X_pca[m, 2], s=14, alpha=0.6, color=PALETTE[c % len(PALETTE)], label=f"Cluster {c}")
    ax3.scatter(cent[:, 0], cent[:, 1], cent[:, 2], marker="X", s=260, c="black", edgecolors="white")
    ax3.set(title="Customer clusters in 3D PCA space", xlabel="PC1", ylabel="PC2", zlabel="PC3")
    ax3.view_init(elev=22, azim=45)
plt.tight_layout(); plt.show()

# ## 7. Step 4 - TRANSLATE: from clusters to business personas
# **Reverse-engineering the centroids.** K-Means ran in abstract PCA space, so the centroid coordinates mean nothing to a marketing team. They are mapped back through the inverse PCA and inverse scaler: `C_original = (C_scaled * sigma) + mu`.

# centroids: PCA space -> scaled space -> original units
centroids_scaled = pca.inverse_transform(kmeans.cluster_centers_)
centroids_orig = pd.DataFrame(scaler.inverse_transform(centroids_scaled), columns=X.columns,
                              index=[f"Cluster {i}" for i in range(K)])

print("Reconstructed centroids (original units) - key columns:")
key_cols = [c for c in [AGE_COL, INCOME_COL, SCORE_COL, "Female"] if c in centroids_orig.columns]
display(centroids_orig[key_cols].round(1))

# Actual per-cluster averages from the real customers (the most accurate description)
data = X.copy()
data["Cluster"] = labels
profile = data.groupby("Cluster").mean(numeric_only=True)
profile["Customers"] = data.groupby("Cluster").size()
profile["Share_%"] = (profile["Customers"] / len(data) * 100).round(1)
if "Female" in profile.columns:
    profile["Female_%"] = (profile["Female"] * 100).round(1)

# ---------- persona naming rules (based on income vs spending score) ----------
ACTIONS = {
    ("high", "low"):  ("The Affluent Conservatives",   "High-touch support, extended warranties, loyalty programs."),
    ("high", "high"): ("The High-Value Trendsetters",   "Exclusive perks, early access, experiential marketing."),
    ("low",  "high"): ("The Budget-Conscious Explorers","Influencer campaigns, flash sales, buy-now-pay-later."),
    ("low",  "low"):  ("The Conservative Minimizers",   "Minimise marketing spend, clear price value, basic utility products."),
}

have_cols = INCOME_COL in profile.columns and SCORE_COL in profile.columns
personas = {}
if have_cols:
    inc_mid, sc_mid = profile[INCOME_COL].median(), profile[SCORE_COL].median()
    used = {}
    for c in profile.index:
        inc_lvl = "high" if profile.loc[c, INCOME_COL] >= inc_mid else "low"
        sc_lvl  = "high" if profile.loc[c, SCORE_COL]  >= sc_mid  else "low"
        name, action = ACTIONS[(inc_lvl, sc_lvl)]
        used[name] = used.get(name, 0) + 1
        if used[name] > 1:                      # avoid duplicate names when K > 4
            name = f"{name} (Group {used[name]})"
        personas[c] = (name, action)
else:
    for c in profile.index:
        personas[c] = (f"Segment {c}", "Review the profile heatmap below to define an action.")

profile["Persona"] = [personas[c][0] for c in profile.index]
profile["Recommended_Action"] = [personas[c][1] for c in profile.index]

show = [c for c in [AGE_COL, INCOME_COL, SCORE_COL, "Female_%", "Customers", "Share_%"] if c in profile.columns]
persona_matrix = profile[["Persona"] + show + ["Recommended_Action"]].round(1)
pd.set_option("display.max_colwidth", 80, "display.width", 200)
print("THE STRATEGIC PERSONA MATRIX")
display(persona_matrix)

# ---------- persona visuals ----------
fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))

# (a) the business view: income vs spending score
if have_cols:
    for c in range(K):
        m = labels == c
        ax[0].scatter(X.loc[m, INCOME_COL], X.loc[m, SCORE_COL], s=22, alpha=0.6, color=PALETTE[c % len(PALETTE)],
                      label=f"C{c}: {personas[c][0]}")
        ax[0].scatter(profile.loc[c, INCOME_COL], profile.loc[c, SCORE_COL], marker="X", s=300, c="black",
                      edgecolors="white", linewidths=1.5, zorder=5)
    ax[0].set(title="Personas in business terms", xlabel="Annual income (k$)", ylabel="Spending score (1-100)")
    ax[0].legend(fontsize=8, loc="best")

# (b) what makes each cluster different (z-scores of cluster averages)
feat = [c for c in X.columns]
z = (profile[feat] - X[feat].mean()) / X[feat].std()
z.index = [f"C{c}: {personas[c][0].replace('The ', '')}" for c in z.index]
sns.heatmap(z.T, cmap="vlag", center=0, annot=False, cbar_kws={"label": "Std. deviations from overall average"}, ax=ax[1])
ax[1].set_title("What defines each persona (feature profile)")
ax[1].tick_params(axis="y", labelsize=7); ax[1].tick_params(axis="x", labelsize=8, rotation=20)
plt.tight_layout(); plt.show()

# plain-English summary
print("\nBUSINESS SUMMARY")
print("=" * 70)
for c in profile.index:
    p = profile.loc[c]
    line = f"Cluster {c} - {p['Persona']}  ({int(p['Customers'])} customers, {p['Share_%']}%)"
    print(line)
    if have_cols:
        print(f"   Age {p[AGE_COL]:.1f} | Income ${p[INCOME_COL]:.1f}k | Spending score {p[SCORE_COL]:.1f} | Female {p.get('Female_%', float('nan')):.1f}%")
    print(f"   Action: {p['Recommended_Action']}\n")

# ## 8. Save and download the results

out = df_readable.copy()
out["Cluster"] = labels
out["Persona"] = out["Cluster"].map(lambda c: personas[c][0])
out[["PC1", "PC2"] + (["PC3"] if N_COMPONENTS >= 3 else [])] = X_pca[:, :min(N_COMPONENTS, 3)]

out.to_csv("customers_with_clusters.csv", index=False)
persona_matrix.to_csv("persona_matrix.csv")
scores.to_csv("k_selection_scores.csv")
print("Saved: customers_with_clusters.csv, persona_matrix.csv, k_selection_scores.csv")

try:
    from google.colab import files
    for f in ["customers_with_clusters.csv", "persona_matrix.csv", "k_selection_scores.csv"]:
        files.download(f)
except Exception:
    print("(Not running in Colab - files are saved in the current folder.)")

# ## 9. Project summary
# - **Scale**: StandardScaler removed the scale bias so every feature has an equal vote in distance calculations.
# - **Compress**: PCA reduced 20+ columns to 3 principal components for clustering and visualisation (the 95% rule result is printed in section 4).
# - **Cluster**: the Elbow Method and Silhouette Score were both computed for K = 2 to 10 and the optimal K was chosen from the evidence.
# - **Translate**: centroids were mapped back to original units and turned into named personas with a recommended marketing action each.
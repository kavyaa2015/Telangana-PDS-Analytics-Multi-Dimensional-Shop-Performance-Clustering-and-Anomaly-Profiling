"""
STEP 3 - Scale, reduce (PCA), cluster (K-Means + DBSCAN), profile and flag anomalies.

Run:  python src/clustering.py      (after features.py)

Outputs (data/processed/):
    shop_results.csv      every shop with its cluster, PCA coordinates and anomaly flags
    cluster_profiles.csv  average of every feature for each K-Means cluster
    k_scores.csv          elbow (inertia) and silhouette score for each K tried
    model_summary.json    key numbers (chosen K, silhouette, DBSCAN noise %, purity ...)
"""

import json

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from data_prep import PROCESSED_DIR

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Features used for clustering - and WHY each one was chosen
# ---------------------------------------------------------------------------
MODEL_FEATURES = {
    "avg_monthly_trans": "Shop size - how busy the shop is",
    "total_cards": "Entitlement - how many ration cards the shop serves",
    "utilization_ratio": "Transactions / cards - do cardholders actually collect?",
    "portability_ratio": "Share of non-local (One Nation One Ration Card) customers",
    "rice_per_trans": "Rice intensity - kg of rice per transaction",
    "wheat_share": "Commodity mix - wheat as a share of rice + wheat",
    "trans_volatility": "Stability - how much monthly transactions fluctuate",
    "trans_growth_pct": "Trend - growth between the first and last full year",
    "months_active": "Consistency - months the shop reported data",
    "aay_share": "Share of AAY (poorest household) cards",
}
FEATURE_NAMES = list(MODEL_FEATURES)

# These features are very right-skewed (a few huge shops), so we take log1p first.
LOG_FEATURES = ["avg_monthly_trans", "total_cards"]

# Districts of the Hyderabad metropolitan region are used as a simple URBAN proxy
# (the dataset has no official urban/rural label).
URBAN_DISTRICTS = ["Hyderabad", "Medchal", "Ranga Reddy"]


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def prepare_features(shops):
    """Fill gaps, reduce skew, clip extremes and scale. Returns a scaled DataFrame."""
    X = shops[FEATURE_NAMES].copy()
    X = X.fillna(X.median())                              # 1. fill missing values
    X[LOG_FEATURES] = np.log1p(X[LOG_FEATURES])           # 2. reduce skew
    X = X.clip(X.quantile(0.01), X.quantile(0.99), axis=1)  # 3. limit extreme values
    scaled = StandardScaler().fit_transform(X)            # 4. mean 0, std 1 (required for K-Means / DBSCAN)
    return pd.DataFrame(scaled, columns=FEATURE_NAMES, index=shops.index)


# ---------------------------------------------------------------------------
# K-Means
# ---------------------------------------------------------------------------
def score_k_values(X, k_values=range(2, 9)):
    """Try several K values and record inertia (elbow) and silhouette score."""
    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        silhouette = silhouette_score(X, model.labels_, sample_size=8000, random_state=RANDOM_STATE)
        rows.append({"k": k, "inertia": model.inertia_, "silhouette": silhouette})
    return pd.DataFrame(rows)


def choose_k(k_scores, allowed=(4, 5)):
    """The project asks for 4-5 personas: pick the allowed K with the best silhouette."""
    candidates = k_scores[k_scores.k.isin(allowed)]
    return int(candidates.loc[candidates.silhouette.idxmax(), "k"])


# ---------------------------------------------------------------------------
# DBSCAN
# ---------------------------------------------------------------------------
def k_distances(X, min_samples):
    """Distance from each shop to its k-th nearest neighbour (used to pick eps)."""
    distances, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
    return np.sort(distances[:, -1])


def run_dbscan(X, min_samples=10, noise_target=0.05):
    """eps is set so that about 5% of shops (the most unusual ones) become noise."""
    eps = float(np.quantile(k_distances(X, min_samples), 1 - noise_target))
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    return labels, eps


# ---------------------------------------------------------------------------
# Profiling, naming, purity, anomalies
# ---------------------------------------------------------------------------
def profile_clusters(shops):
    """Average of each feature (original units) per K-Means cluster."""
    profile = shops.groupby("kmeans_cluster")[FEATURE_NAMES].mean()
    profile.insert(0, "shop_count", shops.groupby("kmeans_cluster").size())
    profile.insert(1, "shop_pct", profile.shop_count / len(shops) * 100)
    profile["urban_pct"] = shops.groupby("kmeans_cluster")["is_urban"].mean() * 100
    return profile.reset_index()


def name_clusters(profile):
    """Give each cluster a readable name using simple rules on its averages."""
    overall = profile[FEATURE_NAMES].mul(profile.shop_count, axis=0).sum() / profile.shop_count.sum()
    names = {}
    for _, row in profile.iterrows():
        cluster = int(row.kmeans_cluster)
        if row.months_active < 20:
            label = "Irregular / Short-History Shops"      # reported for only part of the period
        elif row.portability_ratio > overall.portability_ratio * 1.6 and row.urban_pct > 50:
            label = "Urban Portability Hubs"               # lots of non-local customers, city shops
        elif row.portability_ratio > overall.portability_ratio * 1.6:
            label = "Portability Hubs"
        elif row.avg_monthly_trans > overall.avg_monthly_trans * 1.3:
            label = "High-Volume Shops"
        elif row.avg_monthly_trans < overall.avg_monthly_trans * 0.75:
            label = "Low-Volume Shops"
        else:
            label = "Typical Shops"
        names[cluster] = label
    # If two clusters got the same label, add the cluster number to keep them apart
    counts = pd.Series(names).value_counts()
    return {c: (f"{n} (C{c})" if counts[n] > 1 else n) for c, n in names.items()}


def cluster_purity(labels, groups):
    """Purity = share of shops that belong to the majority group of their cluster."""
    table = pd.crosstab(labels, groups)
    return float(table.max(axis=1).sum() / table.values.sum())


def flag_anomalies(shops):
    """A shop is flagged if DBSCAN calls it noise OR its utilization is far from its cluster peers."""
    peers = shops.groupby("kmeans_cluster")["utilization_ratio"]
    shops["ratio_zscore"] = (shops.utilization_ratio - peers.transform("mean")) / peers.transform("std")
    noise = shops.dbscan_label == -1
    ratio_outlier = shops.ratio_zscore.abs() > 3
    shops["anomaly_flag"] = noise | ratio_outlier
    shops["anomaly_reason"] = np.select(
        [noise & ratio_outlier, noise, ratio_outlier],
        ["DBSCAN noise + utilization outlier", "DBSCAN noise", "Utilization outlier"],
        default="",
    )
    return shops


def run_all(shops):
    """Run the whole modelling pipeline. Returns (results, profile, k_scores, summary)."""
    shops = shops.copy()
    X = prepare_features(shops)

    # PCA (2 components, for plotting)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    shops[["pca_1", "pca_2"]] = pca.fit_transform(X)

    # K-Means
    k_scores = score_k_values(X)
    best_k = choose_k(k_scores)
    shops["kmeans_cluster"] = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE).fit_predict(X)

    # DBSCAN
    shops["dbscan_label"], eps = run_dbscan(X)

    # Urban proxy, profiling, purity, anomalies
    shops["is_urban"] = shops.distName.isin(URBAN_DISTRICTS)
    shops["zone"] = np.where(shops.is_urban, "Urban (Hyderabad region)", "Rural / other")
    profile = profile_clusters(shops)
    names = name_clusters(profile)
    profile.insert(1, "cluster_name", profile.kmeans_cluster.map(names))
    shops["cluster_name"] = shops.kmeans_cluster.map(names)
    shops = flag_anomalies(shops)

    summary = {
        "n_shops": int(len(shops)),
        "n_features": len(FEATURE_NAMES),
        "pca_variance_explained_pct": [round(v * 100, 1) for v in pca.explained_variance_ratio_],
        "chosen_k": best_k,
        "silhouette_at_chosen_k": round(float(k_scores.loc[k_scores.k == best_k, "silhouette"].iloc[0]), 3),
        "dbscan_eps": round(eps, 3),
        "dbscan_min_samples": 10,
        "dbscan_clusters": int(shops.dbscan_label.max() + 1),
        "dbscan_noise_shops": int((shops.dbscan_label == -1).sum()),
        "dbscan_noise_pct": round(float((shops.dbscan_label == -1).mean() * 100), 1),
        "urban_districts_used_as_proxy": URBAN_DISTRICTS,
        "urban_shop_pct": round(float(shops.is_urban.mean() * 100), 1),
        "cluster_purity_urban_rural": round(cluster_purity(shops.kmeans_cluster, shops.is_urban), 3),
        "purity_baseline_majority_class": round(float(max(shops.is_urban.mean(), 1 - shops.is_urban.mean())), 3),
        "anomaly_shops": int(shops.anomaly_flag.sum()),
    }
    return shops, profile, k_scores, summary


def main():
    shops = pd.read_csv(PROCESSED_DIR / "shop_features.csv")
    results, profile, k_scores, summary = run_all(shops)

    results.to_csv(PROCESSED_DIR / "shop_results.csv", index=False)
    profile.to_csv(PROCESSED_DIR / "cluster_profiles.csv", index=False)
    k_scores.to_csv(PROCESSED_DIR / "k_scores.csv", index=False)
    (PROCESSED_DIR / "model_summary.json").write_text(json.dumps(summary, indent=2))

    print(k_scores.round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))
    pd.set_option("display.width", 250)
    print(profile.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

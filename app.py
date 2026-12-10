"""
Telangana PDS Analytics - Streamlit dashboard

Run:  streamlit run app.py

The dashboard only reads the small files in data/processed/ (created by the pipeline in src/),
so it starts fast and needs no raw data.

Tabs:  1. Overview   2. Map   3. Shop Search   4. Clusters & Anomalies
Sidebar filters:  District, Year
"""

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

DATA_DIR = Path(__file__).parent / "data" / "processed"
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Readable names for the model features
FEATURE_LABELS = {
    "avg_monthly_trans": "Avg monthly transactions",
    "total_cards": "Ration cards served",
    "utilization_ratio": "Utilization (transactions / cards)",
    "portability_ratio": "Portability share (non-local)",
    "rice_per_trans": "Rice per transaction (kg)",
    "wheat_share": "Wheat share",
    "trans_volatility": "Volatility",
    "trans_growth_pct": "Growth first to last full year (%)",
    "months_active": "Months active",
    "aay_share": "AAY card share",
}
# Features compared against the cluster average in the Shop Search chart
COMPARE_FEATURES = ["avg_monthly_trans", "total_cards", "utilization_ratio",
                    "portability_ratio", "rice_per_trans", "trans_volatility", "aay_share"]

st.set_page_config(page_title="Telangana PDS Analytics", page_icon="🌾", layout="wide")


# ---------------------------------------------------------------------------
# Load data (cached, so it is only read once)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    return {
        "shops": pd.read_csv(DATA_DIR / "shop_results.csv"),
        "monthly": pd.read_csv(DATA_DIR / "monthly_summary.csv"),
        "shop_year": pd.read_csv(DATA_DIR / "shop_year_summary.csv"),
        "profile": pd.read_csv(DATA_DIR / "cluster_profiles.csv"),
        "k_scores": pd.read_csv(DATA_DIR / "k_scores.csv"),
        "summary": json.loads((DATA_DIR / "model_summary.json").read_text()),
    }


try:
    data = load_data()
except FileNotFoundError:
    st.error("Processed data not found. Run these first:  "
             "`python src/data_prep.py`, `python src/features.py`, `python src/clustering.py`")
    st.stop()

shops, monthly, shop_year = data["shops"], data["monthly"], data["shop_year"]
profile, k_scores, summary = data["profile"], data["k_scores"], data["summary"]

# One fixed colour per cluster, so colours are the same in every chart
cluster_names = profile.sort_values("kmeans_cluster").cluster_name.tolist()
CLUSTER_COLORS = dict(zip(cluster_names, px.colors.qualitative.Safe))


# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------
st.sidebar.title("🌾 Filters")
selected_districts = st.sidebar.multiselect(
    "District", sorted(shops.distName.unique()), placeholder="All districts")
years = sorted(monthly.year.unique())
selected_year = st.sidebar.selectbox("Year", ["All years"] + years)
st.sidebar.caption(
    "The year filter applies to transaction numbers. "
    "Shop clusters are built from all months (Jan 2023 - May 2025).")

# Apply the filters
shops_f = shops[shops.distName.isin(selected_districts)] if selected_districts else shops
monthly_f = monthly[monthly.distName.isin(selected_districts)] if selected_districts else monthly
if selected_year != "All years":
    monthly_f = monthly_f[monthly_f.year == selected_year]

st.title("Telangana PDS: Fair Price Shop Performance")
st.caption(f"Showing {len(shops_f):,} shops | "
           f"{', '.join(selected_districts) if selected_districts else 'all districts'} | {selected_year}")

tab_overview, tab_map, tab_search, tab_clusters = st.tabs(
    ["📊 Overview", "🗺️ Map", "🔎 Shop Search", "🧩 Clusters & Anomalies"])


# ---------------------------------------------------------------------------
# Tab 1 - Overview
# ---------------------------------------------------------------------------
with tab_overview:
    total_trans = monthly_f.transactions.sum()
    other_trans = monthly_f.other_shop_trans.sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Shops", f"{len(shops_f):,}")
    c2.metric("Transactions", f"{total_trans / 1e6:,.1f} M")
    c3.metric("Portability share", f"{other_trans / total_trans * 100:.1f}%" if total_trans else "-")
    c4.metric("Flagged shops", f"{int(shops_f.anomaly_flag.sum()):,}")

    # Monthly trend
    trend = monthly_f.groupby(["year", "month"], as_index=False)[["transactions", "other_shop_trans"]].sum()
    trend["period"] = pd.to_datetime(dict(year=trend.year, month=trend.month, day=1))
    trend["portability_pct"] = trend.other_shop_trans / trend.transactions * 100

    left, right = st.columns(2)
    left.plotly_chart(px.line(trend, x="period", y="transactions", markers=True,
                              title="Transactions per month", labels={"period": "", "transactions": "Transactions"}))
    right.plotly_chart(px.line(trend, x="period", y="portability_pct", markers=True,
                               title="Portability (other-shop) share of transactions, %",
                               labels={"period": "", "portability_pct": "%"}))

    left, right = st.columns(2)
    mix = shops_f.cluster_name.value_counts().rename_axis("Cluster").reset_index(name="Shops")
    left.plotly_chart(px.bar(mix, x="Shops", y="Cluster", orientation="h", color="Cluster",
                             color_discrete_map=CLUSTER_COLORS, title="Shops per cluster").update_layout(showlegend=False))
    top = (monthly_f.groupby("distName").transactions.sum().nlargest(10)
           .rename_axis("District").reset_index().sort_values("transactions"))
    right.plotly_chart(px.bar(top, x="transactions", y="District", orientation="h",
                              title="Top 10 districts by transactions", labels={"transactions": "Transactions"}))


# ---------------------------------------------------------------------------
# Tab 2 - Map
# ---------------------------------------------------------------------------
with tab_map:
    view = st.radio("View", ["Shops by cluster", "Hotspots of one cluster"], horizontal=True)
    mapped = shops_f.dropna(subset=["latitude", "longitude"])
    zoom = 7.5 if selected_districts else 6.2
    center = {"lat": mapped.latitude.mean(), "lon": mapped.longitude.mean()}

    if view == "Shops by cluster":
        fig = px.scatter_map(
            mapped, lat="latitude", lon="longitude", color="cluster_name",
            color_discrete_map=CLUSTER_COLORS, hover_name="shopNo",
            hover_data={"distName": True, "utilization_ratio": ":.2f", "latitude": False, "longitude": False},
            zoom=zoom, center=center, height=620, map_style="carto-positron",
            labels={"cluster_name": "Cluster"})
        fig.update_traces(marker={"size": 6})
    else:
        options = cluster_names + ["Flagged anomalies"]
        choice = st.selectbox("Show hotspots for", options)
        subset = mapped[mapped.anomaly_flag] if choice == "Flagged anomalies" else mapped[mapped.cluster_name == choice]
        fig = px.density_map(subset, lat="latitude", lon="longitude", radius=12, zoom=zoom,
                             center=center, height=620, map_style="carto-positron")
        st.caption(f"{len(subset):,} shops. Brighter areas = more shops of this type close together.")

    st.plotly_chart(fig)
    st.caption(f"{len(shops_f) - len(mapped):,} shops have no coordinates in the source data and are not shown.")


# ---------------------------------------------------------------------------
# Tab 3 - Shop Search
# ---------------------------------------------------------------------------
with tab_search:
    st.subheader("Compare a shop with its cluster average")
    example = int(shops.shopNo.iloc[0])
    flagged_example = int(shops[shops.anomaly_flag].shopNo.iloc[0])
    text = st.text_input("Shop number", placeholder=f"e.g. {example}  (flagged example: {flagged_example})")

    if text.strip():
        if not text.strip().isdigit():
            st.warning("Please enter digits only, for example " + str(example))
        else:
            found = shops[shops.shopNo == int(text.strip())]
            if found.empty:
                st.warning("Shop number not found.")
            else:
                shop = found.iloc[0]
                peers = profile[profile.cluster_name == shop.cluster_name].iloc[0]

                st.markdown(f"### Shop {int(shop.shopNo)} - {shop.officeName}, {shop.distName}")
                c1, c2, c3 = st.columns(3)
                c1.metric("Cluster", shop.cluster_name)
                c2.metric("Zone (proxy)", shop.zone)
                c3.metric("Anomaly check", "Flagged" if shop.anomaly_flag else "Normal")
                if shop.anomaly_flag:
                    st.warning(f"Reason: {shop.anomaly_reason} (utilization z-score vs cluster peers: {shop.ratio_zscore:.1f})")

                # Table: this shop vs cluster average
                table = pd.DataFrame({
                    "Feature": [FEATURE_LABELS[f] for f in FEATURE_LABELS],
                    "This shop": [shop[f] for f in FEATURE_LABELS],
                    "Cluster average": [peers[f] for f in FEATURE_LABELS],
                }).round(3)

                # Chart: shop as % of cluster average (100% = same as peers)
                pct = pd.DataFrame({
                    "Feature": [FEATURE_LABELS[f] for f in COMPARE_FEATURES],
                    "Shop as % of cluster average": [shop[f] / peers[f] * 100 for f in COMPARE_FEATURES],
                })
                left, right = st.columns([3, 2])
                bar = px.bar(pct, x="Shop as % of cluster average", y="Feature", orientation="h",
                             title="100% = same as the cluster average")
                bar.add_vline(x=100, line_dash="dash", line_color="grey")
                left.plotly_chart(bar)
                right.dataframe(table, hide_index=True)

                # Yearly transactions
                yearly = shop_year[(shop_year.shopNo == shop.shopNo) & (shop_year.distCode == shop.distCode)]
                st.plotly_chart(px.bar(yearly, x="year", y=["transactions", "other_shop_trans"], barmode="group",
                                       title="Transactions by year (2025 = Jan-May only)",
                                       labels={"value": "Transactions", "year": "Year", "variable": ""}))


# ---------------------------------------------------------------------------
# Tab 4 - Clusters & Anomalies
# ---------------------------------------------------------------------------
with tab_clusters:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("K-Means clusters", summary["chosen_k"])
    c2.metric("Silhouette score", summary["silhouette_at_chosen_k"])
    c3.metric("Purity vs urban/rural", summary["cluster_purity_urban_rural"],
              help=f"Baseline (always guess the majority group) = {summary['purity_baseline_majority_class']}. "
                   "Urban = Hyderabad, Medchal, Ranga Reddy (proxy).")
    c4.metric("DBSCAN noise shops", f"{summary['dbscan_noise_pct']}%")

    st.subheader("Cluster profiles (average of each feature)")
    show = profile.rename(columns={**FEATURE_LABELS, "cluster_name": "Cluster", "shop_count": "Shops",
                                   "shop_pct": "Shops %", "urban_pct": "Urban %"})
    columns = ["Cluster", "Shops", "Shops %", "Avg monthly transactions", "Ration cards served",
               "Utilization (transactions / cards)", "Portability share (non-local)",
               "Wheat share", "Volatility", "Months active", "Urban %"]
    st.dataframe(show[columns].round(2), hide_index=True)

    st.subheader("Shops in PCA space")
    sample = shops_f.sample(min(len(shops_f), 8000), random_state=1)  # sample keeps the chart fast
    st.plotly_chart(px.scatter(sample, x="pca_1", y="pca_2", color="cluster_name",
                               color_discrete_map=CLUSTER_COLORS, opacity=0.5, render_mode="webgl",
                               hover_name="shopNo", labels={"cluster_name": "Cluster"}))
    st.caption(f"PCA axes explain {summary['pca_variance_explained_pct'][0]}% and "
               f"{summary['pca_variance_explained_pct'][1]}% of the variance. Random sample of up to 8,000 shops.")

    with st.expander("How was the number of clusters chosen?"):
        left, right = st.columns(2)
        left.plotly_chart(px.line(k_scores, x="k", y="inertia", markers=True, title="Elbow curve"))
        right.plotly_chart(px.line(k_scores, x="k", y="silhouette", markers=True, title="Silhouette score"))
        st.caption("The project asks for 4-5 personas, so the better of K = 4 and K = 5 is used.")

    st.subheader("Flagged shops")
    st.caption("Flagged = DBSCAN noise OR utilization more than 3 standard deviations from the shop's cluster peers. "
               "A flag is a reason to look, not proof of fraud. High utilization often just means many non-local "
               "(portability) customers; very LOW utilization is the stronger lead for ghost cards.")
    flagged = shops_f[shops_f.anomaly_flag].copy()
    flagged = flagged.reindex(flagged.ratio_zscore.abs().sort_values(ascending=False).index)
    flag_columns = ["shopNo", "distName", "officeName", "cluster_name", "avg_monthly_trans", "total_cards",
                    "utilization_ratio", "ratio_zscore", "anomaly_reason"]
    st.dataframe(flagged[flag_columns].round(2), hide_index=True)
    st.download_button("Download flagged shops (CSV)", flagged[flag_columns].to_csv(index=False),
                       file_name="flagged_shops.csv", mime="text/csv")

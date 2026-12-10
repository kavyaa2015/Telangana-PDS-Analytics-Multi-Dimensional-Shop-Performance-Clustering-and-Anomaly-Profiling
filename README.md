# Telangana PDS Analytics
**Multi-Dimensional Shop Performance Clustering and Anomaly Profiling**

Groups ~17,500 Fair Price Shops (FPS) in Telangana into behaviour "personas" and flags shops with unusual patterns, using 29 months of transaction, card-status and location data (Jan 2023 - May 2025). Includes an interactive Streamlit dashboard.

## Project structure

```
telangana-pds-analytics/
├── app.py                     # Streamlit dashboard
├── requirements.txt
├── README.md
├── src/
│   ├── data_prep.py           # Step 1: load the raw CSVs and join them
│   ├── features.py            # Step 2: build one row of features per shop
│   └── clustering.py          # Step 3: scale, PCA, K-Means, DBSCAN, profiles, anomalies
├── notebooks/
│   └── pds_analysis.ipynb     # EDA + modelling, with explanations and outputs
├── data/
│   ├── raw/                   # downloaded CSVs (not pushed to GitHub - too large)
│   └── processed/             # results used by the dashboard
├── reports/
│   ├── final_report.pdf       # cluster insights and recommendations
│   └── figures/               # charts saved by the notebook
└── tests/
    └── test_pipeline.py       # small tests for the core logic
```

## How to run

```bash
pip install -r requirements.txt

# 1. Prepare data (about 10 seconds) - needs the CSVs in data/raw/
python src/data_prep.py
python src/features.py
python src/clustering.py

# 2. Open the dashboard
streamlit run app.py

# Optional: notebook and tests
jupyter notebook notebooks/pds_analysis.ipynb
pip install pytest && python -m pytest tests
```

The dashboard only needs the files already in `data/processed/`, so `streamlit run app.py` works straight after cloning without the raw data.

### Raw data
Download the monthly CSV files from the Telangana Open Data Portal and place them like this:

```
data/raw/FPS Transactions/shop-wise-trans-details_<month>_<year>.csv
data/raw/FPS Card Status/fpshop-card-status_<month>_<year>.csv
data/raw/FPS Locations/shop-status-details_6_2025.csv
```

## How it works

| Step | File | What happens |
|---|---|---|
| 1 | `src/data_prep.py` | Reads all CSVs, joins transactions + card status (shop, district, year, month), adds shop locations |
| 2 | `src/features.py` | One row per shop: utilization ratio, portability ratio, rice/wheat intensity, volatility, growth, etc. |
| 3 | `src/clustering.py` | Log + clip + `StandardScaler` -> PCA -> K-Means (K chosen with elbow and silhouette) -> DBSCAN -> cluster profiles -> anomaly flags |
| 4 | `app.py` | Dashboard that reads the saved results |

**Features used for clustering (10):** average monthly transactions, ration cards served, utilization ratio, portability ratio, rice per transaction, wheat share, volatility, growth, months active, AAY card share. The reason for each is listed in `MODEL_FEATURES` in `src/clustering.py`.

## Results

| Item | Result |
|---|---|
| Shops analysed | 17,491 in 33 districts |
| K-Means | K = 4 (silhouette 0.209; K = 5 scored 0.202) |
| Personas | Typical Shops (56%), Low-Volume Shops (35%), Urban Portability Hubs (7%), Irregular / Short-History Shops (2%) |
| DBSCAN | 5 dense groups, 396 noise shops (2.3%) |
| Purity vs urban/rural proxy | 0.944 (baseline 0.872) |
| Flagged shops | 588 (3.4%) |
| Portability share of transactions | 34.4% (2023) -> 36.0% (2024) -> 37.5% (Jan-May 2025) |

## Dashboard

- **Sidebar:** District and Year filters.
- **Overview:** key numbers, monthly trends, shops per cluster, top districts.
- **Map:** shops coloured by cluster, or a hotspot view of one cluster.
- **Shop Search:** enter a shop number to compare it with its cluster average.
- **Clusters & Anomalies:** cluster profiles, PCA plot, K selection charts and a downloadable list of flagged shops.

## Design notes and limitations

- **Anomaly flag** = DBSCAN noise **or** utilization more than 3 standard deviations from the shop's cluster peers. A flag is a reason to look, not proof of fraud. High utilization is often explained by portability traffic; very low utilization is the stronger lead for ghost cards.
- **Urban/rural** is a proxy (Hyderabad, Medchal, Ranga Reddy = urban) because the data has no official label.
- **K = 4** is used because the project asks for 4-5 personas. K = 2 has a higher silhouette but is too coarse. Silhouette is modest, so clusters overlap.
- `rice_to_wheat_ratio` is computed in `shop_features.csv` but not used for clustering, because only about 9% of shops distribute wheat.
- The year filter changes transaction figures; clusters are built from all months.
- The map uses Plotly (fast for 17,000 points and needs no extra package).

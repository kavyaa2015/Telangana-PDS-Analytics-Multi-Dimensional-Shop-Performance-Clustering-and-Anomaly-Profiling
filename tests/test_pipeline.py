"""Small tests for the core logic.  Run:  python -m pytest tests"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import clustering as cl  # noqa: E402
import features as ft  # noqa: E402


def make_monthly():
    """Tiny monthly table: 2 shops x 24 months (2023 and 2024)."""
    rows = []
    for shop, trans, cards, other in [(1, 100, 200, 20), (2, 300, 400, 150)]:
        for year in (2023, 2024):
            for month in range(1, 13):
                rows.append(dict(
                    shopNo=shop, distCode=500, distName="Test", officeName="Office",
                    latitude=17.0, longitude=78.0, year=year, month=month,
                    noOfTrans=trans * (1.1 if year == 2024 else 1.0), totalRcs=cards,
                    rcNfsaAay=10, rcStateAay=0, otherShopTransCnt=other,
                    riceAfsc=100, riceFsc=900, riceAap=0, wheat=0))
    return pd.DataFrame(rows)


def test_shop_features_ratios():
    shops = ft.build_shop_features(make_monthly()).set_index("shopNo")
    assert len(shops) == 2
    assert np.isclose(shops.loc[1, "utilization_ratio"], 105 / 200)       # avg trans / cards
    assert np.isclose(shops.loc[1, "portability_ratio"], 20 / 105)        # other / total
    assert np.isclose(shops.loc[1, "trans_growth_pct"], 10.0)             # 2024 is 10% above 2023
    assert shops.loc[1, "wheat_share"] == 0


def test_prepare_features_is_scaled_and_has_no_missing_values():
    shops = ft.build_shop_features(make_monthly())
    big = pd.concat([shops] * 20, ignore_index=True)       # more rows so scaling is meaningful
    big.loc[0, "rice_per_trans"] = np.nan                  # a gap should be filled, not crash
    X = cl.prepare_features(big)
    assert not X.isna().any().any()
    assert np.allclose(X.mean(), 0, atol=1e-6)


def test_cluster_purity():
    labels = pd.Series([0, 0, 1, 1])
    assert cl.cluster_purity(labels, pd.Series([True, True, False, False])) == 1.0
    assert cl.cluster_purity(labels, pd.Series([True, False, True, False])) == 0.5


def test_flag_anomalies():
    values = [0.8] * 50 + [0.82] * 50 + [3.0]               # one extreme shop in a single cluster
    shops = pd.DataFrame({"kmeans_cluster": 0, "utilization_ratio": values, "dbscan_label": 0})
    flagged = cl.flag_anomalies(shops)
    assert flagged.anomaly_flag.sum() == 1
    assert flagged.anomaly_flag.iloc[-1]

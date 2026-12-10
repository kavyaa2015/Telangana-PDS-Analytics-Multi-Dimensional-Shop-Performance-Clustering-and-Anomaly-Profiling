"""
STEP 2 - Turn the monthly table into ONE ROW PER SHOP (the features used for clustering).

Run:  python src/features.py        (after data_prep.py)

Outputs (data/processed/):
    shop_features.csv      one row per shop with all engineered features
    monthly_summary.csv    district x month totals   (used by the dashboard trend charts)
    shop_year_summary.csv  shop x year totals        (used by the dashboard year filter)
"""

import pandas as pd

from data_prep import MONTHLY_FILE, PROCESSED_DIR, SHOP_KEY


def add_basic_columns(monthly):
    """Add a few helper columns to the monthly table."""
    monthly = monthly.copy()
    monthly["rice_total"] = monthly["riceAfsc"] + monthly["riceFsc"] + monthly["riceAap"]
    monthly["aay_cards"] = monthly["rcNfsaAay"] + monthly["rcStateAay"]  # poorest-household cards
    monthly["period"] = pd.to_datetime(dict(year=monthly.year, month=monthly.month, day=1))
    return monthly


def yearly_growth(monthly):
    """% change in average monthly transactions between the first and last FULL calendar year."""
    months_per_year = monthly.groupby("year")["month"].nunique()
    full_years = [year for year, n in months_per_year.items() if n == 12]
    first_year, last_year = full_years[0], full_years[-1]
    yearly = monthly.groupby(SHOP_KEY + ["year"])["noOfTrans"].mean().unstack("year")
    growth = (yearly[last_year] / yearly[first_year] - 1) * 100
    return growth.rename("trans_growth_pct").reset_index()


def build_shop_features(monthly):
    """Create the shop-level feature table."""
    monthly = add_basic_columns(monthly)

    # 1. Basic totals and averages per shop
    shops = monthly.groupby(SHOP_KEY).agg(
        distName=("distName", "first"),
        officeName=("officeName", "first"),
        latitude=("latitude", "first"),
        longitude=("longitude", "first"),
        months_active=("month", "size"),                 # how many months the shop reported
        total_trans=("noOfTrans", "sum"),
        avg_monthly_trans=("noOfTrans", "mean"),
        trans_std=("noOfTrans", "std"),                  # std of monthly transactions
        total_cards=("totalRcs", "mean"),                # entitlement: ration cards served
        aay_cards=("aay_cards", "mean"),
        other_shop_trans=("otherShopTransCnt", "sum"),   # portability transactions
        rice_total=("rice_total", "sum"),
        wheat_total=("wheat", "sum"),
    ).reset_index()

    # 2. Ratio features
    shops["utilization_ratio"] = shops.avg_monthly_trans / shops.total_cards          # Transactions / Cards
    shops["portability_ratio"] = shops.other_shop_trans / shops.total_trans           # share of non-local traffic
    shops["trans_volatility"] = shops.trans_std / shops.avg_monthly_trans             # std relative to size
    shops["rice_per_trans"] = shops.rice_total / shops.total_trans                    # kg of rice per transaction
    shops["wheat_share"] = shops.wheat_total / (shops.rice_total + shops.wheat_total) # 0 = rice only
    shops["rice_to_wheat_ratio"] = shops.rice_total / shops.wheat_total.where(shops.wheat_total > 0)
    shops["aay_share"] = shops.aay_cards / shops.total_cards                          # share of AAY cards

    # 3. Growth feature
    shops = shops.merge(yearly_growth(monthly), on=SHOP_KEY, how="left")

    # Division by zero can create infinite values -> turn them into missing values
    shops = shops.replace([float("inf"), float("-inf")], float("nan"))
    return shops


def build_dashboard_summaries(monthly):
    """Small summary tables so the dashboard never has to load the big monthly file."""
    monthly = add_basic_columns(monthly)
    monthly["shops_reporting"] = 1

    by_district_month = monthly.groupby(["distName", "year", "month"], as_index=False).agg(
        transactions=("noOfTrans", "sum"),
        other_shop_trans=("otherShopTransCnt", "sum"),
        rice_kg=("rice_total", "sum"),
        wheat_kg=("wheat", "sum"),
        shops_reporting=("shops_reporting", "sum"),
    )

    by_shop_year = monthly.groupby(SHOP_KEY + ["year"], as_index=False).agg(
        transactions=("noOfTrans", "sum"),
        other_shop_trans=("otherShopTransCnt", "sum"),
    )
    return by_district_month, by_shop_year


def main():
    monthly = pd.read_csv(MONTHLY_FILE)
    shops = build_shop_features(monthly)
    by_district_month, by_shop_year = build_dashboard_summaries(monthly)

    shops.to_csv(PROCESSED_DIR / "shop_features.csv", index=False)
    by_district_month.to_csv(PROCESSED_DIR / "monthly_summary.csv", index=False)
    by_shop_year.to_csv(PROCESSED_DIR / "shop_year_summary.csv", index=False)
    print(f"Saved features for {len(shops):,} shops")
    print(shops.describe().T[["count", "mean", "50%", "max"]].round(3))


if __name__ == "__main__":
    main()

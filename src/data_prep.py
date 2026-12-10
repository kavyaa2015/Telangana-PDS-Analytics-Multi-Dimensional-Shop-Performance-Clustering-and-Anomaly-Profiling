"""
STEP 1 - Load the raw CSV files and join them into ONE monthly table.

Run:  python src/data_prep.py

Raw data (data/raw/):
    FPS Transactions/   one CSV per month  -> what each shop distributed
    FPS Card Status/    one CSV per month  -> how many ration cards each shop serves
    FPS Locations/      one CSV            -> shop address + latitude/longitude

Output:
    data/processed/monthly_master.csv.gz   one row per shop per month
    data/processed/data_quality.json       simple checks (rows, shops, join results)
"""

import json
from pathlib import Path

import pandas as pd

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MONTHLY_FILE = PROCESSED_DIR / "monthly_master.csv.gz"

# A shop is identified by its shop number AND district code.
SHOP_KEY = ["shopNo", "distCode"]
MONTH_KEY = SHOP_KEY + ["year", "month"]

# Card-status columns we need (all other card columns are not used)
CARD_COLUMNS = ["totalRcs", "rcNfsaAay", "rcStateAay"]


def load_folder(folder_name):
    """Read every CSV inside data/raw/<folder_name> and stack them into one table."""
    files = sorted((RAW_DIR / folder_name).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {RAW_DIR / folder_name}")
    tables = [pd.read_csv(f) for f in files]
    data = pd.concat(tables, ignore_index=True).drop_duplicates()
    print(f"{folder_name}: {len(files)} files, {len(data):,} rows")
    return data


def build_monthly_master():
    """Join transactions + card status + locations (the 'triple join')."""
    transactions = load_folder("FPS Transactions")
    cards = load_folder("FPS Card Status")
    locations = load_folder("FPS Locations")

    # Join 1: transactions + card status (same shop, same year, same month)
    cards_small = cards[MONTH_KEY + CARD_COLUMNS]
    monthly = transactions.merge(cards_small, on=MONTH_KEY, how="left", indicator="card_match")

    # Join 2: add shop location (one row per shop, so we join on the shop key only)
    location_columns = SHOP_KEY + ["latitude", "longitude", "fpsStatus", "fpsType"]
    locations = locations[location_columns].drop_duplicates(SHOP_KEY, keep="last")
    monthly = monthly.merge(locations, on=SHOP_KEY, how="left", indicator="location_match")

    # Simple data-quality report
    report = {
        "transaction_rows": int(len(transactions)),
        "card_status_rows": int(len(cards)),
        "location_rows": int(len(locations)),
        "shops_in_transactions": int(transactions[SHOP_KEY].drop_duplicates().shape[0]),
        "months_covered": int(transactions[["year", "month"]].drop_duplicates().shape[0]),
        "first_month": f"{transactions.year.min()}-{int(transactions[transactions.year == transactions.year.min()].month.min()):02d}",
        "last_month": f"{transactions.year.max()}-{int(transactions[transactions.year == transactions.year.max()].month.max()):02d}",
        "rows_without_card_info": int((monthly.card_match == "left_only").sum()),
        "rows_without_location": int((monthly.location_match == "left_only").sum()),
        "shops_without_coordinates": int(monthly[monthly.latitude.isna()][SHOP_KEY].drop_duplicates().shape[0]),
    }

    monthly = monthly.drop(columns=["card_match", "location_match"])
    return monthly.sort_values(MONTH_KEY).reset_index(drop=True), report


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    monthly, report = build_monthly_master()
    monthly.to_csv(MONTHLY_FILE, index=False)
    (PROCESSED_DIR / "data_quality.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nSaved {len(monthly):,} shop-month rows to {MONTHLY_FILE}")


if __name__ == "__main__":
    main()

"""Shared app settings and temporary model-input defaults."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "cleaned_data.csv"
TEAM = ["Name 1", "Name 2", "Name 3", "Name 4", "Name 5"]

# Temporary values for model inputs that are not collected by the form.
DEFAULT_DAY_OF_MONTH = 15
DEFAULT_BOOKING_CHANGES = 0


def get_hidden_input_defaults(arrival_month: str) -> dict:
    """Return typical values for fields hidden from the booking form."""
    import pandas as pd

    data = pd.read_csv(DATA_PATH, usecols=["arrival_date_year", "arrival_date_month", "arrival_date_week_number"])
    month_rows = data[data["arrival_date_month"] == arrival_month]
    typical_week = month_rows["arrival_date_week_number"].median()
    if pd.isna(typical_week):
        typical_week = data["arrival_date_week_number"].median()
    return {
        "arrival_date_year": int(data["arrival_date_year"].median()),
        "arrival_date_day_of_month": DEFAULT_DAY_OF_MONTH,
        "arrival_date_week_number": int(round(typical_week)),
        "booking_changes": DEFAULT_BOOKING_CHANGES,
    }

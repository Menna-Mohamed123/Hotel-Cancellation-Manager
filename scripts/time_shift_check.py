"""Compare a random split with a later-year test split."""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA_PATH = ROOT / "data" / "cleaned_data.csv"
OUTPUT_PATH = ROOT / "assets" / "time_shift.json"
TARGET = "is_canceled"

NUMERIC_COLUMNS = [
    "lead_time", "arrival_date_week_number", "arrival_date_day_of_month",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies",
    "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
    "booking_changes", "days_in_waiting_list", "adr", "required_car_parking_spaces",
    "total_of_special_requests", "total_nights", "total_guests",
]
CATEGORICAL_COLUMNS = [
    "hotel", "arrival_date_month", "meal", "country", "market_segment",
    "distribution_channel", "reserved_room_type", "assigned_room_type",
    "deposit_type", "customer_type",
]
FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
MODEL_SETTINGS = {
    "n_estimators": 50,
    "class_weight": "balanced_subsample",
    "min_samples_leaf": 2,
    "random_state": 42,
}


def make_model():
    """Create a preprocessing and smaller random forest pipeline."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric, NUMERIC_COLUMNS),
        ("cat", categorical, CATEGORICAL_COLUMNS),
    ])
    forest = RandomForestClassifier(**MODEL_SETTINGS, n_jobs=-1)
    return Pipeline([("preprocess", preprocessor), ("model", forest)])


def add_total_columns(data):
    """Add the two totals used by the main model, then remove arrival year."""
    data = data.copy()
    data["total_nights"] = data["stays_in_weekend_nights"] + data["stays_in_week_nights"]
    data["total_guests"] = data["adults"] + data["children"] + data["babies"]
    return data[FEATURE_COLUMNS + [TARGET, "arrival_date_year"]]


def score_split(train_x, train_y, test_x, test_y):
    """Fit every preprocessing step on the training rows and return F1."""
    pipeline = make_model()
    pipeline.fit(train_x, train_y)
    predicted = pipeline.predict(test_x)
    return float(f1_score(test_y, predicted))


def main():
    data = add_total_columns(pd.read_csv(DATA_PATH))
    x = data[FEATURE_COLUMNS]
    y = data[TARGET]
    years = data["arrival_date_year"]

    time_train = years <= 2016
    time_test = years == 2017
    time_f1 = score_split(x.loc[time_train], y.loc[time_train], x.loc[time_test], y.loc[time_test])

    random_x_train, random_x_test, random_y_train, random_y_test = train_test_split(
        x, y, test_size=0.20, random_state=42, stratify=y
    )
    random_f1 = score_split(random_x_train, random_y_train, random_x_test, random_y_test)

    result = {
        "label": "Extra check: time shift",
        "arrival_date_year_removed": True,
        "model_settings": MODEL_SETTINGS,
        "time_split": {
            "train_years": [2015, 2016], "test_year": 2017,
            "train_rows": int(time_train.sum()), "test_rows": int(time_test.sum()), "f1": time_f1,
        },
        "random_split": {
            "test_size": 0.20, "random_state": 42,
            "train_rows": len(random_x_train), "test_rows": len(random_x_test), "f1": random_f1,
        },
        "f1_difference_time_minus_random": time_f1 - random_f1,
        "note": "Both checks use the same smaller random forest settings. Preprocessing is fit on each training split only.",
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Random split F1: {random_f1:.4f} ({len(random_x_test):,} test rows)")
    print(f"Train 2015–2016, test 2017 F1: {time_f1:.4f} ({int(time_test.sum()):,} test rows)")
    print(f"Time minus random F1: {time_f1 - random_f1:+.4f}")
    print(f"Saved {OUTPUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

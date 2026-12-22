"""Combine the saved preprocessing and random forest, then verify test metrics."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "cleaned_data.csv"
OUTPUT_PATH = MODEL_DIR / "booksight_pipeline.joblib"
FEATURE_COLUMNS = [
    "hotel", "lead_time", "arrival_date_year", "arrival_date_month",
    "arrival_date_week_number", "arrival_date_day_of_month",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children",
    "babies", "meal", "country", "market_segment", "distribution_channel",
    "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "reserved_room_type", "assigned_room_type",
    "booking_changes", "deposit_type", "days_in_waiting_list", "customer_type",
    "adr", "required_car_parking_spaces", "total_of_special_requests",
    "total_nights", "total_guests",
]
METRIC_COLUMNS = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]


def main():
    preprocessor = joblib.load(MODEL_DIR / "preprocessing_pipeline.pkl")
    random_forest = joblib.load(MODEL_DIR / "best_model.pkl")
    pipeline = Pipeline([("preprocess", preprocessor), ("model", random_forest)])

    data = pd.read_csv(DATA_PATH)
    data["total_nights"] = data["stays_in_weekend_nights"] + data["stays_in_week_nights"]
    data["total_guests"] = data["adults"] + data["children"] + data["babies"]
    x = data[FEATURE_COLUMNS]
    y = data["is_canceled"]
    _, x_test, _, y_test = train_test_split(
        x, y, test_size=0.20, random_state=42, stratify=y
    )

    predictions = pipeline.predict(x_test)
    scores = pipeline.predict_proba(x_test)[:, 1]
    actual = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1-score": f1_score(y_test, predictions),
        "ROC-AUC": roc_auc_score(y_test, scores),
    }
    expected_row = pd.read_csv(MODEL_DIR / "best_model_test_results.csv").iloc[0]
    expected = {name: float(expected_row[name]) for name in METRIC_COLUMNS}

    print("Metric      Saved result   Rebuilt pipeline   Difference")
    for name in METRIC_COLUMNS:
        difference = abs(actual[name] - expected[name])
        print(f"{name:<11} {expected[name]:>12.6f} {actual[name]:>17.6f} {difference:>12.6f}")
    if any(abs(actual[name] - expected[name]) > 0.002 for name in METRIC_COLUMNS):
        raise SystemExit("Verification failed: at least one metric differs by more than 0.002. Pipeline was not saved.")

    joblib.dump(pipeline, OUTPUT_PATH, compress=("zlib", 3))
    size_mb = OUTPUT_PATH.stat().st_size / (1024 * 1024)
    print(f"Verification passed. Saved {OUTPUT_PATH.relative_to(ROOT)} ({size_mb:.1f} MB).")
    if size_mb >= 100:
        raise SystemExit("Pipeline exceeds the 100 MB size limit.")


if __name__ == "__main__":
    main()

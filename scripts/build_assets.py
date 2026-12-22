"""Precompute performance and SHAP data for the BookSight pages."""
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.explain import class_1_shap_values, _raw_feature_names

DATA_PATH = ROOT / "data" / "cleaned_data.csv"
PIPELINE_PATH = ROOT / "models" / "booksight_pipeline.joblib"
ASSET_DIR = ROOT / "assets"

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


def get_test_split():
    """Rebuild the team's stratified test split from the cleaned data."""
    data = pd.read_csv(DATA_PATH)
    data["total_nights"] = data["stays_in_weekend_nights"] + data["stays_in_week_nights"]
    data["total_guests"] = data["adults"] + data["children"] + data["babies"]
    x = data[FEATURE_COLUMNS]
    y = data["is_canceled"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=42, stratify=y
    )
    return x_test, y_test


def save_json(path, value):
    """Write a small readable JSON asset."""
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def main():
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    pipeline = joblib.load(PIPELINE_PATH)
    x_test, y_test = get_test_split()
    classifier = pipeline.named_steps["model"]
    positive_index = list(classifier.classes_).index(1)
    probabilities = pipeline.predict_proba(x_test)
    scores = probabilities[:, positive_index]
    predictions = classifier.classes_[np.argmax(probabilities, axis=1)]

    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    save_json(
        ASSET_DIR / "confusion_matrix.json",
        {"true_negative": int(tn), "false_positive": int(fp), "false_negative": int(fn), "true_positive": int(tp)},
    )

    false_positive_rate, true_positive_rate, thresholds = roc_curve(y_test, scores)
    if len(false_positive_rate) > 1200:
        keep = np.linspace(0, len(false_positive_rate) - 1, 1200).astype(int)
        false_positive_rate = false_positive_rate[keep]
        true_positive_rate = true_positive_rate[keep]
        thresholds = thresholds[keep]
    pd.DataFrame(
        {"false_positive_rate": false_positive_rate, "true_positive_rate": true_positive_rate, "threshold": thresholds}
    ).to_csv(ASSET_DIR / "roc_curve.csv", index=False)

    error_rows = []
    actual_cancellations = (y_test == 1)
    lead_time = x_test["lead_time"]
    bucket_specs = [(0, 30, "0–30 days"), (31, 90, "31–90 days"), (91, 180, "91–180 days"), (181, None, "180+ days")]
    for low, high, label in bucket_specs:
        in_bucket = lead_time >= low
        if high is not None:
            in_bucket &= lead_time <= high
        actual = int((in_bucket & actual_cancellations).sum())
        missed = int((in_bucket & actual_cancellations & (predictions == 0)).sum())
        error_rows.append(
            {"lead_time_bucket": label, "actual_cancellations": actual,
             "false_negatives": missed, "false_negative_rate": (missed / actual if actual else None)}
        )
    save_json(ASSET_DIR / "error_summary.json", {"by_lead_time": error_rows})

    sample = x_test.sample(n=min(1000, len(x_test)), random_state=42)
    preprocessor = pipeline.named_steps["preprocess"]
    transformed = preprocessor.transform(sample)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    explainer = shap.TreeExplainer(classifier)
    # Approximate TreeSHAP keeps the full 1,000-row sample practical to build.
    shap_result = explainer.shap_values(transformed, approximate=True, check_additivity=False)
    shap_matrix = class_1_shap_values(shap_result)
    transformed_names = preprocessor.get_feature_names_out()
    raw_names = _raw_feature_names(preprocessor, transformed_names)

    raw_impacts = {}
    for index, raw_name in enumerate(raw_names):
        if raw_name not in raw_impacts:
            raw_impacts[raw_name] = np.zeros(len(sample), dtype=float)
        raw_impacts[raw_name] += shap_matrix[:, index]

    importance = pd.DataFrame(
        [{"feature": feature, "mean_abs_shap": float(np.abs(values).mean())}
         for feature, values in raw_impacts.items()]
    ).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(ASSET_DIR / "global_importance.csv", index=False)

    for feature, output_name in [("lead_time", "lead_time_shap.csv"), ("adr", "adr_shap.csv")]:
        table = pd.DataFrame({"value": sample[feature].to_numpy(), "shap_value": raw_impacts[feature]})
        table.to_csv(ASSET_DIR / output_name, index=False)

    score_levels = np.where(scores >= 0.60, "High", np.where(scores >= 0.35, "Medium", "Low"))
    actions = {"High": "Ask for a deposit", "Medium": "Send a reminder", "Low": "No action"}
    scored = pd.DataFrame({
        "booking_id": x_test.index,
        "hotel": x_test["hotel"].to_numpy(),
        "arrival_date_year": x_test["arrival_date_year"].to_numpy(),
        "arrival_date_month": x_test["arrival_date_month"].to_numpy(),
        "arrival_date_day_of_month": x_test["arrival_date_day_of_month"].to_numpy(),
        "reserved_room_type": x_test["reserved_room_type"].to_numpy(),
        "lead_time": x_test["lead_time"].to_numpy(),
        "adr": x_test["adr"].to_numpy(),
        "booking_signature": pd.util.hash_pandas_object(x_test, index=False).astype("uint64").astype(str).to_numpy(),
        "is_canceled": y_test.to_numpy(),
        "model_score": scores,
        "risk_level": score_levels,
    })
    scored["suggested_action"] = scored["risk_level"].map(actions)
    scored.to_csv(ASSET_DIR / "scored_test_bookings.csv", index=False)

    print(f"Saved confusion matrix, ROC points, and error summary for {len(y_test):,} test bookings.")
    print(f"Saved mean absolute SHAP values and two effect tables from {len(sample):,} test bookings.")
    print("Saved one test-set score and risk level per booking for the dashboard.")
    print("Top SHAP features:")
    print(importance.head(5).to_string(index=False))


if __name__ == "__main__":
    main()

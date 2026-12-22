"""Create a local SHAP explanation for one prediction."""
import numpy as np


FEATURE_LABELS = {
    "lead_time": "Lead time",
    "adr": "Average daily rate",
    "deposit_type": "Deposit type",
    "market_segment": "Market segment",
    "distribution_channel": "Distribution channel",
    "total_of_special_requests": "Special requests",
    "previous_cancellations": "Previous cancellations",
    "previous_bookings_not_canceled": "Previous bookings not cancelled",
    "customer_type": "Customer type",
    "hotel": "Hotel",
    "reserved_room_type": "Reserved room type",
    "total_nights": "Total nights",
    "total_guests": "Total guests",
}


def class_1_shap_values(shap_values):
    """Select class 1 from the SHAP list, matrix, or 3D result formats."""
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1])

    values = np.asarray(getattr(shap_values, "values", shap_values))
    if values.ndim == 3:
        if values.shape[-1] == 2:
            return values[:, :, 1]
        if values.shape[1] == 2:
            return values[:, 1, :]
        raise ValueError(f"Unexpected SHAP array shape: {values.shape}")
    if values.ndim == 2:
        return values
    raise ValueError(f"Unexpected SHAP array shape: {values.shape}")


def _raw_feature_names(preprocessor, transformed_names):
    """Map each scaled or one-hot output back to a source column."""
    numeric_columns = list(preprocessor.transformers_[0][2])
    categorical_columns = list(preprocessor.transformers_[1][2])
    raw_names = []
    for transformed in transformed_names:
        _, output_name = transformed.split("__", 1)
        if transformed.startswith("num__"):
            raw_names.append(output_name)
            continue

        matched = next(
            (column for column in sorted(categorical_columns, key=len, reverse=True)
             if output_name == column or output_name.startswith(column + "_")),
            None,
        )
        raw_names.append(matched or output_name)

    if len(raw_names) != len(transformed_names) or not set(numeric_columns).issubset(raw_names):
        raise ValueError("Could not map all transformed features to their original columns.")
    return raw_names


def explain_booking(pipeline, booking):
    """Return the five strongest signed impacts, or a visible unavailable note."""
    try:
        import shap

        preprocessor = pipeline.named_steps["preprocess"]
        classifier = pipeline.named_steps["model"]
        transformed = preprocessor.transform(booking)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer.shap_values(transformed)
        feature_names = preprocessor.get_feature_names_out()
        values = class_1_shap_values(shap_values)[0]
        raw_names = _raw_feature_names(preprocessor, feature_names)

        grouped = {}
        for raw_name, impact in zip(raw_names, values):
            grouped[raw_name] = grouped.get(raw_name, 0.0) + float(impact)
        ranked = sorted(grouped.items(), key=lambda item: abs(item[1]), reverse=True)[:5]
        drivers = [
            {"label": FEATURE_LABELS.get(name, name.replace("_", " ").capitalize()), "value": impact}
            for name, impact in ranked
        ]
        return drivers, ""
    except ImportError:
        return [], "Not available yet: install the SHAP dependency to view booking-specific drivers."
    except Exception as error:
        return [], f"Not available yet: this booking's SHAP explanation could not be calculated ({type(error).__name__})."

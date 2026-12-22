"""Predict cancellation risk for one hotel booking."""
import pandas as pd
import streamlit as st

from src.config import DATA_PATH
from src.explain import explain_booking
from src.features import booking_to_frame
from src.model_io import load_pipeline


@st.cache_data
def load_booking_data():
    """Load the cleaned rows used to populate booking options and limits."""
    return pd.read_csv(DATA_PATH)


def form_fields(data):
    """Return the 22 visible input definitions in the requested order."""
    unique = lambda column: sorted(data[column].dropna().unique().tolist())
    return [
        {"key": "hotel", "label": "Hotel", "kind": "choice", "options": unique("hotel"), "default": "City Hotel"},
        {"key": "arrival_date_month", "label": "Arrival month", "kind": "choice", "options": unique("arrival_date_month"), "default": "July"},
        {"key": "customer_type", "label": "Customer type", "kind": "choice", "options": unique("customer_type"), "default": "Contract"},
        {"key": "lead_time", "label": "Lead time (days between booking and arrival)", "kind": "number", "default": 60},
        {"key": "stays_in_weekend_nights", "label": "Weekend nights", "kind": "number", "default": 1},
        {"key": "stays_in_week_nights", "label": "Week nights", "kind": "number", "default": 2},
        {"key": "adults", "label": "Adults", "kind": "number", "default": 2},
        {"key": "children", "label": "Children", "kind": "number", "default": 0},
        {"key": "babies", "label": "Babies", "kind": "number", "default": 0},
        {"key": "market_segment", "label": "Market segment", "kind": "choice", "options": unique("market_segment"), "default": "Aviation"},
        {"key": "distribution_channel", "label": "Distribution channel", "kind": "choice", "options": unique("distribution_channel"), "default": "Corporate"},
        {"key": "deposit_type", "label": "Deposit type", "kind": "choice", "options": unique("deposit_type"), "default": "No Deposit"},
        {"key": "country", "label": "Guest country (code)", "kind": "choice", "options": unique("country"), "default": "PRT"},
        {"key": "meal", "label": "Meal plan", "kind": "choice", "options": unique("meal"), "default": "BB"},
        {"key": "reserved_room_type", "label": "Reserved room type", "kind": "choice", "options": unique("reserved_room_type"), "default": "A"},
        {"key": "adr", "label": "Average daily rate (EUR)", "kind": "decimal", "default": 100.00},
        {"key": "required_car_parking_spaces", "label": "Parking spaces", "kind": "number", "default": 0},
        {"key": "total_of_special_requests", "label": "Special requests", "kind": "number", "default": 0},
        {"key": "is_repeated_guest", "label": "Repeated guest", "kind": "checkbox", "default": False},
        {"key": "previous_cancellations", "label": "Previous cancellations", "kind": "number", "default": 0},
        {"key": "previous_bookings_not_canceled", "label": "Previous bookings not cancelled", "kind": "number", "default": 0},
        {"key": "days_in_waiting_list", "label": "Days on waiting list", "kind": "number", "default": 0},
    ]


def validate_booking(values, data):
    """Return form errors without calling the model."""
    errors = []
    if not 0 <= values["lead_time"] <= 800:
        errors.append("Lead time must be between 0 and 800 days.")
    if values["adults"] < 1:
        errors.append("At least one adult is required.")
    total_nights = values["stays_in_weekend_nights"] + values["stays_in_week_nights"]
    if values["stays_in_weekend_nights"] < 0 or values["stays_in_week_nights"] < 0:
        errors.append("Night counts cannot be negative.")
    if total_nights < 1:
        errors.append("The booking must include at least one night.")
    if not 0 < values["adr"] <= 600:
        errors.append("Average daily rate must be greater than 0 and no more than EUR 600.")

    range_fields = {
        "children": "Children",
        "babies": "Babies",
        "required_car_parking_spaces": "Parking spaces",
        "total_of_special_requests": "Special requests",
        "previous_cancellations": "Previous cancellations",
        "previous_bookings_not_canceled": "Previous bookings not cancelled",
    }
    for column, label in range_fields.items():
        value = values[column]
        low, high = int(data[column].min()), int(data[column].max())
        if value < low or value > high:
            errors.append(f"{label} must be between {low} and {high}, based on the project data.")
    return errors


def render_input(field):
    """Show one form widget and return its current value."""
    key = f"booking_{field['key']}"
    if field["kind"] == "choice":
        options = field["options"]
        index = options.index(field["default"]) if field["default"] in options else 0
        return st.selectbox(field["label"], options, index=index, key=key)
    if field["kind"] == "checkbox":
        return st.checkbox(field["label"], value=field["default"], key=key)
    if field["kind"] == "decimal":
        return st.number_input(field["label"], value=field["default"], step=0.01, format="%.2f", key=key)
    return st.number_input(field["label"], value=field["default"], step=1, key=key)


def risk_level(score):
    """Map the model score to the requested risk band."""
    if score >= 0.60:
        return "High"
    if score >= 0.35:
        return "Medium"
    return "Low"


def render_score_card(result):
    """Show the score ring and model score label."""
    score = result["score"]
    percent = round(score * 100)
    risk = result["risk"]
    st.markdown(
        f"""
        <div class="result-card">
          <div class="score-ring" style="--score: {percent}%"><span>{percent}%</span></div>
          <div class="result-copy">
            <div class="eyebrow">MODEL SCORE</div>
            <div class="risk-pill risk-{risk.lower()}">{risk}</div>
            <div class="muted-note">Raw model score, not a calibrated probability.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_explanation_card(result):
    """Show the strongest SHAP impacts for this booking."""
    html = ['<div class="book-card why-card"><h3>Why this result?</h3>']
    if result["drivers"]:
        main = result["drivers"][0]
        direction = "raises" if main["value"] > 0 else "lowers"
        html.append(f"<p>The score is {result['risk'].lower()} mainly because of {main['label']}, which {direction} it.</p>")
        largest = max(abs(item["value"]) for item in result["drivers"]) or 1
        for item in result["drivers"]:
            width = max(5, int(abs(item["value"]) / largest * 100))
            color = "#3A3F5C" if item["value"] > 0 else "#B698A4"
            symbol = "+" if item["value"] > 0 else "−"
            html.append(
                f'<div class="driver-row"><span>{item["label"]}</span>'
                f'<div class="driver-track"><div class="driver-fill" style="width:{width}%;background:{color}"></div></div>'
                f'<b>{symbol}</b></div>'
            )
        html.append('<div class="muted-note">Dark bars raise the score; rose bars lower it.</div>')
    else:
        html.append(f'<p class="muted-note">{result["explanation_note"]}</p>')
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


st.title("Predict a Booking")
st.markdown(
    "<p class='page-subtitle'>Enter the booking details to estimate cancellation risk.</p>",
    unsafe_allow_html=True,
)
st.caption("Some model inputs not shown here are set to typical values.")

data = load_booking_data()
fields = form_fields(data)
with st.form("booking_prediction_form"):
    values = {}
    columns = st.columns(7)
    for index, field in enumerate(fields):
        with columns[index % len(columns)]:
            values[field["key"]] = render_input(field)
    submitted = st.form_submit_button("Predict cancellation risk", width="stretch")

if submitted:
    errors = validate_booking(values, data)
    if errors:
        for message in errors:
            st.error(message)
        st.session_state.pop("booking_result", None)
    else:
        booking = booking_to_frame(values)
        pipeline = load_pipeline()
        classifier = pipeline.named_steps["model"]
        class_one_index = list(classifier.classes_).index(1)
        score = float(pipeline.predict_proba(booking)[0, class_one_index])
        drivers, explanation_note = explain_booking(pipeline, booking)
        st.session_state["booking_result"] = {
            "score": score,
            "risk": risk_level(score),
            "drivers": drivers,
            "explanation_note": explanation_note,
        }

if st.session_state.get("booking_result"):
    result = st.session_state["booking_result"]
    left, right = st.columns([1, 1])
    with left:
        render_score_card(result)
    with right:
        render_explanation_card(result)

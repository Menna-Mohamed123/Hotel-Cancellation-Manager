"""Build the raw model input row from booking form values."""
import pandas as pd

from src.config import get_hidden_input_defaults

MODEL_COLUMNS = [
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


def booking_to_frame(values: dict) -> pd.DataFrame:
    """Return one booking with the exact 29 model columns in training order."""
    hidden = get_hidden_input_defaults(values["arrival_date_month"])
    row = {**values, **hidden}
    row["assigned_room_type"] = values["reserved_room_type"]
    row["total_nights"] = values["stays_in_weekend_nights"] + values["stays_in_week_nights"]
    row["total_guests"] = values["adults"] + values["children"] + values["babies"]
    return pd.DataFrame([{name: row[name] for name in MODEL_COLUMNS}], columns=MODEL_COLUMNS)

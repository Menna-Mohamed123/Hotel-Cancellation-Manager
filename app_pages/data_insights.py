"""Describe the source data, cleaning steps, and notebook findings."""
from html import escape

import pandas as pd
import streamlit as st

from src.config import DATA_PATH, ROOT


@st.cache_data
def load_data_files():
    """Read the raw and cleaned data to compute the displayed counts."""
    raw = pd.read_csv(ROOT / "data" / "hotel_bookings.csv")
    clean = pd.read_csv(DATA_PATH)
    raw_no_guest = int((raw["adults"] + raw["children"].fillna(0) + raw["babies"] == 0).sum())
    clean_no_guest = int((clean["adults"] + clean["children"] + clean["babies"] == 0).sum())
    raw_invalid_adr = int(((raw["adr"] < 0) | (raw["adr"] > 1000)).sum())
    clean_invalid_adr = int(((clean["adr"] < 0) | (clean["adr"] > 1000)).sum())
    return {
        "raw_rows": len(raw), "clean_rows": len(clean),
        "raw_columns": len(raw.columns), "clean_columns": len(clean.columns),
        "raw_missing": int(raw.isna().sum().sum()), "clean_missing": int(clean.isna().sum().sum()),
        "raw_duplicates": int(raw.duplicated().sum()), "clean_duplicates": int(clean.duplicated().sum()),
        "raw_no_guest": raw_no_guest, "clean_no_guest": clean_no_guest,
        "raw_invalid_adr": raw_invalid_adr, "clean_invalid_adr": clean_invalid_adr,
        "clean": clean,
    }


def cleaning_table(stats):
    """Show measured before/after values and explain each notebook decision."""
    rows = [
        ("Rows", stats["raw_rows"], stats["clean_rows"], "Removed 180 zero-guest bookings as unusable observations."),
        ("Columns", stats["raw_columns"], stats["clean_columns"], "Dropped reservation outcome fields, agent, and company."),
        ("Missing cells", stats["raw_missing"], stats["clean_missing"], "Filled children, country, agent, and company using the notebook rules."),
        ("Zero-guest rows", stats["raw_no_guest"], stats["clean_no_guest"], "Removed because no guest was recorded."),
        ("Invalid ADR values", stats["raw_invalid_adr"], stats["clean_invalid_adr"], "Corrected the negative ADR and the 5,400 entry using group medians."),
        ("Exact duplicate rows", stats["raw_duplicates"], stats["clean_duplicates"], "Kept: there is no booking ID to prove identical rows are errors."),
    ]
    html = ["<table class='metric-table cleaning-table'><thead><tr><th>Check</th><th>Before</th><th>After</th><th>Decision</th></tr></thead><tbody>"]
    for label, before, after, decision in rows:
        html.append(
            f"<tr><td><strong>{escape(label)}</strong></td><td>{before:,}</td><td>{after:,}</td><td>{escape(decision)}</td></tr>"
        )
    html.append("</tbody></table>")
    return "".join(html)


stats = load_data_files()
clean = stats["clean"]
dedup = clean.drop_duplicates()

short_rate = clean.loc[clean["lead_time"] <= 7, "is_canceled"].mean()
long_rate = clean.loc[clean["lead_time"].between(181, 365), "is_canceled"].mean()
short_dedup = dedup.loc[dedup["lead_time"] <= 7, "is_canceled"].mean()
long_dedup = dedup.loc[dedup["lead_time"].between(181, 365), "is_canceled"].mean()
adr_medians = clean.groupby("is_canceled")["adr"].median()
non_refund = clean[clean["deposit_type"] == "Non Refund"]["is_canceled"].mean()
non_refund_dedup = dedup[dedup["deposit_type"] == "Non Refund"]["is_canceled"].mean()

st.title("Data Insights")
st.markdown(
    "<p class='page-subtitle'>Where the data comes from, how it was cleaned, and what the project notebook found.</p>",
    unsafe_allow_html=True,
)

left, right = st.columns([1, 1])
with left:
    with st.container(border=True):
        st.markdown("### Dataset")
        st.markdown(
            f"<div class='plain-copy'><p><strong>Source:</strong> Hotel Booking Demand, Kaggle (compact version)</p>"
            f"<p><strong>License:</strong> TODO — confirm the dataset license</p>"
            f"<p><strong>Size:</strong> {stats['clean_rows']:,} rows × {stats['clean_columns']} columns after cleaning</p>"
            "<p><strong>Limitations:</strong> No booking ID; exact duplicate rows cannot be confirmed as errors.</p></div>",
            unsafe_allow_html=True,
        )
with right:
    with st.container(border=True):
        st.markdown("### What the model knows at booking time")
        st.markdown(
            "<div class='plain-copy'><p>The model estimates cancellation risk when a booking is made, using details "
            "available at that time.</p><p>It leaves out <strong>reservation_status</strong> and "
            "<strong>reservation_status_date</strong> because they reveal what happened after the booking.</p>"
            "<p><strong>Agent</strong> and <strong>company</strong> are also left out because they are not among the "
            "features selected for this model.</p></div>",
            unsafe_allow_html=True,
        )

with st.container(border=True):
    st.markdown("### Cleaning, before and after")
    st.markdown(cleaning_table(stats), unsafe_allow_html=True)
    st.caption("Exact duplicate counts rise after columns are dropped because more remaining rows become identical; none were removed.")

finding_cards = [
    (
        "Finding 1: lead time",
        f"Cancellation was {short_rate:.1%} for bookings made 0–7 days ahead and {long_rate:.1%} for 181–365 days. "
        f"After excluding repeated rows, the rates were {short_dedup:.1%} and {long_dedup:.1%}.",
    ),
    (
        "Finding 2: price",
        f"Median ADR was €{adr_medians.loc[0]:.2f} for bookings that stayed and €{adr_medians.loc[1]:.2f} for cancellations. "
        "The notebook notes that the distributions overlap heavily, so ADR alone separates outcomes poorly.",
    ),
    (
        "Finding 3: deposit type",
        f"The cancellation rate for Non Refund bookings was {non_refund:.1%}, or {non_refund_dedup:.1%} after excluding repeated rows. "
        "The notebook flags this pattern for investigation and says it does not establish a cause.",
    ),
]
columns = st.columns(3)
for column, (title, text) in zip(columns, finding_cards):
    with column:
        with st.container(border=True):
            st.markdown(f"### {title}")
            st.markdown(text)

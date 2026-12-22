"""Show cancellation risk across the saved test-set bookings."""
import pandas as pd
import streamlit as st

from src.config import ROOT
from src.features import MODEL_COLUMNS
from src.model_io import load_pipeline

RISK_ORDER = ["High", "Medium", "Low"]
RISK_COLORS = {"High": "#252B41", "Medium": "#B698A4", "Low": "#E6D6DD"}


@st.cache_data
def load_dashboard_data():
    """Read the saved test-set scores and the best-model test metrics."""
    scored = pd.read_csv(ROOT / "assets" / "scored_test_bookings.csv")
    metrics = pd.read_csv(ROOT / "models" / "best_model_test_results.csv").iloc[0]
    return scored, metrics


def risk_distribution_html(scored):
    """Build one stacked bar from the scored booking counts."""
    counts = scored["risk_level"].value_counts().reindex(RISK_ORDER, fill_value=0)
    total = len(scored)
    html = ['<div class="risk-stack">']
    for level in RISK_ORDER:
        count = int(counts[level])
        share = count / total * 100 if total else 0
        html.append(
            f'<div class="risk-stack-part" style="width:{share:.5f}%;background:{RISK_COLORS[level]}" '
            f'title="{level}: {count:,} ({share:.1f}%)"><span>{count:,}</span></div>'
        )
    html.append("</div><div class='risk-legend'>")
    for level in RISK_ORDER:
        share = counts[level] / total * 100 if total else 0
        html.append(f'<span><b>{level}</b> {share:.1f}%</span>')
    html.append("</div>")
    return "".join(html)


def bookings_table_html(top_rows):
    """Build the compact table with one source row per unique profile."""
    html = ["<table class='metric-table watch-table'><thead><tr>"]
    html.extend(f"<th>{title}</th>" for title in ["Record #", "Arrival", "Room", "Lead time", "Risk", "Suggested action"])
    html.append("</tr></thead><tbody>")
    for _, row in top_rows.iterrows():
        arrival = f"{row['arrival_date_month'][:3]} {int(row['arrival_date_day_of_month'])}"
        level = row["risk_level"].lower()
        score = round(float(row["model_score"]) * 100)
        row_id = int(row["source_row_ids"][0])
        matching_note = ""
        if row["matching_count"] > 1:
            matching_note = f"<span class='match-note'>{int(row['matching_count'])} records share these details</span>"
        html.append(
            f"<tr><td>{row_id}{matching_note}</td><td>{arrival}</td>"
            f"<td>Room {row['reserved_room_type']}</td><td>{int(row['lead_time'])} days</td>"
            f"<td><span class='risk-pill risk-{level}'>{row['risk_level']} {score}%</span></td>"
            f"<td>{row['suggested_action']}</td></tr>"
        )
    html.append("</tbody></table>")
    return "".join(html)


def top_unique_profiles(scored, limit=10):
    """Group identical model inputs without deleting their source rows."""
    top = (
        scored.sort_values("model_score", ascending=False)
        .drop_duplicates("booking_signature", keep="first")
        .head(limit)
        .copy()
    )
    top_signatures = set(top["booking_signature"])
    matching = scored[scored["booking_signature"].isin(top_signatures)]
    by_signature = matching.groupby("booking_signature", sort=False)["booking_id"]
    row_ids = by_signature.apply(lambda values: sorted(values.astype(int).tolist()))
    counts = by_signature.size()
    top["source_row_ids"] = top["booking_signature"].map(row_ids)
    top["matching_count"] = top["booking_signature"].map(counts)
    return top


def score_uploaded_file(uploaded_file):
    """Score a CSV containing the 29 raw model input columns."""
    uploaded = pd.read_csv(uploaded_file)
    missing = [column for column in MODEL_COLUMNS if column not in uploaded.columns]
    if missing:
        raise ValueError("CSV is missing required model columns: " + ", ".join(missing))
    if uploaded.empty:
        raise ValueError("The uploaded CSV has no booking rows.")

    pipeline = load_pipeline()
    classifier = pipeline.named_steps["model"]
    class_one = list(classifier.classes_).index(1)
    scores = pipeline.predict_proba(uploaded[MODEL_COLUMNS])[:, class_one]
    risk = ["High" if value >= 0.60 else "Medium" if value >= 0.35 else "Low" for value in scores]
    result = uploaded.copy()
    result["model_score"] = scores
    result["risk_level"] = risk
    actions = {"High": "Ask for a deposit", "Medium": "Send a reminder", "Low": "No action"}
    result["suggested_action"] = result["risk_level"].map(actions)
    return result


def uploaded_preview_html(uploaded):
    """Show a compact five-row preview of uploaded booking scores."""
    display = uploaded.head(5).copy()
    if "booking_id" in display.columns:
        ids = display["booking_id"].astype(str)
    else:
        ids = (display.index + 1).astype(str)
    rows = pd.DataFrame({
        "Record #": ids,
        "Lead time": display["lead_time"].astype(int).astype(str) + " days",
        "Risk": display["risk_level"] + " " + (display["model_score"] * 100).round().astype(int).astype(str) + "%",
        "Suggested action": display["suggested_action"],
    })
    return rows.to_html(index=False, border=0, classes="metric-table watch-table")


scored, best_metrics = load_dashboard_data()
st.title("Reservations Risk Dashboard")
st.markdown(
    "<p class='page-subtitle'>Cancellation risk on the held-out test bookings, with suggested follow-up actions.</p>",
    unsafe_allow_html=True,
)

kpis = [
    ("Bookings scored", f"{len(scored):,}"),
    ("Actual cancellation rate", f"{scored['is_canceled'].mean():.1%}"),
    ("High-risk share", f"{(scored['risk_level'] == 'High').mean():.1%}"),
    ("Best model F1", f"{float(best_metrics['F1-score']):.3f}"),
]
columns = st.columns(4)
for column, (label, value) in zip(columns, kpis):
    with column:
        st.markdown(f"<div class='kpi-card'><span>{label}</span><strong>{value}</strong></div>", unsafe_allow_html=True)

left, right = st.columns([1, 1])
with left:
    with st.container(border=True):
        st.markdown("### Risk levels")
        st.markdown(risk_distribution_html(scored), unsafe_allow_html=True)
        st.caption("Bands are based on the model score: High ≥ 60%, Medium 35–59%, Low < 35%.")
with right:
    with st.container(border=True):
        st.markdown("### Cancellation rate by lead time")
        leads = scored.copy()
        leads["lead_time_bucket"] = pd.cut(
            leads["lead_time"], [-1, 30, 90, 180, float("inf")],
            labels=["0 to 30 days", "31 to 90 days", "91 to 180 days", "Over 180 days"],
        )
        rates = leads.groupby("lead_time_bucket", observed=False)["is_canceled"].mean()
        html = []
        for label, rate in rates.items():
            html.append(
                f'<div class="rate-row"><span>{label}</span><div class="rate-track">'
                f'<div class="rate-fill" style="width:{float(rate) * 100:.2f}%"></div></div>'
                f'<b>{float(rate):.0%}</b></div>'
            )
        st.markdown("".join(html), unsafe_allow_html=True)

with st.container(border=True):
    title_col, upload_col, download_col = st.columns([4, 1.25, 1.25])
    with title_col:
        st.markdown("### Arrivals to watch")
    uploaded_file = None
    with upload_col:
        with st.popover("Upload bookings CSV", width="stretch"):
            uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"], label_visibility="collapsed")
            st.caption("Include all 29 raw model input columns.")
    with download_col:
        download_data = scored.drop(columns=["booking_signature"]).to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download risk list", data=download_data, file_name="booksight_risk_list.csv",
            mime="text/csv", width="stretch",
        )
    st.caption("Record # is a dataset row number, not a booking ID. Records with identical model details are grouped.")
    top_rows = top_unique_profiles(scored, limit=5)
    st.markdown(bookings_table_html(top_rows), unsafe_allow_html=True)

    if uploaded_file is not None:
        try:
            uploaded_scores = score_uploaded_file(uploaded_file)
            st.markdown("#### Uploaded booking scores")
            st.markdown(uploaded_preview_html(uploaded_scores), unsafe_allow_html=True)
            st.download_button(
                "Download uploaded scores", data=uploaded_scores.to_csv(index=False).encode("utf-8"),
                file_name="uploaded_booking_scores.csv", mime="text/csv", width="stretch",
            )
        except (ValueError, pd.errors.ParserError) as error:
            st.error(str(error))

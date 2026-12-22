"""Compare the saved models and show held-out test performance."""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.config import ROOT


@st.cache_data
def load_page_assets():
    """Read the model metrics and precomputed chart data."""
    validation = pd.read_csv(ROOT / "models" / "validation_comparison.csv")
    test = pd.read_csv(ROOT / "models" / "best_model_test_results.csv").iloc[0]
    roc = pd.read_csv(ROOT / "assets" / "roc_curve.csv")
    confusion = json.loads((ROOT / "assets" / "confusion_matrix.json").read_text(encoding="utf-8"))
    errors = json.loads((ROOT / "assets" / "error_summary.json").read_text(encoding="utf-8"))
    time_path = ROOT / "assets" / "time_shift.json"
    time_shift = json.loads(time_path.read_text(encoding="utf-8")) if time_path.exists() else None
    return validation, test, roc, confusion, errors, time_shift


def metric_table(validation):
    """Build a small HTML table from the recorded validation results."""
    columns = ["Model", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    best_index = validation["F1-score"].idxmax()
    rows = ["<table class='metric-table'><thead><tr>"]
    rows.extend(f"<th>{name}</th>" for name in columns)
    rows.append("</tr></thead><tbody>")
    for index, row in validation.iterrows():
        name = row["Model"]
        badge = " <span class='best-badge'>Best model</span>" if index == best_index else ""
        rows.append(f"<tr><td><strong>{name}</strong>{badge}</td>")
        for column in columns[1:]:
            rows.append(f"<td>{row[column]:.3f}</td>")
        rows.append("</tr>")
    rows.append("</tbody></table>")
    return "".join(rows)


def metric_tiles(test_row):
    """Show the saved test metrics as compact result tiles."""
    labels = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    tiles = ["<div class='test-metric-grid'>"]
    for label in labels:
        value = float(test_row[label])
        tiles.append(f"<div class='test-metric'><strong>{value:.3f}</strong><span>{label}</span></div>")
    tiles.append("</div>")
    return "".join(tiles)


def confusion_tiles(values):
    """Show the four cells of the saved confusion matrix."""
    cells = [
        ("true_negative", "Stayed, predicted stay", True),
        ("false_positive", "Stayed, predicted cancel", False),
        ("false_negative", "Cancelled, predicted stay", False),
        ("true_positive", "Cancelled, predicted cancel", True),
    ]
    html = ["<div class='metric-grid confusion-grid'>"]
    for key, label, primary in cells:
        klass = "metric-tile primary" if primary else "metric-tile"
        html.append(f"<div class='{klass}'><strong>{values[key]:,}</strong><span>{label}</span></div>")
    html.append("</div>")
    return "".join(html)


validation, test_metrics, roc_data, confusion, error_data, time_shift = load_page_assets()
st.title("Models & Performance")
st.markdown(
    "<p class='page-subtitle'>Three models compared on validation data, with the best model checked on the held-out test set.</p>",
    unsafe_allow_html=True,
)

with st.container(border=True):
    st.markdown("### Validation comparison")
    st.markdown(metric_table(validation), unsafe_allow_html=True)
    st.markdown("#### Best model on the test set")
    st.markdown(metric_tiles(test_metrics), unsafe_allow_html=True)

left, right = st.columns([1, 1])
with left:
    with st.container(border=True):
        st.markdown("### Confusion matrix · test set")
        st.markdown(confusion_tiles(confusion), unsafe_allow_html=True)
        st.caption("Rows show actual outcomes; columns show the model prediction.")
with right:
    with st.container(border=True):
        st.markdown("### ROC curve · test set")
        diagonal = pd.DataFrame({"false_positive_rate": [0, 1], "true_positive_rate": [0, 1]})
        curve = alt.Chart(roc_data).mark_line(color="#3A3F5C", strokeWidth=3).encode(
            x=alt.X("false_positive_rate:Q", title="False positive rate", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(grid=False, format=".0%")),
            y=alt.Y("true_positive_rate:Q", title="True positive rate", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(grid=False, format=".0%")),
            tooltip=[alt.Tooltip("false_positive_rate:Q", format=".3f"), alt.Tooltip("true_positive_rate:Q", format=".3f")],
        )
        baseline = alt.Chart(diagonal).mark_line(color="#B698A4", strokeDash=[5, 5], strokeWidth=1).encode(
            x="false_positive_rate:Q", y="true_positive_rate:Q"
        )
        chart = (baseline + curve).properties(height=250).configure(
            background="#FFFFFF"
        ).configure_view(fill="#FFFFFF", stroke=None).configure_axis(
            labelColor="#252B41", titleColor="#252B41"
        )
        st.altair_chart(chart, width="stretch")

with st.container(border=True):
    st.markdown("### Errors and reliability")
    buckets = error_data["by_lead_time"]
    highest = max(buckets, key=lambda item: item["false_negatives"])
    missed = highest["false_negatives"]
    actual = highest["actual_cancellations"]
    rate = highest["false_negative_rate"]
    st.markdown(
        f"The most missed cancellations were in the **{highest['lead_time_bucket']} lead-time bucket**: "
        f"{missed:,} of {actual:,} cancelled bookings were predicted to stay ({rate:.1%})."
    )
    st.caption("Scores are model scores, not calibrated probabilities. Results describe this held-out test set.")

with st.container(border=True):
    st.markdown("### Extra check · time shift")
    if time_shift:
        random_f1 = time_shift["random_split"]["f1"]
        time_f1 = time_shift["time_split"]["f1"]
        rows = [
            ("Random split", random_f1, "#3A3F5C"),
            ("Train 2015–2016, test 2017", time_f1, "#B698A4"),
        ]
        for label, value, color in rows:
            st.markdown(
                f'<div class="time-row"><span>{label}</span><div class="time-track">'
                f'<div class="time-fill" style="width:{value * 100:.2f}%;background:{color}"></div></div>'
                f'<b>{value:.3f}</b></div>',
                unsafe_allow_html=True,
            )
        difference = time_shift["f1_difference_time_minus_random"]
        st.caption(
            f"Same smaller Random Forest settings; preprocessing fit on each training split only. "
            f"F1 difference (time split minus random split): {difference:+.3f}."
        )
    else:
        st.info("Not available yet. Run scripts/time_shift_check.py to build this extra check.")

"""Show saved global and feature-level SHAP summaries."""
import pandas as pd
import altair as alt
import streamlit as st

from src.config import ROOT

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


@st.cache_data
def load_explanation_assets():
    """Read the SHAP summary files created before the app starts."""
    importance = pd.read_csv(ROOT / "assets" / "global_importance.csv")
    lead_time = pd.read_csv(ROOT / "assets" / "lead_time_shap.csv")
    adr = pd.read_csv(ROOT / "assets" / "adr_shap.csv")
    return importance, lead_time, adr


def label_for(feature):
    """Use a clear label for an original model feature."""
    return FEATURE_LABELS.get(feature, feature.replace("_", " ").capitalize())


def impact_summary(table, feature_label):
    """Compare average SHAP values in the lower and upper value ranges."""
    lower_cut = table["value"].median()
    lower = table.loc[table["value"] <= lower_cut, "shap_value"].mean()
    upper = table.loc[table["value"] > lower_cut, "shap_value"].mean()
    if pd.isna(lower) or pd.isna(upper):
        return f"The relationship for {feature_label.lower()} is not available in this sample."
    direction = "higher" if upper >= lower else "lower"
    return (
        f"For bookings in the upper half of {feature_label.lower()} values, the average SHAP value is "
        f"{direction} ({upper:+.3f}) than in the lower half ({lower:+.3f})."
    )


def effect_chart(table, x_title):
    """Draw the average SHAP effect across ten value groups."""
    data = table.copy()
    data["value_group"] = pd.qcut(data["value"], q=10, duplicates="drop")
    averaged = (
        data.groupby("value_group", observed=True)
        .agg(value=("value", "mean"), shap_value=("shap_value", "mean"))
        .reset_index(drop=True)
    )
    line = alt.Chart(averaged).mark_line(color="#3A3F5C", strokeWidth=3).encode(
        x=alt.X("value:Q", title=x_title, axis=alt.Axis(grid=False)),
        y=alt.Y("shap_value:Q", title="Mean SHAP value", axis=alt.Axis(grid=False)),
        tooltip=[alt.Tooltip("value:Q", title=x_title, format=".1f"), alt.Tooltip("shap_value:Q", title="Mean SHAP value", format=".3f")],
    )
    dots = alt.Chart(averaged).mark_circle(color="#3A3F5C", size=45).encode(
        x="value:Q", y="shap_value:Q", tooltip=["value:Q", "shap_value:Q"]
    )
    zero = alt.Chart(pd.DataFrame({"shap_value": [0]})).mark_rule(color="#D8C4CD", strokeWidth=1).encode(y="shap_value:Q")
    return (zero + line + dots).properties(height=260).configure(
        background="#FFFFFF"
    ).configure_view(fill="#FFFFFF", stroke=None).configure_axis(
        labelColor="#252B41", titleColor="#252B41"
    )


importance, lead_time_data, adr_data = load_explanation_assets()
lead_label = "Lead time"
adr_label = "Average daily rate"
st.title("Explainability")
st.markdown(
    "<p class='page-subtitle'>What drives the cancellation score, with a focus on lead time and price.</p>",
    unsafe_allow_html=True,
)

top_features = importance.head(6).copy()
maximum = float(top_features["mean_abs_shap"].max()) or 1
left, right = st.columns([1.1, 1])
with left:
    with st.container(border=True):
        st.markdown("### Most important features (SHAP)")
        st.caption("Mean absolute TreeSHAP values from a seeded 1,000-booking sample (approximate mode).")
        for index, row in top_features.reset_index(drop=True).iterrows():
            width = max(3, int(float(row["mean_abs_shap"]) / maximum * 100))
            color = "#3A3F5C" if index < 3 else "#B698A4"
            st.markdown(
                f'<div class="importance-row"><span>{label_for(row["feature"])}</span>'
                f'<div class="importance-track"><div class="importance-fill" style="width:{width}%;background:{color}"></div></div></div>',
                unsafe_allow_html=True,
            )
with right:
    with st.container(border=True):
        st.markdown("### In plain words")
        strongest_feature = label_for(top_features.iloc[0]["feature"]).lower()
        st.markdown(
            f"<div class='plain-copy'><p><strong>Overall:</strong> {strongest_feature} has the largest average absolute SHAP value in this sample.</p>"
            f"<p><strong>Lead time:</strong> {impact_summary(lead_time_data, lead_label)}</p>"
            f"<p><strong>Price:</strong> {impact_summary(adr_data, adr_label)}</p>"
            "<p><strong>Limits:</strong> SHAP describes how the model uses these inputs; it does not show what causes a cancellation.</p></div>",
            unsafe_allow_html=True,
        )

left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.markdown("### Lead time effect")
        st.altair_chart(effect_chart(lead_time_data, "Lead time (days)"), width="stretch")
with right:
    with st.container(border=True):
        st.markdown("### Price effect")
        st.altair_chart(effect_chart(adr_data, "Average daily rate (EUR)"), width="stretch")

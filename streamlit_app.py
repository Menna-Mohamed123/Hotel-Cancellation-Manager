"""BookSight entry point and six-page navigation."""
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="BookSight", page_icon="🏨", layout="wide")

style_path = ROOT / "assets" / "style.css"
st.markdown(f"<style>{style_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

pages = [
    st.Page("app_pages/dashboard.py", title="Dashboard", default=True),
    st.Page("app_pages/predict.py", title="Predict a Booking"),
    st.Page("app_pages/models.py", title="Models & Performance"),
    st.Page("app_pages/explainability.py", title="Explainability"),
    st.Page("app_pages/data_insights.py", title="Data Insights"),
    st.Page("app_pages/team.py", title="Our Team"),
]
selected_page = st.navigation(pages, position="hidden")

with st.sidebar:
    st.markdown(
        """<div class="brand-lockup">
        <svg class="brand-icon" viewBox="0 0 48 48" aria-hidden="true">
          <rect x="8" y="11" width="32" height="29" rx="5" fill="none" stroke="#FBF7F9" stroke-width="2.4"/>
          <path d="M16 7v8M32 7v8M9 19h30M18 28l4 4 9-9" fill="none" stroke="#FBF7F9" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
        <div class="brand">BookSight</div>
        <div class="tagline">Know which bookings will stay.</div>
        </div>""",
        unsafe_allow_html=True,
    )
    for page in pages:
        st.page_link(page, label=page.title, width="stretch")

selected_page.run()

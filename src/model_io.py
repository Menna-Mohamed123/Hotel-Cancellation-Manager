"""Load the saved BookSight prediction pipeline."""
import joblib
import streamlit as st

from src.config import ROOT


@st.cache_resource
def load_pipeline():
    """Load the combined preprocessor and classifier once per app session."""
    return joblib.load(ROOT / "models" / "booksight_pipeline.joblib")

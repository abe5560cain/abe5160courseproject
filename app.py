import streamlit as st

st.set_page_config(layout="wide", initial_sidebar_state="auto")

st.navigation([
    st.Page("pages/overview.py", title="Research Overview", default=True),
    st.Page("pages/nitrate_dashboard.py", title="Nitrate Dashboard", url_path="nitrate-dashboard"),
    st.Page("pages/2_Precipitation_ML.py", title="Precipitation ML", url_path="Precipitation_ML"),
]).run()

import streamlit as st

st.set_page_config(layout="wide", initial_sidebar_state="auto")
st.navigation([
    st.Page("pages/overview.py", title="Research Overview", default=True),
    st.Page("pages/unified_nitrate.py", title="Nitrate Modeling", url_path="nitrate-dashboard"),
]).run()

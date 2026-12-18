from __future__ import annotations

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import streamlit as st

from dashboard import state

st.set_page_config(
    page_title="Employee Seat Monitor",
    page_icon=":material/desk:",
    layout="wide",
    initial_sidebar_state="expanded",
)

state.ensure_state()

pages = {
    "Monitoring": [
        st.Page("app_pages/overview.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page("app_pages/monitor.py", title="Live & Video Monitor", icon=":material/videocam:"),
        st.Page("app_pages/seat_logs.py", title="Seat Timeline & Logs", icon=":material/view_timeline:"),
    ],
    "Performance & Insights": [
        st.Page("app_pages/performance.py", title="Performance Summary", icon=":material/analytics:"),
        st.Page("app_pages/heatmap.py", title="Floor & Seat Heatmap", icon=":material/local_fire_department:"),
        st.Page("app_pages/reports.py", title="Reports & Export", icon=":material/description:"),
    ],
    "Configuration": [
        st.Page("app_pages/employees.py", title="Employees & Seat Mapping", icon=":material/badge:"),
        st.Page("app_pages/settings.py", title="Settings & Seat Zones", icon=":material/settings:"),
    ],
}

pg = st.navigation(pages, position="sidebar")

with st.sidebar:
    if state.is_running():
        st.badge(f"Live · {st.session_state.get('source_label', '')}", icon=":material/sensors:", color="green")
        if st.button("Stop active session", icon=":material/stop:", width="stretch"):
            state.stop_source()
            st.rerun()
    else:
        st.caption("No active camera or video stream")

pg.run()

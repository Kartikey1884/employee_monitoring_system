from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

from dashboard import state
from reports.generator import ReportGenerator

st.title("Performance reports & exports")
st.caption("Export multi-criteria employee seat scorecards, hourly matrices, and interval audit logs")

db = state.get_database()
cfg = state.get_config_cached()
orch = state.get_orchestrator(create=False)

c1, c2 = st.columns([2, 1])
with c1:
    scope = st.segmented_control(
        "Report scope",
        ["Current live session", "Today", "Last 7 days", "Last 30 days", "Custom range"],
        default="Current live session" if orch is not None else "Today",
        key="rep_scope",
    )
with c2:
    denom_label = st.segmented_control(
        "Benchmark mode",
        ["Observed window", "Full shift target"],
        default="Observed window" if scope in ("Current live session", "Today") else "Full shift target",
        key="rep_denom",
    )

denom_mode = "shift" if denom_label == "Full shift target" else "observed"
today = datetime.now().date()
start_date, end_date = today, today
run_sid = None

if scope == "Current live session":
    if orch is not None:
        run_sid = orch.session_id
    else:
        st.info("No active live session; showing today's stored data.", icon=":material/info:")
elif scope == "Last 7 days":
    start_date = today - timedelta(days=6)
elif scope == "Last 30 days":
    start_date = today - timedelta(days=29)
elif scope == "Custom range":
    picked = st.date_input("Date range", value=(today - timedelta(days=6), today), key="rep_custom_dates")
    if isinstance(picked, (tuple, list)) and len(picked) == 2:
        start_date, end_date = picked[0], picked[1]
    elif isinstance(picked, (tuple, list)) and len(picked) == 1:
        start_date = end_date = picked[0]
    else:
        start_date = end_date = picked

try:
    gen = ReportGenerator(
        db,
        config=cfg,
        run_session_id=run_sid,
        start_date=start_date,
        end_date=end_date,
        denominator_mode=denom_mode,
    )
except Exception as exc:
    st.error(f"Could not gather report data: {exc}")
    st.stop()

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

with st.container(border=True):
    st.subheader("Generate & download")
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Build Excel (.xlsx)", icon=":material/table_view:", width="stretch"):
            st.session_state["_rep_xlsx"] = gen.build_excel()
        if st.session_state.get("_rep_xlsx"):
            st.download_button(
                "Download Excel",
                icon=":material/download:",
                data=st.session_state["_rep_xlsx"],
                file_name=f"seat_performance_{stamp}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )
    with b2:
        if st.button("Build PDF report", icon=":material/picture_as_pdf:", width="stretch"):
            st.session_state["_rep_pdf"] = gen.build_pdf()
        if st.session_state.get("_rep_pdf"):
            st.download_button(
                "Download PDF",
                icon=":material/download:",
                data=st.session_state["_rep_pdf"],
                file_name=f"seat_performance_{stamp}.pdf",
                mime="application/pdf",
                width="stretch",
            )
    with b3:
        if st.button("Save Excel + PDF to disk", icon=":material/save:", width="stretch"):
            pdf_path = gen.generate("pdf")
            xlsx_path = gen.generate("excel")
            st.success(f"Saved {pdf_path.name} and {xlsx_path.name}")

st.subheader("Executive summary preview")
st.dataframe(
    pd.DataFrame(gen.summary.as_rows(), columns=["Metric", "Value"]),
    hide_index=True,
)

scorecard_df = gen._data["scorecard"]
st.subheader("Employee scorecard preview")
if not scorecard_df.empty:
    st.dataframe(scorecard_df, hide_index=True)
    st.download_button(
        "Download scorecard CSV",
        icon=":material/download:",
        data=gen.build_csv("scorecard"),
        file_name=f"seat_scorecard_{stamp}.csv",
        mime="text/csv",
    )
else:
    st.caption("No seat scorecard rows available for this scope yet.")

intervals_df = gen._data["intervals"]
if not intervals_df.empty:
    with st.expander("Raw seat intervals preview", icon=":material/history:"):
        st.dataframe(intervals_df, hide_index=True, height=260)
        st.download_button(
            "Download intervals CSV",
            icon=":material/download:",
            data=gen.build_csv("intervals"),
            file_name=f"seat_intervals_{stamp}.csv",
            mime="text/csv",
        )

reports = db.get_reports(limit=20)
if reports:
    st.subheader("Saved reports history")
    st.dataframe(
        [
            {
                "Title": r.title,
                "Format": r.report_type.upper(),
                "File": r.file_path,
                "Generated": r.generated_at,
            }
            for r in reports
        ],
        hide_index=True,
    )

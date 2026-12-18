from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from analytics.seat_monitor import format_duration_hms
from dashboard import state
from dashboard.components.seat_charts import seat_timeline_gantt

st.title("Seat timeline & interval logs")
st.caption("Inspect exact clock intervals when employees were seated vs away from their workstation")

db = state.get_database()
orch = state.get_orchestrator(create=False)

scope = st.segmented_control(
    "Log scope",
    ["Current live session", "All stored history"],
    default="Current live session" if orch is not None else "All stored history",
    key="seat_logs_scope",
)

intervals_raw = []
if scope == "Current live session" and orch is not None:
    for iv in orch.seat_monitor.get_intervals():
        intervals_raw.append(
            {
                "seat_name": iv.seat_name,
                "employee_code": iv.employee_code or "—",
                "employee_name": iv.employee_name or iv.seat_name,
                "state": iv.state,
                "start_time": iv.start_time,
                "end_time": iv.end_time,
                "duration_seconds": iv.duration_seconds,
                "is_active": iv.is_active,
            }
        )
else:
    since_dt = None
    sel_day = st.date_input("Filter date", value=datetime.now().date(), key="seat_logs_date")
    rows = db.get_seat_sessions(
        since=datetime.combine(sel_day, datetime.min.time()),
        until=datetime.combine(sel_day, datetime.max.time()),
        limit=2000,
    )
    for r in rows:
        intervals_raw.append(
            {
                "seat_name": r.seat_name,
                "employee_code": r.employee_code or "—",
                "employee_name": r.employee_name or r.seat_name,
                "state": r.state,
                "start_time": r.start_time,
                "end_time": r.end_time or r.start_time,
                "duration_seconds": float(r.duration_seconds or 0.0),
                "is_active": bool(r.is_active),
            }
        )

if not intervals_raw:
    st.info(
        "No seat intervals recorded for this scope yet. Run a video or camera stream with configured seat zones.",
        icon=":material/view_timeline:",
    )
    st.stop()

df = pd.DataFrame(intervals_raw)
df["seat_label"] = df.apply(
    lambda r: f"{r['seat_name']} · {r['employee_name']}" if r["employee_name"] != r["seat_name"] else r["seat_name"],
    axis=1,
)
df["state_label"] = df["state"].map({"on_seat": "On seat", "away": "Away"}).fillna(df["state"])
df["duration_formatted"] = df["duration_seconds"].apply(format_duration_hms)
df["start_str"] = pd.to_datetime(df["start_time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
df["end_str"] = pd.to_datetime(df["end_time"]).dt.strftime("%Y-%m-%d %H:%M:%S")

f1, f2 = st.columns([2, 1])
with f1:
    seat_choices = sorted(df["seat_label"].unique().tolist())
    selected_seats = st.multiselect("Filter seats", seat_choices, default=seat_choices, key="seat_logs_filter_seat")
with f2:
    state_filter = st.pills(
        "States",
        ["On seat", "Away"],
        default=["On seat", "Away"],
        selection_mode="multi",
        key="seat_logs_filter_state",
    )

filtered = df[df["seat_label"].isin(selected_seats) & df["state_label"].isin(state_filter)]

if filtered.empty:
    st.warning("No matching seat intervals for the current filters.")
    st.stop()

st.subheader("On-seat vs away timeline")
gantt_df = filtered[filtered["duration_seconds"] > 0].copy()
if not gantt_df.empty:
    chart_height = max(240, min(620, 42 * gantt_df["seat_label"].nunique() + 60))
    st.altair_chart(seat_timeline_gantt(gantt_df, height=chart_height))
else:
    st.caption("Intervals will render on the timeline once elapsed duration exceeds 0s.")

st.subheader("Interval audit table")
display_df = filtered[
    ["seat_name", "employee_code", "employee_name", "state_label", "start_str", "end_str", "duration_formatted", "is_active"]
].rename(
    columns={
        "seat_name": "Seat",
        "employee_code": "Employee ID",
        "employee_name": "Employee",
        "state_label": "State",
        "start_str": "Start time",
        "end_str": "End time",
        "duration_formatted": "Duration",
        "is_active": "Active",
    }
)
st.dataframe(display_df, hide_index=True)

st.download_button(
    "Download seat intervals CSV",
    icon=":material/download:",
    data=display_df.to_csv(index=False).encode("utf-8"),
    file_name=f"seat_intervals_{datetime.now():%Y%m%d_%H%M%S}.csv",
    mime="text/csv",
)

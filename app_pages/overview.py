from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

from analytics.performance import PerformanceSummarizer
from analytics.seat_monitor import format_duration_hms
from dashboard import state
from dashboard.components.seat_charts import hourly_seat_heatmap

st.title("Seat monitoring overview")
st.caption("Real-time and daily summary of employee seat occupancy, utilization, and absence alerts")

db = state.get_database()
cfg = state.get_config_cached()
orch = state.get_orchestrator(create=False)
running = state.is_running()
src_label = st.session_state.get("source_label") or "No active source"

with st.container(horizontal=True, vertical_alignment="center"):
    if running:
        st.badge("Live", icon=":material/sensors:", color="green")
    else:
        st.badge("Idle", icon=":material/pause_circle:", color="gray")
    st.caption(f"Source: {src_label}")

today = datetime.now().date()
summarizer = PerformanceSummarizer(cfg)

if orch is not None:
    k = orch.metrics().kpis()
    seat_states = orch.seat_monitor.get_states()
    total_seats = int(k.get("total_seats", 0))
    occupied_seats = int(k.get("occupied_seats", 0))
    away_seats = int(k.get("away_seats", 0))
    avg_util = float(k.get("avg_utilization_pct", 0.0))
    total_on_s = float(k.get("total_on_seat_seconds", 0.0))
    alerts_list = orch.metrics().alerts
else:
    today_summary = summarizer.summarize_date_range(
        db, start_date=today, end_date=today, denominator_mode=cfg.seat_monitoring.denominator_mode
    )
    tk = today_summary["team_kpis"]
    seat_states = []
    total_seats = int(tk.get("total_seats", 0))
    occupied_seats = 0
    away_seats = 0
    avg_util = float(tk.get("avg_utilization_pct", 0.0))
    total_on_s = float(tk.get("total_on_seat_seconds", 0.0))
    alerts_list = [
        {"severity": a.severity, "message": a.message}
        for a in db.get_alerts(unacknowledged_only=True, limit=6)
    ]

# Daily utilization trend sparkline for KPI card
daily_rows = db.get_seat_daily_summaries(
    since_date=today - timedelta(days=13), until_date=today, limit=500
)
util_spark = []
if daily_rows:
    df_d = pd.DataFrame(
        [{"date": r.summary_date, "util": float(r.utilization_pct or 0.0)} for r in daily_rows]
    )
    util_spark = df_d.groupby("date")["util"].mean().round(1).tolist()

with st.container(horizontal=True):
    st.metric(
        "Seats occupied",
        f"{occupied_seats} / {total_seats}",
        delta=f"{(occupied_seats / total_seats * 100):.0f}% live" if total_seats else "No seats mapped",
        border=True,
    )
    st.metric(
        "Average seat utilization",
        f"{avg_util:.1f}%",
        delta=f"Target {cfg.seat_monitoring.target_utilization_pct:.0f}%",
        border=True,
        chart_data=util_spark if len(util_spark) >= 2 else None,
        chart_type="line",
    )
    st.metric(
        "Total on-seat time",
        format_duration_hms(total_on_s),
        delta="Live session" if orch is not None else "Today",
        border=True,
    )
    st.metric(
        "Away / active alerts",
        f"{away_seats} away · {len(alerts_list)} alerts",
        border=True,
    )

if total_seats == 0:
    st.info(
        "No seat zones configured yet. Open **Settings & Seat Zones** to draw seat polygons over your camera frame and assign employees.",
        icon=":material/info:",
    )

if seat_states:
    st.subheader("Live seat status")
    cols = st.columns(3)
    badge_color = {
        "on_seat": "green",
        "grace": "orange",
        "debounce": "blue",
        "away": "red",
        "unoccupied": "gray",
    }
    for idx, seat in enumerate(seat_states):
        with cols[idx % 3]:
            with st.container(border=True):
                top_l, top_r = st.columns([2, 1], vertical_alignment="center")
                top_l.markdown(f"**{seat.name}**")
                top_r.badge(seat.live_status_label, color=badge_color.get(seat.state, "gray"))
                st.caption(seat.display_label)
                m1, m2, m3 = st.columns(3)
                m1.metric("On seat", format_duration_hms(seat.total_on_seat_seconds))
                m2.metric("Away", format_duration_hms(seat.total_away_seconds))
                m3.metric("Util", f"{seat.utilization_pct:.0f}%")

col_left, col_right = st.columns([2, 1])
with col_left:
    st.subheader("Today's seat occupancy by hour")
    today_perf = summarizer.summarize_date_range(
        db, start_date=today, end_date=today, denominator_mode="observed"
    )
    hourly_rows = today_perf.get("hourly_matrix", [])
    if hourly_rows:
        st.altair_chart(hourly_seat_heatmap(hourly_rows, height=310))
    else:
        st.caption("No hourly seat occupancy recorded today yet. Start a camera or video in Live & Video Monitor.")

with col_right:
    st.subheader("Recent absence & system alerts")
    if alerts_list:
        for alert in alerts_list[:6]:
            sev = alert.get("severity", "info")
            msg = alert.get("message", "")
            if sev == "critical":
                st.error(msg, icon=":material/warning:")
            elif sev == "warning":
                st.warning(msg, icon=":material/schedule:")
            else:
                st.info(msg, icon=":material/info:")
    else:
        st.success("No active seat alerts.", icon=":material/check_circle:")

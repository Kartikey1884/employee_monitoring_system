from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

from analytics.performance import CriteriaWeights, PerformanceSummarizer
from analytics.seat_monitor import format_duration_hms
from dashboard import state
from dashboard.components.seat_charts import (
    criteria_breakdown_chart,
    daily_utilization_trend,
    hourly_seat_heatmap,
    on_seat_vs_away_bar,
)

st.title("Employee seat performance summary")
st.caption("Evaluate seat utilization, break compliance, focus continuity, and shift adherence across time windows")

db = state.get_database()
cfg = state.get_config_cached()
orch = state.get_orchestrator(create=False)
summarizer = PerformanceSummarizer(cfg)

c1, c2 = st.columns([2, 1])
with c1:
    horizon = st.segmented_control(
        "Time window",
        ["Current session", "Today", "Last 7 days", "Last 30 days", "Custom range"],
        default="Current session" if orch is not None else "Today",
        key="perf_horizon",
    )
with c2:
    denom_label = st.segmented_control(
        "Utilization benchmark",
        ["Observed window", "Full shift target"],
        default="Observed window" if horizon in ("Current session", "Today") else "Full shift target",
        key="perf_denom",
    )
denom_mode = "shift" if denom_label == "Full shift target" else "observed"

today = datetime.now().date()
start_date, end_date = today, today
if horizon == "Last 7 days":
    start_date = today - timedelta(days=6)
elif horizon == "Last 30 days":
    start_date = today - timedelta(days=29)
elif horizon == "Custom range":
    picked = st.date_input(
        "Select date range",
        value=(today - timedelta(days=6), today),
        key="perf_custom_dates",
    )
    if isinstance(picked, (tuple, list)) and len(picked) == 2:
        start_date, end_date = picked[0], picked[1]
    elif isinstance(picked, (tuple, list)) and len(picked) == 1:
        start_date = end_date = picked[0]
    else:
        start_date = end_date = picked

if horizon == "Current session":
    if orch is not None:
        summary = summarizer.summarize_live(orch.seat_monitor, denominator_mode=denom_mode)
        hourly_rows = db.get_seat_hourly_summaries(summary_date=today)
        summary["hourly_matrix"] = summarizer._aggregate_hourly(hourly_rows)
    else:
        summary = summarizer.summarize_date_range(
            db, start_date=today, end_date=today, denominator_mode=denom_mode, period_label="Today"
        )
else:
    summary = summarizer.summarize_date_range(
        db,
        start_date=start_date,
        end_date=end_date,
        denominator_mode=denom_mode,
        period_label=horizon,
    )

records = summary.get("records", [])
if not records:
    st.info(
        "No seat performance data available for this period yet. Map seat zones in **Settings & Seat Zones** and run Live & Video Monitor.",
        icon=":material/analytics:",
    )
    st.stop()

depts = sorted({r.department for r in records})
selected_depts = st.multiselect(
    "Filter by department", depts, default=depts, key="perf_dept_filter"
)
filtered_records = [r for r in records if r.department in selected_depts]
if not filtered_records:
    st.warning("No seats match the selected department filter.")
    st.stop()

# Recompute aggregate KPIs for filtered selection
pool = [r for r in filtered_records if r.observed_seconds > 0 or r.on_seat_seconds > 0] or filtered_records
avg_util = sum(r.utilization_pct for r in pool) / len(pool)
avg_score = sum(r.composite_score for r in pool) / len(pool)
total_on = sum(r.on_seat_seconds for r in filtered_records)
total_aw = sum(r.away_seconds for r in filtered_records)
meeting_n = sum(1 for r in pool if r.utilization_pct >= cfg.seat_monitoring.target_utilization_pct)

with st.container(horizontal=True):
    st.metric("Average utilization", f"{avg_util:.1f}%", delta=f"Target {cfg.seat_monitoring.target_utilization_pct:.0f}%", border=True)
    st.metric("Average score", f"{avg_score:.1f} / 100", border=True)
    st.metric("Total on-seat time", format_duration_hms(total_on), border=True)
    st.metric("Total away time", format_duration_hms(total_aw), border=True)
    st.metric("Seats meeting target", f"{meeting_n} / {len(filtered_records)}", border=True)

weights = CriteriaWeights.from_config(cfg).normalized(include_adherence=(denom_mode == "shift"))
st.caption(
    f"Scoring weights ({denom_label}): Utilization {weights['utilization']:.0%} · "
    f"Break compliance {weights['break_compliance']:.0%} · "
    f"Focus continuity {weights['focus_continuity']:.0%}"
    + (f" · Shift adherence {weights['shift_adherence']:.0%}" if weights["shift_adherence"] > 0 else "")
)

scorecard_rows = []
for r in filtered_records:
    scorecard_rows.append(
        {
            "Seat": r.seat_name,
            "Employee ID": r.employee_code or "—",
            "Employee": r.employee_name,
            "Department": r.department,
            "On-Seat": format_duration_hms(r.on_seat_seconds),
            "Away": format_duration_hms(r.away_seconds),
            "On-Seat (min)": round(r.on_seat_seconds / 60.0, 1),
            "Away (min)": round(r.away_seconds / 60.0, 1),
            "Utilization %": r.utilization_pct,
            "Breaks": r.break_count,
            "Longest Stretch": format_duration_hms(r.longest_stretch_seconds),
            "Util Score": r.score_utilization,
            "Break Score": r.score_break_compliance,
            "Focus Score": r.score_focus_continuity,
            "Adherence Score": r.score_shift_adherence,
            "Consistency %": r.consistency_pct,
            "Composite Score": r.composite_score,
            "Band": r.performance_band,
        }
    )
df_scores = pd.DataFrame(scorecard_rows)

tab_board, tab_trends, tab_drill = st.tabs(
    ["Scorecard & criteria", "Time trends & hourly matrix", "Employee drill-down"],
    on_change="rerun",
)

if tab_board.open:
    with tab_board:
        st.subheader("Multi-criteria leaderboard")
        disp_cols = [
            "Seat",
            "Employee ID",
            "Employee",
            "Department",
            "On-Seat",
            "Away",
            "Utilization %",
            "Breaks",
            "Longest Stretch",
            "Util Score",
            "Break Score",
            "Focus Score",
            "Consistency %",
            "Composite Score",
            "Band",
        ]
        st.dataframe(
            df_scores[disp_cols],
            column_config={
                "Utilization %": st.column_config.ProgressColumn("Utilization %", min_value=0, max_value=100, format="%.1f%%"),
                "Consistency %": st.column_config.ProgressColumn("Consistency %", min_value=0, max_value=100, format="%.0f%%"),
                "Composite Score": st.column_config.ProgressColumn("Composite Score", min_value=0, max_value=100, format="%.1f"),
            },
            hide_index=True,
        )

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("On-seat vs away time")
            st.altair_chart(on_seat_vs_away_bar(df_scores, height=320))
        with col_b:
            st.subheader("Criteria score breakdown")
            st.altair_chart(
                criteria_breakdown_chart(
                    df_scores, include_adherence=(denom_mode == "shift"), height=320
                )
            )

if tab_trends.open:
    with tab_trends:
        hourly_matrix = summary.get("hourly_matrix", [])
        if hourly_matrix:
            st.subheader("Seat occupancy by hour of day")
            st.altair_chart(hourly_seat_heatmap(hourly_matrix, height=320))
        else:
            st.caption("No hourly buckets recorded for this period yet.")

        daily_series = summary.get("daily_series", [])
        if daily_series:
            st.subheader("Daily utilization trend")
            df_daily = pd.DataFrame(daily_series)
            metric_choice = st.segmented_control(
                "Trend metric",
                ["Utilization %", "Composite score"],
                default="Utilization %",
                key="perf_trend_metric",
            )
            col_name = "utilization_pct" if metric_choice == "Utilization %" else "performance_score"
            st.altair_chart(
                daily_utilization_trend(
                    df_daily,
                    target_pct=cfg.seat_monitoring.target_utilization_pct if col_name == "utilization_pct" else 85.0,
                    metric_col=col_name,
                    y_title=metric_choice,
                    height=310,
                )
            )

        dept_summary = summary.get("department_summary", [])
        if dept_summary:
            st.subheader("Department comparison")
            st.dataframe(
                pd.DataFrame(dept_summary).rename(
                    columns={
                        "department": "Department",
                        "seats": "Seats",
                        "total_on_seat_hours": "On-Seat (hrs)",
                        "total_away_hours": "Away (hrs)",
                        "avg_utilization_pct": "Avg Utilization %",
                        "avg_score": "Avg Score",
                    }
                ),
                hide_index=True,
            )

if tab_drill.open:
    with tab_drill:
        seat_options = [r.seat_name for r in filtered_records]
        chosen_seat = st.selectbox(
            "Select employee / seat",
            seat_options,
            format_func=lambda s: next(
                (f"{r.employee_name} ({r.seat_name})" for r in filtered_records if r.seat_name == s),
                s,
            ),
            key="perf_drill_select",
        )
        rec = next(r for r in filtered_records if r.seat_name == chosen_seat)

        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader(f"{rec.employee_name} · {rec.seat_name}")
            st.badge(f"{rec.performance_band} ({rec.composite_score:.1f}/100)", color=rec.band_color)

        with st.container(horizontal=True):
            st.metric("Utilization", f"{rec.utilization_pct:.1f}%", delta=f"Score {rec.score_utilization:.0f}", border=True)
            st.metric("Break compliance", f"{rec.score_break_compliance:.0f}/100", delta=f"{rec.break_count} breaks", border=True)
            st.metric("Focus continuity", f"{rec.score_focus_continuity:.0f}/100", delta=f"Max {format_duration_hms(rec.longest_stretch_seconds)}", border=True)
            if rec.score_shift_adherence is not None:
                st.metric("Shift adherence", f"{rec.score_shift_adherence:.0f}/100", delta=f"Late {rec.late_minutes:.0f}m", border=True)
            else:
                st.metric("Consistency", f"{rec.consistency_pct:.0f}%", delta=f"{rec.days_active}/{rec.scheduled_days} days", border=True)

        d1, d2 = st.columns(2)
        with d1:
            with st.container(border=True):
                st.markdown("**Time & break details**")
                st.write(f"- On-seat total: **{format_duration_hms(rec.on_seat_seconds)}**")
                st.write(f"- Away total: **{format_duration_hms(rec.away_seconds)}**")
                st.write(f"- Allowed break budget: **{format_duration_hms(rec.allowed_break_seconds)}**")
                st.write(f"- Over-budget away: **{format_duration_hms(rec.over_budget_break_seconds)}**")
                st.write(f"- Average / longest break: **{format_duration_hms(rec.avg_break_seconds)}** / **{format_duration_hms(rec.longest_away_seconds)}**")
        with d2:
            with st.container(border=True):
                st.markdown("**Focus & shift schedule details**")
                st.write(f"- Longest uninterrupted stretch: **{format_duration_hms(rec.longest_stretch_seconds)}**")
                st.write(f"- Average sitting block: **{format_duration_hms(rec.avg_stretch_seconds)}**")
                st.write(f"- Deep focus blocks (≥{cfg.seat_monitoring.focus_block_minutes:.0f}m): **{rec.focus_blocks_count}**")
                st.write(f"- Interruptions / hour: **{rec.interruptions_per_hour:.2f}**")
                first_str = rec.first_seated_at.strftime("%H:%M:%S") if rec.first_seated_at else "—"
                last_str = rec.last_seated_at.strftime("%H:%M:%S") if rec.last_seated_at else "—"
                st.write(f"- First / last seated: **{first_str}** / **{last_str}**")

        # Individual historical trend if available
        daily_series = summary.get("daily_series", [])
        if daily_series:
            emp_daily = [d for d in daily_series if d["seat_name"] == rec.seat_name]
            if emp_daily:
                st.subheader("Daily utilization history")
                st.altair_chart(
                    daily_utilization_trend(
                        pd.DataFrame(emp_daily),
                        target_pct=cfg.seat_monitoring.target_utilization_pct,
                        height=250,
                    )
                )

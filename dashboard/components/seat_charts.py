from __future__ import annotations

from typing import List, Optional

import altair as alt
import pandas as pd


def hourly_seat_heatmap(hourly_rows: List[dict], height: int = 320) -> alt.Chart:
    """Render a Seat x Hour occupancy heatmap colored by on-seat minutes."""
    df = pd.DataFrame(hourly_rows)
    return (
        alt.Chart(df)
        .mark_rect(cornerRadius=3)
        .encode(
            x=alt.X("hour_label:O", title="Hour of day", sort=None),
            y=alt.Y("employee_name:N", title="Employee / seat"),
            color=alt.Color(
                "on_seat_minutes:Q",
                title="On-seat (min)",
                scale=alt.Scale(scheme="viridis", domain=[0, 60]),
            ),
            tooltip=[
                alt.Tooltip("seat_name:N", title="Seat"),
                alt.Tooltip("employee_name:N", title="Employee"),
                alt.Tooltip("hour_label:O", title="Hour"),
                alt.Tooltip("on_seat_minutes:Q", title="On-seat (min)", format=".1f"),
                alt.Tooltip("away_minutes:Q", title="Away (min)", format=".1f"),
                alt.Tooltip("occupancy_pct:Q", title="Occupancy %", format=".1f"),
            ],
        )
        .properties(height=height)
    )


def seat_timeline_gantt(intervals_df: pd.DataFrame, height: int = 340) -> alt.Chart:
    """Render horizontal Gantt swimlanes of on-seat vs away intervals."""
    return (
        alt.Chart(intervals_df)
        .mark_bar(cornerRadius=4, height=18)
        .encode(
            x=alt.X("start_time:T", title="Time"),
            x2="end_time:T",
            y=alt.Y("seat_label:N", title="Seat / employee"),
            color=alt.Color(
                "state_label:N",
                title="State",
                scale=alt.Scale(
                    domain=["On seat", "Away"],
                    range=["#00B894", "#FF7675"],
                ),
            ),
            tooltip=[
                alt.Tooltip("seat_label:N", title="Seat"),
                alt.Tooltip("state_label:N", title="State"),
                alt.Tooltip("start_str:N", title="Start"),
                alt.Tooltip("end_str:N", title="End"),
                alt.Tooltip("duration_formatted:N", title="Duration"),
            ],
        )
        .properties(height=height)
    )


def on_seat_vs_away_bar(scorecard_df: pd.DataFrame, height: int = 320) -> alt.Chart:
    """Render stacked bar chart of On-Seat vs Away minutes per employee/seat."""
    melted = scorecard_df.melt(
        id_vars=["Employee", "Seat"],
        value_vars=["On-Seat (min)", "Away (min)"],
        var_name="Category",
        value_name="Minutes",
    )
    return (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Employee:N", title="Employee / seat", sort="-y"),
            y=alt.Y("Minutes:Q", title="Minutes"),
            color=alt.Color(
                "Category:N",
                scale=alt.Scale(
                    domain=["On-Seat (min)", "Away (min)"],
                    range=["#00B894", "#FF7675"],
                ),
            ),
            tooltip=[
                alt.Tooltip("Employee:N", title="Employee"),
                alt.Tooltip("Seat:N", title="Seat"),
                alt.Tooltip("Category:N", title="Category"),
                alt.Tooltip("Minutes:Q", title="Minutes", format=".1f"),
            ],
        )
        .properties(height=height)
    )


def criteria_breakdown_chart(
    scorecard_df: pd.DataFrame,
    include_adherence: bool = True,
    height: int = 320,
) -> alt.Chart:
    """Render grouped comparison across performance scoring criteria."""
    cols = ["Util Score", "Break Score", "Focus Score"]
    if include_adherence and "Adherence Score" in scorecard_df.columns:
        cols.append("Adherence Score")

    melted = scorecard_df.melt(
        id_vars=["Employee"],
        value_vars=cols,
        var_name="Criterion",
        value_name="Score",
    ).dropna(subset=["Score"])

    return (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Employee:N", title="Employee / seat"),
            xOffset="Criterion:N",
            y=alt.Y("Score:Q", title="Score (0-100)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("Criterion:N", title="Criterion"),
            tooltip=[
                alt.Tooltip("Employee:N", title="Employee"),
                alt.Tooltip("Criterion:N", title="Criterion"),
                alt.Tooltip("Score:Q", title="Score", format=".1f"),
            ],
        )
        .properties(height=height)
    )


def daily_utilization_trend(
    daily_df: pd.DataFrame,
    target_pct: Optional[float] = 85.0,
    metric_col: str = "utilization_pct",
    y_title: str = "Seat utilization (%)",
    height: int = 300,
) -> alt.Chart:
    """Render multi-line daily seat performance trend with optional target rule."""
    base = (
        alt.Chart(daily_df)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("date:T", title="Date"),
            y=alt.Y(f"{metric_col}:Q", title=y_title, scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("employee_name:N", title="Employee / seat"),
            tooltip=[
                alt.Tooltip("date:T", title="Date"),
                alt.Tooltip("employee_name:N", title="Employee"),
                alt.Tooltip("seat_name:N", title="Seat"),
                alt.Tooltip("utilization_pct:Q", title="Utilization %", format=".1f"),
                alt.Tooltip("performance_score:Q", title="Composite Score", format=".1f"),
                alt.Tooltip("on_seat_hours:Q", title="On-Seat (hrs)", format=".2f"),
                alt.Tooltip("away_hours:Q", title="Away (hrs)", format=".2f"),
            ],
        )
    )
    if target_pct is not None:
        rule = (
            alt.Chart(pd.DataFrame({"target": [float(target_pct)]}))
            .mark_rule(strokeDash=[5, 4], color="#FDCB6E", strokeWidth=1.5)
            .encode(y="target:Q")
        )
        return (base + rule).properties(height=height)
    return base.properties(height=height)

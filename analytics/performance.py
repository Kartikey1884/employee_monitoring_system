from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time as dt_time, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

from analytics.seat_monitor import (
    STATE_AWAY,
    STATE_ON_SEAT,
    SeatZoneMonitor,
    format_duration_hms,
    parse_hhmm,
    scheduled_shift_seconds,
)
from config import Config, get_config


@dataclass
class CriteriaWeights:
    utilization: float = 0.50
    break_compliance: float = 0.25
    focus_continuity: float = 0.15
    shift_adherence: float = 0.10

    @classmethod
    def from_config(cls, config: Optional[Config] = None) -> "CriteriaWeights":
        cfg = (config or get_config()).seat_monitoring
        return cls(
            utilization=max(0.0, float(cfg.weight_utilization)),
            break_compliance=max(0.0, float(cfg.weight_break_compliance)),
            focus_continuity=max(0.0, float(cfg.weight_focus_continuity)),
            shift_adherence=max(0.0, float(cfg.weight_shift_adherence)),
        )

    def normalized(self, include_adherence: bool = True) -> Dict[str, float]:
        raw = {
            "utilization": self.utilization,
            "break_compliance": self.break_compliance,
            "focus_continuity": self.focus_continuity,
            "shift_adherence": self.shift_adherence if include_adherence else 0.0,
        }
        total = sum(raw.values())
        if total <= 0:
            if include_adherence:
                return {
                    "utilization": 0.50,
                    "break_compliance": 0.25,
                    "focus_continuity": 0.15,
                    "shift_adherence": 0.10,
                }
            return {
                "utilization": 0.55,
                "break_compliance": 0.28,
                "focus_continuity": 0.17,
                "shift_adherence": 0.0,
            }
        return {k: v / total for k, v in raw.items()}


def band_for_score(score: float) -> Tuple[str, str]:
    if score >= 85.0:
        return "High", "green"
    if score >= 70.0:
        return "On Track", "blue"
    if score >= 50.0:
        return "Needs Review", "orange"
    return "Low Presence", "red"


def compute_punctuality_minutes(
    first_seated_at: Optional[datetime],
    last_seated_at: Optional[datetime],
    shift_start: str,
    shift_end: str,
    grace_minutes: float = 10.0,
) -> Tuple[float, float]:
    """Return (late_minutes, early_exit_minutes) relative to shift boundaries."""
    if first_seated_at is None:
        return 0.0, 0.0

    day = first_seated_at.date()
    st_t = parse_hhmm(shift_start, (9, 30))
    en_t = parse_hhmm(shift_end, (18, 30))
    sched_start = datetime.combine(day, st_t)
    sched_end = datetime.combine(day, en_t)
    if sched_end <= sched_start:
        sched_end += timedelta(days=1)

    late_raw = (first_seated_at - sched_start).total_seconds() / 60.0
    late_min = max(0.0, late_raw - max(0.0, grace_minutes))

    early_min = 0.0
    if last_seated_at is not None:
        early_raw = (sched_end - last_seated_at).total_seconds() / 60.0
        early_min = max(0.0, early_raw - max(0.0, grace_minutes))

    return round(late_min, 1), round(early_min, 1)


def compute_criteria_scores(
    *,
    on_seat_seconds: float,
    away_seconds: float,
    observed_seconds: float,
    scheduled_seconds: float,
    break_count: int,
    longest_stretch_seconds: float,
    longest_away_seconds: float = 0.0,
    on_seat_sessions_count: int = 1,
    first_seated_at: Optional[datetime] = None,
    last_seated_at: Optional[datetime] = None,
    shift_start: str = "09:30",
    shift_end: str = "18:30",
    target_utilization_pct: float = 85.0,
    allowed_break_minutes: float = 45.0,
    days_count: int = 1,
    config: Optional[Config] = None,
    denominator_mode: str = "observed",
    late_minutes_override: Optional[float] = None,
    early_exit_minutes_override: Optional[float] = None,
) -> Dict[str, Any]:
    cfg = config or get_config()
    scfg = cfg.seat_monitoring
    days = max(1, int(days_count))

    on_s = max(0.0, float(on_seat_seconds))
    aw_s = max(0.0, float(away_seconds))
    obs_s = max(0.0, float(observed_seconds), on_s + aw_s)
    sched_total = max(60.0, float(scheduled_seconds)) * days

    use_shift = (denominator_mode or scfg.denominator_mode).lower() == "shift"
    denom = sched_total if use_shift else obs_s
    target_sec = denom * (max(1.0, float(target_utilization_pct)) / 100.0)
    utilization_pct = min(100.0, (on_s / denom) * 100.0) if denom > 0 else 0.0

    score_util = min(
        100.0, (utilization_pct / max(1.0, float(target_utilization_pct))) * 100.0
    )

    base_break_sec = max(60.0, float(allowed_break_minutes) * 60.0) * days
    if use_shift:
        allowed_break_sec = base_break_sec
    else:
        ratio = denom / max(60.0, sched_total)
        allowed_break_sec = max(60.0, base_break_sec * ratio)

    over_break_sec = max(0.0, aw_s - allowed_break_sec)
    if aw_s <= 0.0:
        score_break = 100.0
    else:
        score_break = max(0.0, 100.0 - (over_break_sec / max(60.0, allowed_break_sec)) * 100.0)

    sessions_n = max(1, int(on_seat_sessions_count))
    avg_stretch_sec = (on_s / sessions_n) if on_s > 0 else 0.0
    focus_target_sec = max(60.0, float(scfg.focus_block_minutes) * 60.0)
    if on_s <= 0.0:
        score_focus = 0.0
    else:
        avg_part = min(100.0, (avg_stretch_sec / focus_target_sec) * 100.0)
        max_part = min(100.0, (longest_stretch_seconds / (2.0 * focus_target_sec)) * 100.0)
        score_focus = min(100.0, 0.60 * avg_part + 0.40 * max_part)

    if late_minutes_override is not None and early_exit_minutes_override is not None:
        late_min = max(0.0, float(late_minutes_override))
        early_min = max(0.0, float(early_exit_minutes_override))
    else:
        late_min, early_min = compute_punctuality_minutes(
            first_seated_at,
            last_seated_at,
            shift_start=shift_start,
            shift_end=shift_end,
            grace_minutes=float(scfg.late_arrival_grace_minutes),
        )

    include_adherence = use_shift and (first_seated_at is not None or late_minutes_override is not None)
    score_adherence: Optional[float] = None
    if include_adherence:
        score_adherence = max(0.0, 100.0 - 2.0 * (late_min + early_min))

    weights = CriteriaWeights.from_config(cfg).normalized(include_adherence=include_adherence)
    composite = (
        weights["utilization"] * score_util
        + weights["break_compliance"] * score_break
        + weights["focus_continuity"] * score_focus
        + weights["shift_adherence"] * (score_adherence if score_adherence is not None else 0.0)
    )
    composite = round(max(0.0, min(100.0, composite)), 1)
    band, band_color = band_for_score(composite)

    return {
        "denominator_seconds": round(denom, 1),
        "target_seconds": round(target_sec, 1),
        "gap_seconds": round(on_s - target_sec, 1),
        "utilization_pct": round(utilization_pct, 1),
        "allowed_break_seconds": round(allowed_break_sec, 1),
        "over_budget_break_seconds": round(over_break_sec, 1),
        "avg_stretch_seconds": round(avg_stretch_sec, 1),
        "avg_break_seconds": round((aw_s / max(1, break_count)) if break_count > 0 else 0.0, 1),
        "late_minutes": round(late_min, 1),
        "early_exit_minutes": round(early_min, 1),
        "score_utilization": round(score_util, 1),
        "score_break_compliance": round(score_break, 1),
        "score_focus_continuity": round(score_focus, 1),
        "score_shift_adherence": round(score_adherence, 1) if score_adherence is not None else None,
        "composite_score": composite,
        "performance_band": band,
        "band_color": band_color,
    }


@dataclass
class SeatPerformanceRecord:
    seat_name: str
    employee_code: Optional[str]
    employee_name: str
    department: str
    live_status: str
    period_label: str
    days_active: int
    scheduled_days: int
    on_seat_seconds: float
    away_seconds: float
    observed_seconds: float
    scheduled_seconds: float
    target_seconds: float
    gap_seconds: float
    utilization_pct: float
    break_count: int
    avg_break_seconds: float
    longest_away_seconds: float
    allowed_break_seconds: float
    over_budget_break_seconds: float
    longest_stretch_seconds: float
    avg_stretch_seconds: float
    focus_blocks_count: int
    interruptions_per_hour: float
    first_seated_at: Optional[datetime]
    last_seated_at: Optional[datetime]
    late_minutes: float
    early_exit_minutes: float
    consistency_pct: float
    daily_util_std: float
    score_utilization: float
    score_break_compliance: float
    score_focus_continuity: float
    score_shift_adherence: Optional[float]
    composite_score: float
    performance_band: str
    band_color: str

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["on_seat_formatted"] = format_duration_hms(self.on_seat_seconds)
        d["away_formatted"] = format_duration_hms(self.away_seconds)
        d["longest_stretch_formatted"] = format_duration_hms(self.longest_stretch_seconds)
        d["longest_away_formatted"] = format_duration_hms(self.longest_away_seconds)
        d["avg_break_formatted"] = format_duration_hms(self.avg_break_seconds)
        d["gap_formatted"] = (
            f"+{format_duration_hms(self.gap_seconds)}"
            if self.gap_seconds >= 0
            else f"-{format_duration_hms(abs(self.gap_seconds))}"
        )
        return d


class PerformanceSummarizer:
    """Computes multi-criteria and multi-timeframe employee seat performance summaries."""

    def __init__(self, config: Optional[Config] = None) -> None:
        self.config = config or get_config()
        self.scfg = self.config.seat_monitoring

    def summarize_live(
        self,
        seat_monitor: SeatZoneMonitor,
        denominator_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        mode = denominator_mode or self.scfg.denominator_mode
        focus_min_sec = float(self.scfg.focus_block_minutes) * 60.0
        records: List[SeatPerformanceRecord] = []

        for seat in seat_monitor.get_states():
            on_intervals = [iv for iv in seat.intervals if iv.state == STATE_ON_SEAT]
            focus_blocks = sum(1 for iv in on_intervals if iv.duration_seconds >= focus_min_sec)
            sched_sec = scheduled_shift_seconds(
                seat.shift_start, seat.shift_end, seat.unpaid_break_minutes
            )
            scores = compute_criteria_scores(
                on_seat_seconds=seat.total_on_seat_seconds,
                away_seconds=seat.total_away_seconds,
                observed_seconds=seat.observed_seconds,
                scheduled_seconds=sched_sec,
                break_count=seat.break_count,
                longest_stretch_seconds=seat.longest_stretch_seconds,
                longest_away_seconds=seat.longest_away_seconds,
                on_seat_sessions_count=max(1, len(on_intervals)),
                first_seated_at=seat.first_seated_at,
                last_seated_at=seat.last_seated_at,
                shift_start=seat.shift_start,
                shift_end=seat.shift_end,
                target_utilization_pct=seat.target_utilization_pct,
                allowed_break_minutes=seat.allowed_break_minutes,
                days_count=1,
                config=self.config,
                denominator_mode=mode,
            )
            hours_obs = max(1 / 60.0, scores["denominator_seconds"] / 3600.0)
            records.append(
                SeatPerformanceRecord(
                    seat_name=seat.name,
                    employee_code=seat.employee_code,
                    employee_name=seat.employee_name or seat.name,
                    department=seat.department or "General",
                    live_status=seat.live_status_label,
                    period_label="Current session",
                    days_active=1 if seat.total_on_seat_seconds > 0 else 0,
                    scheduled_days=1,
                    on_seat_seconds=round(seat.total_on_seat_seconds, 1),
                    away_seconds=round(seat.total_away_seconds, 1),
                    observed_seconds=round(seat.observed_seconds, 1),
                    scheduled_seconds=round(sched_sec, 1),
                    target_seconds=scores["target_seconds"],
                    gap_seconds=scores["gap_seconds"],
                    utilization_pct=scores["utilization_pct"],
                    break_count=seat.break_count,
                    avg_break_seconds=scores["avg_break_seconds"],
                    longest_away_seconds=round(seat.longest_away_seconds, 1),
                    allowed_break_seconds=scores["allowed_break_seconds"],
                    over_budget_break_seconds=scores["over_budget_break_seconds"],
                    longest_stretch_seconds=round(seat.longest_stretch_seconds, 1),
                    avg_stretch_seconds=scores["avg_stretch_seconds"],
                    focus_blocks_count=focus_blocks,
                    interruptions_per_hour=round(seat.break_count / hours_obs, 2),
                    first_seated_at=seat.first_seated_at,
                    last_seated_at=seat.last_seated_at,
                    late_minutes=scores["late_minutes"],
                    early_exit_minutes=scores["early_exit_minutes"],
                    consistency_pct=100.0 if scores["utilization_pct"] >= seat.target_utilization_pct else 0.0,
                    daily_util_std=0.0,
                    score_utilization=scores["score_utilization"],
                    score_break_compliance=scores["score_break_compliance"],
                    score_focus_continuity=scores["score_focus_continuity"],
                    score_shift_adherence=scores["score_shift_adherence"],
                    composite_score=scores["composite_score"],
                    performance_band=scores["performance_band"],
                    band_color=scores["band_color"],
                )
            )

        records.sort(key=lambda r: (r.composite_score, r.utilization_pct), reverse=True)
        return self._bundle_summary(records=records, period_label="Current session")

    def summarize_run_session(
        self,
        db: Any,
        run_session_id: str,
        denominator_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        mode = denominator_mode or self.scfg.denominator_mode
        sessions = db.get_seat_sessions(run_session_id=run_session_id, limit=5000)
        seat_meta = self._load_seat_meta_map(db)
        return self._summarize_from_intervals(
            sessions, seat_meta=seat_meta, period_label=f"Session {run_session_id}", denominator_mode=mode
        )

    def summarize_date_range(
        self,
        db: Any,
        *,
        start_date: date,
        end_date: date,
        denominator_mode: Optional[str] = None,
        period_label: Optional[str] = None,
    ) -> Dict[str, Any]:
        mode = denominator_mode or ("observed" if start_date == end_date else "shift")
        label = period_label or (
            start_date.strftime("%Y-%m-%d")
            if start_date == end_date
            else f"{start_date:%Y-%m-%d} to {end_date:%Y-%m-%d}"
        )
        daily_rows = db.get_seat_daily_summaries(
            since_date=start_date, until_date=end_date, limit=5000
        )
        hourly_rows = db.get_seat_hourly_summaries(
            since_date=start_date, until_date=end_date
        )
        since_dt = datetime.combine(start_date, dt_time.min)
        until_dt = datetime.combine(end_date, dt_time.max)
        interval_rows = db.get_seat_sessions(since=since_dt, until=until_dt, limit=10000)

        seat_meta = self._load_seat_meta_map(db)
        focus_min_sec = float(self.scfg.focus_block_minutes) * 60.0

        by_seat_daily: Dict[str, List[Any]] = defaultdict(list)
        for row in daily_rows:
            by_seat_daily[row.seat_name].append(row)

        by_seat_intervals: Dict[str, List[Any]] = defaultdict(list)
        for iv in interval_rows:
            by_seat_intervals[iv.seat_name].append(iv)

        all_seat_names = sorted(set(seat_meta.keys()) | set(by_seat_daily.keys()))
        total_span_days = max(1, (end_date - start_date).days + 1)

        records: List[SeatPerformanceRecord] = []
        for sname in all_seat_names:
            meta = seat_meta.get(sname, {})
            drows = by_seat_daily.get(sname, [])
            ivs = by_seat_intervals.get(sname, [])

            emp_code = meta.get("employee_code") or (drows[0].employee_code if drows else None)
            emp_name = (
                meta.get("employee_name")
                or (drows[0].employee_name if drows else "")
                or sname
            )
            dept = meta.get("department") or (drows[0].department if drows else None) or "General"
            shift_start = str(meta.get("shift_start", self.scfg.default_shift_start))
            shift_end = str(meta.get("shift_end", self.scfg.default_shift_end))
            unpaid = float(meta.get("unpaid_break_minutes", self.scfg.unpaid_break_minutes))
            target_pct = float(meta.get("target_utilization_pct", self.scfg.target_utilization_pct))
            allowed_brk = float(meta.get("allowed_break_minutes", self.scfg.allowed_break_minutes))

            on_seat_sec = sum(float(r.on_seat_seconds or 0.0) for r in drows)
            away_sec = sum(float(r.away_seconds or 0.0) for r in drows)
            observed_sec = sum(float(r.observed_seconds or 0.0) for r in drows)
            breaks = sum(int(r.break_count or 0) for r in drows)
            longest_stretch = max((float(r.longest_stretch_seconds or 0.0) for r in drows), default=0.0)
            longest_away = max((float(r.longest_away_seconds or 0.0) for r in drows), default=0.0)
            days_active = sum(1 for r in drows if float(r.on_seat_seconds or 0.0) > 0)

            on_ivs = [iv for iv in ivs if iv.state == STATE_ON_SEAT]
            focus_blocks = sum(1 for iv in on_ivs if float(iv.duration_seconds or 0.0) >= focus_min_sec)
            first_seated = min(
                (r.first_seated_at for r in drows if r.first_seated_at is not None), default=None
            )
            last_seated = max(
                (r.last_seated_at for r in drows if r.last_seated_at is not None), default=None
            )
            avg_late = (
                sum(float(r.late_minutes or 0.0) for r in drows) / len(drows) if drows else 0.0
            )
            avg_early = (
                sum(float(r.early_exit_minutes or 0.0) for r in drows) / len(drows) if drows else 0.0
            )

            sched_sec = scheduled_shift_seconds(shift_start, shift_end, unpaid)
            eff_days = max(1, len(drows)) if drows else total_span_days
            scores = compute_criteria_scores(
                on_seat_seconds=on_seat_sec,
                away_seconds=away_sec,
                observed_seconds=observed_sec,
                scheduled_seconds=sched_sec,
                break_count=breaks,
                longest_stretch_seconds=longest_stretch,
                longest_away_seconds=longest_away,
                on_seat_sessions_count=max(1, len(on_ivs)),
                first_seated_at=first_seated,
                last_seated_at=last_seated,
                shift_start=shift_start,
                shift_end=shift_end,
                target_utilization_pct=target_pct,
                allowed_break_minutes=allowed_brk,
                days_count=eff_days,
                config=self.config,
                denominator_mode=mode,
                late_minutes_override=avg_late if drows else None,
                early_exit_minutes_override=avg_early if drows else None,
            )

            day_utils = [float(r.utilization_pct or 0.0) for r in drows]
            if day_utils:
                mean_u = sum(day_utils) / len(day_utils)
                std_u = math.sqrt(sum((u - mean_u) ** 2 for u in day_utils) / len(day_utils))
                days_on_target = sum(1 for u in day_utils if u >= target_pct)
                consistency = (days_on_target / len(day_utils)) * 100.0
            else:
                std_u = 0.0
                consistency = 0.0

            hours_obs = max(1 / 60.0, scores["denominator_seconds"] / 3600.0)
            records.append(
                SeatPerformanceRecord(
                    seat_name=sname,
                    employee_code=emp_code,
                    employee_name=emp_name,
                    department=dept,
                    live_status="Tracked" if days_active > 0 else "No data",
                    period_label=label,
                    days_active=days_active,
                    scheduled_days=eff_days,
                    on_seat_seconds=round(on_seat_sec, 1),
                    away_seconds=round(away_sec, 1),
                    observed_seconds=round(observed_sec, 1),
                    scheduled_seconds=round(sched_sec * eff_days, 1),
                    target_seconds=scores["target_seconds"],
                    gap_seconds=scores["gap_seconds"],
                    utilization_pct=scores["utilization_pct"],
                    break_count=breaks,
                    avg_break_seconds=scores["avg_break_seconds"],
                    longest_away_seconds=round(longest_away, 1),
                    allowed_break_seconds=scores["allowed_break_seconds"],
                    over_budget_break_seconds=scores["over_budget_break_seconds"],
                    longest_stretch_seconds=round(longest_stretch, 1),
                    avg_stretch_seconds=scores["avg_stretch_seconds"],
                    focus_blocks_count=focus_blocks,
                    interruptions_per_hour=round(breaks / hours_obs, 2),
                    first_seated_at=first_seated,
                    last_seated_at=last_seated,
                    late_minutes=round(avg_late, 1),
                    early_exit_minutes=round(avg_early, 1),
                    consistency_pct=round(consistency, 1),
                    daily_util_std=round(std_u, 1),
                    score_utilization=scores["score_utilization"],
                    score_break_compliance=scores["score_break_compliance"],
                    score_focus_continuity=scores["score_focus_continuity"],
                    score_shift_adherence=scores["score_shift_adherence"],
                    composite_score=scores["composite_score"],
                    performance_band=scores["performance_band"],
                    band_color=scores["band_color"],
                )
            )

        records.sort(key=lambda r: (r.composite_score, r.utilization_pct), reverse=True)
        bundle = self._bundle_summary(records=records, period_label=label)
        bundle["daily_series"] = [
            {
                "date": r.summary_date,
                "seat_name": r.seat_name,
                "employee_name": r.employee_name or r.seat_name,
                "department": r.department or "General",
                "on_seat_hours": round((r.on_seat_seconds or 0.0) / 3600.0, 2),
                "away_hours": round((r.away_seconds or 0.0) / 3600.0, 2),
                "utilization_pct": round(float(r.utilization_pct or 0.0), 1),
                "performance_score": round(float(r.performance_score or 0.0), 1),
            }
            for r in sorted(daily_rows, key=lambda x: (x.summary_date, x.seat_name))
        ]
        bundle["hourly_matrix"] = self._aggregate_hourly(hourly_rows)
        return bundle

    def _summarize_from_intervals(
        self,
        intervals: Sequence[Any],
        *,
        seat_meta: Dict[str, Dict[str, Any]],
        period_label: str,
        denominator_mode: str,
    ) -> Dict[str, Any]:
        by_seat: Dict[str, List[Any]] = defaultdict(list)
        for iv in intervals:
            by_seat[iv.seat_name].append(iv)

        focus_min_sec = float(self.scfg.focus_block_minutes) * 60.0
        records: List[SeatPerformanceRecord] = []
        for sname in sorted(set(seat_meta.keys()) | set(by_seat.keys())):
            meta = seat_meta.get(sname, {})
            ivs = by_seat.get(sname, [])
            on_ivs = [iv for iv in ivs if iv.state == STATE_ON_SEAT]
            aw_ivs = [iv for iv in ivs if iv.state == STATE_AWAY]
            on_s = sum(float(iv.duration_seconds or 0.0) for iv in on_ivs)
            aw_s = sum(float(iv.duration_seconds or 0.0) for iv in aw_ivs)
            first_t = min((iv.start_time for iv in ivs), default=None)
            last_t = max(((iv.end_time or iv.start_time) for iv in ivs), default=None)
            obs_s = max(on_s + aw_s, (last_t - first_t).total_seconds() if (first_t and last_t) else 0.0)
            longest_on = max((float(iv.duration_seconds or 0.0) for iv in on_ivs), default=0.0)
            longest_aw = max((float(iv.duration_seconds or 0.0) for iv in aw_ivs), default=0.0)
            focus_blocks = sum(1 for iv in on_ivs if float(iv.duration_seconds or 0.0) >= focus_min_sec)

            emp_code = meta.get("employee_code") or (ivs[0].employee_code if ivs else None)
            emp_name = meta.get("employee_name") or (ivs[0].employee_name if ivs else "") or sname
            dept = meta.get("department") or (ivs[0].department if ivs else None) or "General"
            shift_start = str(meta.get("shift_start", self.scfg.default_shift_start))
            shift_end = str(meta.get("shift_end", self.scfg.default_shift_end))
            unpaid = float(meta.get("unpaid_break_minutes", self.scfg.unpaid_break_minutes))
            target_pct = float(meta.get("target_utilization_pct", self.scfg.target_utilization_pct))
            allowed_brk = float(meta.get("allowed_break_minutes", self.scfg.allowed_break_minutes))
            sched_sec = scheduled_shift_seconds(shift_start, shift_end, unpaid)

            scores = compute_criteria_scores(
                on_seat_seconds=on_s,
                away_seconds=aw_s,
                observed_seconds=obs_s,
                scheduled_seconds=sched_sec,
                break_count=len(aw_ivs),
                longest_stretch_seconds=longest_on,
                longest_away_seconds=longest_aw,
                on_seat_sessions_count=max(1, len(on_ivs)),
                first_seated_at=min((iv.start_time for iv in on_ivs), default=None),
                last_seated_at=max(((iv.end_time or iv.start_time) for iv in on_ivs), default=None),
                shift_start=shift_start,
                shift_end=shift_end,
                target_utilization_pct=target_pct,
                allowed_break_minutes=allowed_brk,
                days_count=1,
                config=self.config,
                denominator_mode=denominator_mode,
            )
            hours_obs = max(1 / 60.0, scores["denominator_seconds"] / 3600.0)
            records.append(
                SeatPerformanceRecord(
                    seat_name=sname,
                    employee_code=emp_code,
                    employee_name=emp_name,
                    department=dept,
                    live_status="Active" if any(getattr(iv, "is_active", False) for iv in ivs) else "Completed",
                    period_label=period_label,
                    days_active=1 if on_s > 0 else 0,
                    scheduled_days=1,
                    on_seat_seconds=round(on_s, 1),
                    away_seconds=round(aw_s, 1),
                    observed_seconds=round(obs_s, 1),
                    scheduled_seconds=round(sched_sec, 1),
                    target_seconds=scores["target_seconds"],
                    gap_seconds=scores["gap_seconds"],
                    utilization_pct=scores["utilization_pct"],
                    break_count=len(aw_ivs),
                    avg_break_seconds=scores["avg_break_seconds"],
                    longest_away_seconds=round(longest_aw, 1),
                    allowed_break_seconds=scores["allowed_break_seconds"],
                    over_budget_break_seconds=scores["over_budget_break_seconds"],
                    longest_stretch_seconds=round(longest_on, 1),
                    avg_stretch_seconds=scores["avg_stretch_seconds"],
                    focus_blocks_count=focus_blocks,
                    interruptions_per_hour=round(len(aw_ivs) / hours_obs, 2),
                    first_seated_at=min((iv.start_time for iv in on_ivs), default=None),
                    last_seated_at=max(((iv.end_time or iv.start_time) for iv in on_ivs), default=None),
                    late_minutes=scores["late_minutes"],
                    early_exit_minutes=scores["early_exit_minutes"],
                    consistency_pct=100.0 if scores["utilization_pct"] >= target_pct else 0.0,
                    daily_util_std=0.0,
                    score_utilization=scores["score_utilization"],
                    score_break_compliance=scores["score_break_compliance"],
                    score_focus_continuity=scores["score_focus_continuity"],
                    score_shift_adherence=scores["score_shift_adherence"],
                    composite_score=scores["composite_score"],
                    performance_band=scores["performance_band"],
                    band_color=scores["band_color"],
                )
            )
        records.sort(key=lambda r: (r.composite_score, r.utilization_pct), reverse=True)
        return self._bundle_summary(records=records, period_label=period_label)

    def _bundle_summary(
        self, records: List[SeatPerformanceRecord], period_label: str
    ) -> Dict[str, Any]:
        active_recs = [r for r in records if r.observed_seconds > 0 or r.on_seat_seconds > 0]
        pool = active_recs or records
        total_on = sum(r.on_seat_seconds for r in records)
        total_aw = sum(r.away_seconds for r in records)
        avg_util = sum(r.utilization_pct for r in pool) / len(pool) if pool else 0.0
        avg_score = sum(r.composite_score for r in pool) / len(pool) if pool else 0.0
        target_pct = float(self.scfg.target_utilization_pct)
        meeting = sum(1 for r in pool if r.utilization_pct >= target_pct)
        attention = sum(1 for r in pool if r.composite_score < 70.0)

        dept_groups: Dict[str, List[SeatPerformanceRecord]] = defaultdict(list)
        for r in records:
            dept_groups[r.department or "General"].append(r)

        dept_summary = []
        for dept, items in sorted(dept_groups.items()):
            dept_summary.append(
                {
                    "department": dept,
                    "seats": len(items),
                    "total_on_seat_hours": round(sum(i.on_seat_seconds for i in items) / 3600.0, 2),
                    "total_away_hours": round(sum(i.away_seconds for i in items) / 3600.0, 2),
                    "avg_utilization_pct": round(sum(i.utilization_pct for i in items) / len(items), 1),
                    "avg_score": round(sum(i.composite_score for i in items) / len(items), 1),
                }
            )

        return {
            "period_label": period_label,
            "records": records,
            "team_kpis": {
                "total_seats": len(records),
                "active_seats": len(active_recs),
                "total_on_seat_seconds": round(total_on, 1),
                "total_away_seconds": round(total_aw, 1),
                "total_on_seat_hours": round(total_on / 3600.0, 2),
                "total_away_hours": round(total_aw / 3600.0, 2),
                "avg_utilization_pct": round(avg_util, 1),
                "avg_score": round(avg_score, 1),
                "seats_meeting_target": meeting,
                "attention_needed": attention,
                "top_seat": records[0].employee_name if records else "—",
            },
            "department_summary": dept_summary,
            "daily_series": [],
            "hourly_matrix": [],
        }

    @staticmethod
    def _load_seat_meta_map(db: Any) -> Dict[str, Dict[str, Any]]:
        seat_meta: Dict[str, Dict[str, Any]] = {}
        try:
            emp_map = {e.employee_code: e for e in db.get_employees(active_only=False)}
            for z in db.get_seat_zones(enabled_only=True):
                meta = dict(z.meta or {})
                code = meta.get("employee_code")
                emp = emp_map.get(code) if code else None
                if emp and not meta.get("employee_name"):
                    meta["employee_name"] = emp.name
                if emp and not meta.get("department"):
                    meta["department"] = emp.department
                seat_meta[z.name] = meta
        except Exception:
            pass
        return seat_meta

    @staticmethod
    def _aggregate_hourly(hourly_rows: Sequence[Any]) -> List[Dict[str, Any]]:
        grouped: Dict[Tuple[int, str], Dict[str, Any]] = {}
        for h in hourly_rows:
            key = (int(h.hour), h.seat_name)
            entry = grouped.get(key)
            if entry is None:
                entry = {
                    "hour": int(h.hour),
                    "hour_label": f"{int(h.hour):02d}:00",
                    "seat_name": h.seat_name,
                    "employee_name": h.employee_name or h.seat_name,
                    "on_seat_seconds": 0.0,
                    "away_seconds": 0.0,
                    "observed_seconds": 0.0,
                    "break_count": 0,
                }
                grouped[key] = entry
            entry["on_seat_seconds"] += float(h.on_seat_seconds or 0.0)
            entry["away_seconds"] += float(h.away_seconds or 0.0)
            entry["observed_seconds"] += float(h.observed_seconds or 0.0)
            entry["break_count"] += int(h.break_count or 0)

        out = []
        for entry in sorted(grouped.values(), key=lambda x: (x["hour"], x["seat_name"])):
            obs = max(entry["observed_seconds"], entry["on_seat_seconds"] + entry["away_seconds"])
            occ_pct = min(100.0, (entry["on_seat_seconds"] / obs) * 100.0) if obs > 0 else 0.0
            entry["on_seat_minutes"] = round(entry["on_seat_seconds"] / 60.0, 1)
            entry["away_minutes"] = round(entry["away_seconds"] / 60.0, 1)
            entry["occupancy_pct"] = round(occ_pct, 1)
            out.append(entry)
        return out

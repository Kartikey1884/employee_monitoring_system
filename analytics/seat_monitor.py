from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time as dt_time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from analytics.base import BaseAnalyzer
from config import Config, get_config
from detection.detections import Detections
from tracking.track_state import TrackFrameResult
from utils.geometry import BBox, Polygon, box_matches_polygon
from utils.logger import get_logger
from utils.timeutils import utcnow

logger = get_logger(__name__)

STATE_UNOCCUPIED = "unoccupied"
STATE_DEBOUNCE = "debounce"
STATE_ON_SEAT = "on_seat"
STATE_GRACE = "grace"
STATE_AWAY = "away"


def format_duration_hms(seconds: float) -> str:
    total = max(0, int(round(seconds or 0)))
    h, rem = divmod(total, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m}m"
    if m > 0:
        return f"{m}m {sec}s"
    return f"{sec}s"


def parse_hhmm(value: str, fallback: Tuple[int, int] = (9, 30)) -> dt_time:
    try:
        parts = str(value).strip().split(":")
        return dt_time(int(parts[0]), int(parts[1]))
    except Exception:
        return dt_time(*fallback)


def scheduled_shift_seconds(
    shift_start: str, shift_end: str, unpaid_break_minutes: float = 60.0
) -> float:
    st_t = parse_hhmm(shift_start, (9, 30))
    en_t = parse_hhmm(shift_end, (18, 30))
    start_sec = st_t.hour * 3600 + st_t.minute * 60
    end_sec = en_t.hour * 3600 + en_t.minute * 60
    if end_sec <= start_sec:
        end_sec += 24 * 3600
    gross = float(end_sec - start_sec)
    net = max(60.0, gross - max(0.0, float(unpaid_break_minutes)) * 60.0)
    return net


@dataclass
class SeatAlert:
    alert_type: str
    severity: str
    message: str
    seat_name: str
    employee_name: str = ""


@dataclass
class SeatInterval:
    seat_name: str
    employee_code: Optional[str]
    employee_name: str
    state: str  # "on_seat" or "away"
    start_time: datetime
    end_time: datetime
    duration_seconds: float = 0.0
    is_active: bool = True
    avg_confidence: float = 0.0
    db_row_id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seat_name": self.seat_name,
            "employee_code": self.employee_code or "—",
            "employee_name": self.employee_name or self.seat_name,
            "state": self.state,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_seconds": round(self.duration_seconds, 1),
            "duration_formatted": format_duration_hms(self.duration_seconds),
            "is_active": self.is_active,
        }


@dataclass
class SeatZoneState:
    name: str
    polygon: Polygon
    zone_id: Optional[int] = None
    enabled: bool = True
    employee_code: Optional[str] = None
    employee_name: str = ""
    department: Optional[str] = None
    shift_start: str = "09:30"
    shift_end: str = "18:30"
    unpaid_break_minutes: float = 60.0
    target_utilization_pct: float = 85.0
    allowed_break_minutes: float = 45.0

    # Live state machine fields
    state: str = STATE_UNOCCUPIED
    has_arrived: bool = False
    first_seated_at: Optional[datetime] = None
    last_seated_at: Optional[datetime] = None
    total_on_seat_seconds: float = 0.0
    total_away_seconds: float = 0.0
    observed_seconds: float = 0.0
    break_count: int = 0
    longest_stretch_seconds: float = 0.0
    longest_away_seconds: float = 0.0
    current_stretch_seconds: float = 0.0
    current_away_seconds: float = 0.0
    occupant_count: int = 0
    last_confidence: float = 0.0

    intervals: List[SeatInterval] = field(default_factory=list)
    _debounce_since: Optional[datetime] = None
    _debounce_from_away: bool = False
    _debounce_elapsed: float = 0.0
    _grace_since: Optional[datetime] = None
    _grace_accumulated: float = 0.0
    _active_interval: Optional[SeatInterval] = None
    _last_db_sync_ts: Optional[datetime] = None
    _absence_alert_sent: bool = False
    _late_alert_checked: bool = False

    @property
    def display_label(self) -> str:
        if self.employee_name and self.employee_code:
            return f"{self.employee_name} ({self.employee_code})"
        return self.employee_name or self.name

    @property
    def is_occupied_now(self) -> bool:
        return self.state in (STATE_ON_SEAT, STATE_GRACE) or (
            self.state == STATE_DEBOUNCE and not self._debounce_from_away
        )

    @property
    def live_status_label(self) -> str:
        if self.state == STATE_ON_SEAT:
            return "On seat"
        if self.state == STATE_GRACE:
            return "Brief occlusion"
        if self.state == STATE_AWAY:
            return "Away"
        if self.state == STATE_DEBOUNCE:
            return "Returning" if self._debounce_from_away else "Entering"
        return "Unoccupied"

    @property
    def utilization_pct(self) -> float:
        denom = max(self.observed_seconds, self.total_on_seat_seconds + self.total_away_seconds)
        if denom <= 0.0:
            return 0.0
        return round(min(100.0, (self.total_on_seat_seconds / denom) * 100.0), 1)

    def reset_runtime(self) -> None:
        self.state = STATE_UNOCCUPIED
        self.has_arrived = False
        self.first_seated_at = None
        self.last_seated_at = None
        self.total_on_seat_seconds = 0.0
        self.total_away_seconds = 0.0
        self.observed_seconds = 0.0
        self.break_count = 0
        self.longest_stretch_seconds = 0.0
        self.longest_away_seconds = 0.0
        self.current_stretch_seconds = 0.0
        self.current_away_seconds = 0.0
        self.occupant_count = 0
        self.last_confidence = 0.0
        self.intervals = []
        self._debounce_since = None
        self._debounce_from_away = False
        self._debounce_elapsed = 0.0
        self._grace_since = None
        self._grace_accumulated = 0.0
        self._active_interval = None
        self._last_db_sync_ts = None
        self._absence_alert_sent = False
        self._late_alert_checked = False


@dataclass
class SeatMonitorMetrics:
    total_seats: int = 0
    occupied_seats: int = 0
    away_seats: int = 0
    unoccupied_seats: int = 0
    occupancy_percentage: float = 0.0
    avg_utilization_pct: float = 0.0
    total_on_seat_seconds: float = 0.0
    total_away_seconds: float = 0.0
    observed_seconds: float = 0.0
    total_breaks: int = 0
    per_seat: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SeatZoneMonitor(BaseAnalyzer):
    """
    Zone-only employee seat monitoring state machine.
    Counts on-seat and away time strictly from configured seat polygons.
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        db: Optional[Any] = None,
        seats: Optional[List[SeatZoneState]] = None,
        session_id: str = "session",
    ) -> None:
        self.config = config or get_config()
        self.scfg = self.config.seat_monitoring
        self.db = db
        self.session_id = session_id
        self._seats: List[SeatZoneState] = seats or []
        self._last_ts: Optional[datetime] = None
        self._session_start_ts: Optional[datetime] = None
        self._observed_seconds: float = 0.0
        self._pending_alerts: List[SeatAlert] = []
        self._hourly_deltas: Dict[Tuple[date, int, str], List[float]] = defaultdict(
            lambda: [0.0, 0.0, 0.0, 0.0]  # on_seat, away, observed, breaks
        )
        self._last_hourly_flush_ts: Optional[datetime] = None
        if not self._seats and db is not None:
            self.reload_seats()

    @property
    def seats(self) -> List[SeatZoneState]:
        return self._seats

    def get_states(self) -> List[SeatZoneState]:
        return list(self._seats)

    def reload_seats(self) -> None:
        if self.db is None:
            return
        zones = self.db.get_seat_zones(enabled_only=True)
        emp_map: Dict[str, Any] = {}
        try:
            for emp in self.db.get_employees(active_only=False):
                emp_map[emp.employee_code] = emp
        except Exception:
            emp_map = {}

        existing = {s.name: s for s in self._seats}
        reloaded: List[SeatZoneState] = []
        for z in zones:
            meta = dict(z.meta or {})
            emp_code = meta.get("employee_code") or None
            emp_obj = emp_map.get(emp_code) if emp_code else None
            emp_name = (
                meta.get("employee_name")
                or (emp_obj.name if emp_obj else "")
                or z.name
            )
            dept = meta.get("department") or (emp_obj.department if emp_obj else None)
            pts = [(float(x), float(y)) for x, y in z.points]
            prev = existing.get(z.name)
            if prev is not None:
                prev.polygon = pts
                prev.zone_id = z.id
                prev.enabled = bool(z.enabled)
                prev.employee_code = emp_code
                prev.employee_name = emp_name
                prev.department = dept
                prev.shift_start = str(meta.get("shift_start", self.scfg.default_shift_start))
                prev.shift_end = str(meta.get("shift_end", self.scfg.default_shift_end))
                prev.unpaid_break_minutes = float(
                    meta.get("unpaid_break_minutes", self.scfg.unpaid_break_minutes)
                )
                prev.target_utilization_pct = float(
                    meta.get("target_utilization_pct", self.scfg.target_utilization_pct)
                )
                prev.allowed_break_minutes = float(
                    meta.get("allowed_break_minutes", self.scfg.allowed_break_minutes)
                )
                reloaded.append(prev)
            else:
                reloaded.append(
                    SeatZoneState(
                        name=z.name,
                        polygon=pts,
                        zone_id=z.id,
                        enabled=bool(z.enabled),
                        employee_code=emp_code,
                        employee_name=emp_name,
                        department=dept,
                        shift_start=str(meta.get("shift_start", self.scfg.default_shift_start)),
                        shift_end=str(meta.get("shift_end", self.scfg.default_shift_end)),
                        unpaid_break_minutes=float(
                            meta.get("unpaid_break_minutes", self.scfg.unpaid_break_minutes)
                        ),
                        target_utilization_pct=float(
                            meta.get("target_utilization_pct", self.scfg.target_utilization_pct)
                        ),
                        allowed_break_minutes=float(
                            meta.get("allowed_break_minutes", self.scfg.allowed_break_minutes)
                        ),
                    )
                )
        self._seats = reloaded
        logger.info("SeatZoneMonitor loaded %d seat zone(s).", len(self._seats))

    def update(self, track_result: TrackFrameResult) -> None:
        boxes: List[Tuple[BBox, float]] = [
            (t.last_box, 1.0)
            for t in track_result.active_tracks
            if t.role != "non_human"
        ]
        self._process_boxes(boxes, track_result.timestamp)

    def update_detections(
        self,
        detections: Optional[Detections],
        timestamp: datetime,
        track_result: Optional[TrackFrameResult] = None,
    ) -> List[SeatAlert]:
        boxes: List[Tuple[BBox, float]] = []
        if detections is not None and len(detections) > 0:
            for det in detections:
                if det.class_id == 0:
                    boxes.append((det.xyxy, float(det.confidence)))
        elif track_result is not None:
            boxes = [
                (t.last_box, 1.0)
                for t in track_result.active_tracks
                if t.role != "non_human"
            ]
        return self._process_boxes(boxes, timestamp)

    def _assign_detections_to_seats(
        self, boxes: Sequence[Tuple[BBox, float]]
    ) -> Dict[int, List[float]]:
        """Assign each human detection at most once to its highest-overlap seat."""
        assigned: Dict[int, List[float]] = defaultdict(list)
        if not self._seats or not boxes:
            return assigned
        mode = self.scfg.overlap_mode
        min_ov = float(self.scfg.min_bbox_overlap)
        for box, conf in boxes:
            best_idx: Optional[int] = None
            best_score = 0.0
            for idx, seat in enumerate(self._seats):
                matched, score = box_matches_polygon(
                    box, seat.polygon, mode=mode, min_overlap=min_ov
                )
                if matched and score > best_score:
                    best_score = score
                    best_idx = idx
            if best_idx is not None:
                assigned[best_idx].append(conf)
        return assigned

    def _process_boxes(
        self, boxes: Sequence[Tuple[BBox, float]], timestamp: datetime
    ) -> List[SeatAlert]:
        ts = timestamp
        if self._session_start_ts is None:
            self._session_start_ts = ts
        raw_dt = (ts - self._last_ts).total_seconds() if self._last_ts else 0.0
        dt = max(0.0, min(raw_dt, 5.0))
        self._last_ts = ts
        self._observed_seconds += dt

        seat_confs = self._assign_detections_to_seats(boxes)
        debounce_s = max(0.0, float(self.scfg.entry_debounce_seconds))
        grace_s = max(0.0, float(self.scfg.grace_timeout_seconds))
        raised: List[SeatAlert] = []

        for idx, seat in enumerate(self._seats):
            confs = seat_confs.get(idx, [])
            present = len(confs) > 0
            seat.occupant_count = len(confs)
            if confs:
                seat.last_confidence = sum(confs) / len(confs)
            seat.observed_seconds += dt

            if present:
                self._handle_present(seat, ts, dt, debounce_s)
            else:
                alert = self._handle_absent(seat, ts, dt, grace_s)
                if alert is not None:
                    raised.append(alert)

            if seat.state == STATE_UNOCCUPIED and dt > 0:
                self._add_hourly_delta(seat, ts, 0.0, 0.0, dt, 0)

            self._sync_seat_db(seat, ts)

        self._flush_hourly_and_daily(ts)
        self._pending_alerts.extend(raised)
        return raised

    def _handle_present(
        self, seat: SeatZoneState, ts: datetime, dt: float, debounce_s: float
    ) -> None:
        seat.last_seated_at = ts

        if seat.state == STATE_UNOCCUPIED:
            seat._debounce_since = ts
            seat._debounce_from_away = False
            seat._debounce_elapsed = 0.0
            if debounce_s <= 0.0:
                self._enter_on_seat(seat, ts, credit_seconds=0.0, opened_at=ts)
            else:
                seat.state = STATE_DEBOUNCE
            return

        if seat.state == STATE_DEBOUNCE:
            seat._debounce_elapsed += dt
            elapsed = (ts - (seat._debounce_since or ts)).total_seconds()
            if elapsed >= debounce_s:
                start_at = seat._debounce_since or ts
                if seat._debounce_from_away:
                    self._close_active_interval(seat, end_time=start_at)
                    self._enter_on_seat(
                        seat, ts, credit_seconds=seat._debounce_elapsed, opened_at=start_at
                    )
                else:
                    self._enter_on_seat(
                        seat, ts, credit_seconds=seat._debounce_elapsed, opened_at=start_at
                    )
                seat._debounce_since = None
                seat._debounce_from_away = False
                seat._debounce_elapsed = 0.0
            return

        if seat.state == STATE_ON_SEAT:
            seat.total_on_seat_seconds += dt
            seat.current_stretch_seconds += dt
            seat.longest_stretch_seconds = max(
                seat.longest_stretch_seconds, seat.current_stretch_seconds
            )
            self._extend_active_interval(seat, ts)
            self._add_hourly_delta(seat, ts, dt, 0.0, dt, 0)
            return

        if seat.state == STATE_GRACE:
            recovered_sec = seat._grace_accumulated + dt
            seat._grace_since = None
            seat._grace_accumulated = 0.0
            seat.state = STATE_ON_SEAT
            seat.total_on_seat_seconds += recovered_sec
            seat.current_stretch_seconds += recovered_sec
            seat.longest_stretch_seconds = max(
                seat.longest_stretch_seconds, seat.current_stretch_seconds
            )
            self._extend_active_interval(seat, ts)
            self._add_hourly_delta(seat, ts, recovered_sec, 0.0, recovered_sec, 0)
            return

        if seat.state == STATE_AWAY:
            seat._debounce_since = ts
            seat._debounce_from_away = True
            seat._debounce_elapsed = dt
            if debounce_s <= 0.0:
                self._close_active_interval(seat, end_time=ts)
                self._enter_on_seat(seat, ts, credit_seconds=dt, opened_at=ts)
                seat._debounce_since = None
                seat._debounce_from_away = False
                seat._debounce_elapsed = 0.0
            else:
                seat.state = STATE_DEBOUNCE

    def _handle_absent(
        self, seat: SeatZoneState, ts: datetime, dt: float, grace_s: float
    ) -> Optional[SeatAlert]:
        if seat.state == STATE_UNOCCUPIED:
            return None

        if seat.state == STATE_DEBOUNCE:
            if seat._debounce_from_away:
                away_add = seat._debounce_elapsed + dt
                seat.total_away_seconds += away_add
                seat.current_away_seconds += away_add
                seat.longest_away_seconds = max(
                    seat.longest_away_seconds, seat.current_away_seconds
                )
                seat.state = STATE_AWAY
                self._extend_active_interval(seat, ts)
                self._add_hourly_delta(seat, ts, 0.0, away_add, away_add, 0)
            else:
                obs_add = seat._debounce_elapsed + dt
                if obs_add > 0:
                    self._add_hourly_delta(seat, ts, 0.0, 0.0, obs_add, 0)
                seat.state = STATE_UNOCCUPIED
            seat._debounce_since = None
            seat._debounce_from_away = False
            seat._debounce_elapsed = 0.0
            return None

        if seat.state == STATE_ON_SEAT:
            if grace_s <= 0.0:
                return self._transition_to_away(seat, ts, away_start=ts, away_credit=dt)
            seat.state = STATE_GRACE
            seat._grace_since = ts
            seat._grace_accumulated = dt
            return None

        if seat.state == STATE_GRACE:
            seat._grace_accumulated += dt
            grace_elapsed = (ts - (seat._grace_since or ts)).total_seconds()
            if grace_elapsed >= grace_s:
                away_start = seat._grace_since or ts
                away_credit = seat._grace_accumulated
                seat._grace_since = None
                seat._grace_accumulated = 0.0
                return self._transition_to_away(
                    seat, ts, away_start=away_start, away_credit=away_credit
                )
            return None

        if seat.state == STATE_AWAY:
            seat.total_away_seconds += dt
            seat.current_away_seconds += dt
            seat.longest_away_seconds = max(
                seat.longest_away_seconds, seat.current_away_seconds
            )
            self._extend_active_interval(seat, ts)
            self._add_hourly_delta(seat, ts, 0.0, dt, dt, 0)
            return self._maybe_absence_alert(seat)

        return None

    def _enter_on_seat(
        self,
        seat: SeatZoneState,
        ts: datetime,
        *,
        credit_seconds: float,
        opened_at: datetime,
    ) -> None:
        if not seat.has_arrived:
            seat.has_arrived = True
            seat.first_seated_at = opened_at
        seat.state = STATE_ON_SEAT
        seat.current_away_seconds = 0.0
        seat._absence_alert_sent = False
        seat.total_on_seat_seconds += credit_seconds
        seat.current_stretch_seconds = credit_seconds
        seat.longest_stretch_seconds = max(
            seat.longest_stretch_seconds, seat.current_stretch_seconds
        )
        self._open_interval(seat, STATE_ON_SEAT, opened_at, ts)
        if credit_seconds > 0:
            self._add_hourly_delta(seat, ts, credit_seconds, 0.0, credit_seconds, 0)

    def _transition_to_away(
        self,
        seat: SeatZoneState,
        ts: datetime,
        *,
        away_start: datetime,
        away_credit: float,
    ) -> Optional[SeatAlert]:
        self._close_active_interval(seat, end_time=away_start)
        seat.state = STATE_AWAY
        seat.current_stretch_seconds = 0.0
        seat.break_count += 1
        seat.total_away_seconds += away_credit
        seat.current_away_seconds = away_credit
        seat.longest_away_seconds = max(
            seat.longest_away_seconds, seat.current_away_seconds
        )
        seat._absence_alert_sent = False
        self._open_interval(seat, STATE_AWAY, away_start, ts)
        self._add_hourly_delta(seat, ts, 0.0, away_credit, away_credit, 1)
        return self._maybe_absence_alert(seat)

    def _maybe_absence_alert(self, seat: SeatZoneState) -> Optional[SeatAlert]:
        thr = float(self.scfg.prolonged_absence_alert_seconds)
        if thr <= 0 or seat._absence_alert_sent:
            return None
        if seat.current_away_seconds >= thr:
            seat._absence_alert_sent = True
            msg = (
                f"{seat.display_label} has been away from {seat.name} for "
                f"{format_duration_hms(seat.current_away_seconds)}."
            )
            if self.db is not None:
                self.db.add_alert(
                    "prolonged_absence",
                    msg,
                    severity="warning",
                    session_id=self.session_id,
                )
            return SeatAlert(
                alert_type="prolonged_absence",
                severity="warning",
                message=msg,
                seat_name=seat.name,
                employee_name=seat.employee_name,
            )
        return None

    def _open_interval(
        self, seat: SeatZoneState, state: str, start_time: datetime, current_time: datetime
    ) -> None:
        dur = max(0.0, (current_time - start_time).total_seconds())
        db_id = None
        if self.db is not None:
            db_id = self.db.open_seat_session(
                run_session_id=self.session_id,
                seat_name=seat.name,
                state=state,
                employee_code=seat.employee_code,
                employee_name=seat.employee_name or seat.name,
                department=seat.department,
                start_time=start_time,
                avg_confidence=seat.last_confidence,
            )
        iv = SeatInterval(
            seat_name=seat.name,
            employee_code=seat.employee_code,
            employee_name=seat.employee_name or seat.name,
            state=state,
            start_time=start_time,
            end_time=current_time,
            duration_seconds=dur,
            is_active=True,
            avg_confidence=seat.last_confidence,
            db_row_id=db_id,
        )
        seat._active_interval = iv
        seat.intervals.append(iv)
        seat._last_db_sync_ts = current_time

    def _extend_active_interval(self, seat: SeatZoneState, ts: datetime) -> None:
        iv = seat._active_interval
        if iv is None:
            return
        iv.end_time = ts
        iv.duration_seconds = max(0.0, (ts - iv.start_time).total_seconds())
        iv.avg_confidence = seat.last_confidence

    def _close_active_interval(self, seat: SeatZoneState, end_time: datetime) -> None:
        iv = seat._active_interval
        if iv is None:
            return
        iv.end_time = end_time
        iv.duration_seconds = max(0.0, (end_time - iv.start_time).total_seconds())
        iv.is_active = False
        if self.db is not None and iv.db_row_id is not None:
            self.db.close_seat_session(
                iv.db_row_id,
                end_time=end_time,
                duration_seconds=iv.duration_seconds,
                avg_confidence=iv.avg_confidence,
            )
        seat._active_interval = None

    def _sync_seat_db(self, seat: SeatZoneState, ts: datetime) -> None:
        if self.db is None or seat._active_interval is None:
            return
        iv = seat._active_interval
        if iv.db_row_id is None:
            return
        if (
            seat._last_db_sync_ts is None
            or (ts - seat._last_db_sync_ts).total_seconds() >= 3.0
        ):
            seat._last_db_sync_ts = ts
            self.db.update_seat_session(
                iv.db_row_id,
                end_time=iv.end_time,
                duration_seconds=iv.duration_seconds,
                avg_confidence=iv.avg_confidence,
            )

    def _add_hourly_delta(
        self,
        seat: SeatZoneState,
        ts: datetime,
        on_seat: float,
        away: float,
        observed: float,
        breaks: int,
    ) -> None:
        key = (ts.date(), ts.hour, seat.name)
        bucket = self._hourly_deltas[key]
        bucket[0] += on_seat
        bucket[1] += away
        bucket[2] += observed
        bucket[3] += float(breaks)

    def _flush_hourly_and_daily(self, ts: datetime, force: bool = False) -> None:
        if self.db is None:
            return
        if (
            not force
            and self._last_hourly_flush_ts is not None
            and (ts - self._last_hourly_flush_ts).total_seconds() < 4.0
        ):
            return
        self._last_hourly_flush_ts = ts

        seat_by_name = {s.name: s for s in self._seats}
        dates_to_sync: set[Tuple[date, str]] = set()
        for (d, hr, sname), vals in list(self._hourly_deltas.items()):
            on_s, aw_s, obs_s, brk = vals
            if on_s <= 0 and aw_s <= 0 and obs_s <= 0 and brk <= 0:
                continue
            seat = seat_by_name.get(sname)
            self.db.upsert_seat_hourly_summary(
                d,
                hr,
                sname,
                employee_code=seat.employee_code if seat else None,
                employee_name=(seat.employee_name or sname) if seat else sname,
                department=seat.department if seat else None,
                on_seat_seconds=on_s,
                away_seconds=aw_s,
                observed_seconds=obs_s,
                break_count=int(brk),
                increment=True,
            )
            dates_to_sync.add((d, sname))
        self._hourly_deltas.clear()

        for d, sname in dates_to_sync:
            seat = seat_by_name.get(sname)
            if seat is not None:
                self._sync_daily_summary(d, seat)

    def _sync_daily_summary(self, summary_date: date, seat: SeatZoneState) -> None:
        if self.db is None:
            return
        from analytics.performance import compute_criteria_scores

        day_start = datetime.combine(summary_date, dt_time.min)
        day_end = datetime.combine(summary_date, dt_time.max)
        sessions = self.db.get_seat_sessions(
            seat_name=seat.name, since=day_start, until=day_end, limit=2000
        )
        hourly_rows = self.db.get_seat_hourly_summaries(
            summary_date=summary_date, seat_name=seat.name
        )

        on_seat_sec = sum(float(h.on_seat_seconds or 0.0) for h in hourly_rows)
        away_sec = sum(float(h.away_seconds or 0.0) for h in hourly_rows)
        observed_sec = sum(float(h.observed_seconds or 0.0) for h in hourly_rows)
        breaks = sum(int(h.break_count or 0) for h in hourly_rows)

        on_intervals = [s for s in sessions if s.state == STATE_ON_SEAT]
        away_intervals = [s for s in sessions if s.state == STATE_AWAY]
        first_seated = min((s.start_time for s in on_intervals), default=seat.first_seated_at)
        last_seated = max(
            ((s.end_time or s.start_time) for s in on_intervals), default=seat.last_seated_at
        )
        longest_stretch = max(
            (float(s.duration_seconds or 0.0) for s in on_intervals),
            default=seat.longest_stretch_seconds,
        )
        longest_away = max(
            (float(s.duration_seconds or 0.0) for s in away_intervals),
            default=seat.longest_away_seconds,
        )

        sched_sec = scheduled_shift_seconds(
            seat.shift_start, seat.shift_end, seat.unpaid_break_minutes
        )
        scores = compute_criteria_scores(
            on_seat_seconds=on_seat_sec,
            away_seconds=away_sec,
            observed_seconds=observed_sec,
            scheduled_seconds=sched_sec,
            break_count=breaks,
            longest_stretch_seconds=longest_stretch,
            longest_away_seconds=longest_away,
            first_seated_at=first_seated,
            last_seated_at=last_seated,
            shift_start=seat.shift_start,
            shift_end=seat.shift_end,
            target_utilization_pct=seat.target_utilization_pct,
            allowed_break_minutes=seat.allowed_break_minutes,
            config=self.config,
            denominator_mode="observed",
        )

        self.db.upsert_seat_daily_summary(
            summary_date,
            seat.name,
            employee_code=seat.employee_code,
            employee_name=seat.employee_name or seat.name,
            department=seat.department,
            first_seated_at=first_seated,
            last_seated_at=last_seated,
            on_seat_seconds=on_seat_sec,
            away_seconds=away_sec,
            observed_seconds=observed_sec,
            scheduled_seconds=sched_sec,
            utilization_pct=scores["utilization_pct"],
            break_count=breaks,
            longest_stretch_seconds=longest_stretch,
            longest_away_seconds=longest_away,
            late_minutes=scores["late_minutes"],
            early_exit_minutes=scores["early_exit_minutes"],
            performance_score=scores["composite_score"],
        )

    def drain_alerts(self) -> List[SeatAlert]:
        out = list(self._pending_alerts)
        self._pending_alerts.clear()
        return out

    def get_intervals(self) -> List[SeatInterval]:
        all_iv: List[SeatInterval] = []
        for s in self._seats:
            all_iv.extend(s.intervals)
        return sorted(all_iv, key=lambda x: x.start_time, reverse=True)

    def compute(self) -> SeatMonitorMetrics:
        total = len(self._seats)
        occupied = sum(1 for s in self._seats if s.is_occupied_now)
        away = sum(1 for s in self._seats if s.state == STATE_AWAY)
        unoccupied = max(0, total - occupied - away)

        total_on = sum(s.total_on_seat_seconds for s in self._seats)
        total_aw = sum(s.total_away_seconds for s in self._seats)
        utils = [s.utilization_pct for s in self._seats]
        avg_util = (sum(utils) / len(utils)) if utils else 0.0

        per_seat = [
            {
                "seat_name": s.name,
                "employee_code": s.employee_code or "—",
                "employee_name": s.employee_name or s.name,
                "department": s.department or "General",
                "state": s.state,
                "status_label": s.live_status_label,
                "occupants": s.occupant_count,
                "on_seat_seconds": round(s.total_on_seat_seconds, 1),
                "away_seconds": round(s.total_away_seconds, 1),
                "observed_seconds": round(s.observed_seconds, 1),
                "utilization_pct": s.utilization_pct,
                "break_count": s.break_count,
                "longest_stretch_seconds": round(s.longest_stretch_seconds, 1),
                "current_stretch_seconds": round(s.current_stretch_seconds, 1),
                "current_away_seconds": round(s.current_away_seconds, 1),
                "first_seated_at": s.first_seated_at,
                "last_seated_at": s.last_seated_at,
            }
            for s in self._seats
        ]
        return SeatMonitorMetrics(
            total_seats=total,
            occupied_seats=occupied,
            away_seats=away,
            unoccupied_seats=unoccupied,
            occupancy_percentage=round((occupied / total * 100.0), 1) if total else 0.0,
            avg_utilization_pct=round(avg_util, 1),
            total_on_seat_seconds=round(total_on, 1),
            total_away_seconds=round(total_aw, 1),
            observed_seconds=round(self._observed_seconds, 1),
            total_breaks=sum(s.break_count for s in self._seats),
            per_seat=per_seat,
        )

    def metrics(self) -> Dict[str, Any]:
        return self.compute().to_dict()

    def finalize(self, timestamp: Optional[datetime] = None) -> None:
        ts = timestamp or self._last_ts or utcnow()
        for seat in self._seats:
            if seat.state == STATE_GRACE and seat._grace_since is not None:
                self._close_active_interval(seat, end_time=seat._grace_since)
                if seat._grace_accumulated > 0:
                    self._add_hourly_delta(
                        seat, ts, 0.0, seat._grace_accumulated, seat._grace_accumulated, 0
                    )
            elif seat.state == STATE_DEBOUNCE and seat._debounce_elapsed > 0:
                if seat._debounce_from_away:
                    seat.total_away_seconds += seat._debounce_elapsed
                    self._add_hourly_delta(
                        seat, ts, 0.0, seat._debounce_elapsed, seat._debounce_elapsed, 0
                    )
                else:
                    self._add_hourly_delta(seat, ts, 0.0, 0.0, seat._debounce_elapsed, 0)
                if seat._active_interval is not None:
                    self._close_active_interval(seat, end_time=ts)
            elif seat._active_interval is not None:
                self._close_active_interval(seat, end_time=ts)
            seat._grace_since = None
            seat._grace_accumulated = 0.0
            seat._debounce_since = None
            seat._debounce_elapsed = 0.0

        self._flush_hourly_and_daily(ts, force=True)
        if self.db is not None:
            self.db.close_stale_seat_sessions(self.session_id, ended_at=ts)
        logger.info("SeatZoneMonitor finalized (session=%s).", self.session_id)

    def reset(self) -> None:
        for seat in self._seats:
            seat.reset_runtime()
        self._last_ts = None
        self._session_start_ts = None
        self._observed_seconds = 0.0
        self._pending_alerts.clear()
        self._hourly_deltas.clear()
        self._last_hourly_flush_ts = None
        logger.debug("SeatZoneMonitor reset (session=%s).", self.session_id)

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

from analytics.heatmap import HeatmapGenerator, TrajectoryRenderer
from analytics.performance import PerformanceSummarizer
from analytics.seat_monitor import SeatAlert, SeatZoneMonitor
from config import Config, get_config
from engine.engine import DetectionEngine, FrameResult
from utils import image as img_utils
from utils.logger import get_logger
from utils.timeutils import utcnow

logger = get_logger(__name__)


@dataclass
class OrchestratorMetrics:
    seats: Dict[str, Any] = field(default_factory=dict)
    performance: Dict[str, Any] = field(default_factory=dict)
    alerts: List[Dict[str, Any]] = field(default_factory=list)
    active_persons: int = 0
    fps: float = 0.0

    def kpis(self) -> Dict[str, Any]:
        s = self.seats
        tk = self.performance.get("team_kpis", {})
        return {
            "total_seats": s.get("total_seats", 0),
            "occupied_seats": s.get("occupied_seats", 0),
            "away_seats": s.get("away_seats", 0),
            "unoccupied_seats": s.get("unoccupied_seats", 0),
            "occupancy_percentage": s.get("occupancy_percentage", 0.0),
            "avg_utilization_pct": s.get("avg_utilization_pct", 0.0),
            "total_on_seat_seconds": s.get("total_on_seat_seconds", 0.0),
            "total_away_seconds": s.get("total_away_seconds", 0.0),
            "observed_seconds": s.get("observed_seconds", 0.0),
            "total_breaks": s.get("total_breaks", 0),
            "avg_score": tk.get("avg_score", 0.0),
            "seats_meeting_target": tk.get("seats_meeting_target", 0),
            "attention_needed": tk.get("attention_needed", 0),
            "active_persons": self.active_persons,
            "fps": round(self.fps, 1),
        }


class AnalyticsOrchestrator:
    def __init__(
        self,
        config: Optional[Config] = None,
        db: Optional[Any] = None,
        session_id: Optional[str] = None,
        snapshot_interval_seconds: float = 3.0,
        engine: Optional[DetectionEngine] = None,
    ) -> None:
        self.config = config or get_config()
        self.db = db
        self.session_id = session_id or datetime.now().strftime("session_%Y%m%d_%H%M%S")
        self.snapshot_interval = snapshot_interval_seconds

        self.engine = engine or DetectionEngine(self.config, db=db)
        self.seat_monitor = SeatZoneMonitor(
            self.config, db=db, session_id=self.session_id
        )
        self.summarizer = PerformanceSummarizer(self.config)
        self.trajectory = TrajectoryRenderer(self.config)

        if self.db and hasattr(self.engine, "set_exclusion_zones"):
            ex_zones = [
                z.points for z in self.db.get_zones(zone_type="exclusion") if z.points
            ]
            self.engine.set_exclusion_zones(ex_zones)

        self.heatmap_occupancy: Optional[HeatmapGenerator] = None
        self._last_frame: Optional[np.ndarray] = None
        self._last_alerts: List[SeatAlert] = []
        self._last_fps: float = 0.0
        self._active_persons: int = 0
        self._last_snapshot_ts: Optional[datetime] = None
        self._inference_frames = 0
        self._prune_every = 600
        self._emp_db_last_sync: Dict[str, datetime] = {}

    def process(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp: Optional[datetime] = None,
        run_inference: bool = True,
    ) -> FrameResult:
        result = self.engine.process(frame, frame_index, timestamp, run_inference)
        self._last_frame = frame
        self._last_fps = result.fps
        self._ensure_heatmaps(frame)

        tr = result.track_result
        if tr is not None:
            self._active_persons = len(tr.active_tracks)
            gallery = getattr(self.engine.manager, "gallery", None)
            if gallery is not None:
                self._sync_employee_sightings(gallery, result.timestamp)

            alerts = self.seat_monitor.update_detections(
                result.detections, result.timestamp, track_result=tr
            )
            if alerts:
                self._last_alerts = (alerts + self._last_alerts)[:25]

            if self.heatmap_occupancy is not None:
                self.heatmap_occupancy.update(tr, role=None)

            self._maybe_snapshot(result.timestamp)
            self._inference_frames += 1
            if self._inference_frames % self._prune_every == 0:
                self.engine.manager.prune_finished(keep_last=50)

        # Draw seat zone overlays cleanly on every frame (including interpolated frames)
        seat_states = self.seat_monitor.get_states()
        if seat_states:
            self.engine.annotator.annotate_seats(
                result.annotated_frame, seat_states, copy=False
            )
            occupied = sum(1 for s in seat_states if s.is_occupied_now)
            total = len(seat_states)
            avg_u = (
                sum(s.utilization_pct for s in seat_states) / total if total else 0.0
            )
            success_bgr = img_utils.hex_to_bgr(self.config.dashboard.success_color)
            img_utils.draw_label(
                result.annotated_frame,
                f"Seats Occupied: {occupied}/{total} | Avg Util: {avg_u:.0f}%",
                (8, 78),
                success_bgr,
            )

        return result

    def reload_employees(self) -> int:
        gallery = getattr(self.engine.manager, "gallery", None)
        count = 0
        if gallery is not None and hasattr(gallery, "reload_employees"):
            count = gallery.reload_employees()
        self.seat_monitor.reload_seats()
        return count

    def _sync_employee_sightings(self, gallery: Any, ts: datetime) -> None:
        if self.db is None:
            return
        for person in gallery.get_all_persons():
            if not person.employee_code:
                continue
            if person.is_active:
                last_sync = self._emp_db_last_sync.get(person.employee_code)
                if last_sync is None or (ts - last_sync).total_seconds() >= 2.0:
                    self._emp_db_last_sync[person.employee_code] = ts
                    self.db.record_employee_sighting(
                        session_id=self.session_id,
                        employee_code=person.employee_code,
                        employee_name=person.display_name,
                        role=person.role,
                        global_id=person.global_id,
                        seen_at=ts,
                        confidence=person.face_confidence,
                        snapshot_path=person.thumbnail_path,
                    )
                    self.db.update_employee_last_seen(person.employee_code, seen_at=ts)
            else:
                if person.employee_code in self._emp_db_last_sync:
                    self._emp_db_last_sync.pop(person.employee_code, None)
                    self.db.close_employee_attendance(
                        session_id=self.session_id,
                        employee_code=person.employee_code,
                        ended_at=ts,
                    )

    def reset(self) -> None:
        self.engine.reset()
        self.seat_monitor.reset()
        if self.heatmap_occupancy is not None:
            self.heatmap_occupancy.reset()
        self._last_alerts = []
        self._last_snapshot_ts = None
        self._active_persons = 0
        self._inference_frames = 0
        self._emp_db_last_sync.clear()
        logger.info("Orchestrator reset (session=%s).", self.session_id)

    def _ensure_heatmaps(self, frame: np.ndarray) -> None:
        if self.heatmap_occupancy is None:
            h, w = frame.shape[:2]
            self.heatmap_occupancy = HeatmapGenerator(w, h, self.config)

    def _maybe_snapshot(self, ts: datetime) -> None:
        if self.db is None:
            return
        if (
            self._last_snapshot_ts is not None
            and (ts - self._last_snapshot_ts).total_seconds() < self.snapshot_interval
        ):
            return
        self._last_snapshot_ts = ts
        sm = self.seat_monitor.compute()
        self.db.add_snapshot(
            self.session_id,
            current_customers=self._active_persons,
            current_staff=sm.occupied_seats,
            occupied_tables=sm.occupied_seats,
            empty_tables=sm.away_seats + sm.unoccupied_seats,
            queue_length=sm.away_seats,
            avg_wait_seconds=0.0,
            fps=self._last_fps,
            extra={
                "avg_utilization_pct": sm.avg_utilization_pct,
                "total_on_seat_seconds": sm.total_on_seat_seconds,
                "total_away_seconds": sm.total_away_seconds,
            },
        )

    def metrics(self) -> OrchestratorMetrics:
        seat_dict = self.seat_monitor.compute().to_dict()
        perf = self.summarizer.summarize_live(
            self.seat_monitor, denominator_mode=self.config.seat_monitoring.denominator_mode
        )
        return OrchestratorMetrics(
            seats=seat_dict,
            performance=perf,
            alerts=[
                {
                    "alert_type": a.alert_type,
                    "severity": a.severity,
                    "message": a.message,
                    "seat_name": a.seat_name,
                }
                for a in self._last_alerts
            ],
            active_persons=self._active_persons,
            fps=self._last_fps,
        )

    def render_heatmap(self, overlay: bool = True) -> Optional[np.ndarray]:
        if self.heatmap_occupancy is None:
            return None
        base = self._last_frame if overlay else None
        return self.heatmap_occupancy.render(base_frame=base)

    def reload_zones(self) -> None:
        self.seat_monitor.reload_seats()
        if self.db and hasattr(self.engine, "set_exclusion_zones"):
            ex_zones = [
                z.points for z in self.db.get_zones(zone_type="exclusion") if z.points
            ]
            self.engine.set_exclusion_zones(ex_zones)

    def finalize(self) -> None:
        self.seat_monitor.finalize(utcnow())
        if self.db is not None:
            self.db.close_employee_attendance(self.session_id)
            if self._last_frame is not None:
                self._last_snapshot_ts = None
                self._maybe_snapshot(utcnow())
        logger.info("Orchestrator finalized (session=%s).", self.session_id)

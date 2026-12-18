from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime

from utils.timeutils import utcnow
from typing import Any, Dict, Iterator, List, Optional

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from config import Config, get_config
from database.models import (
    Alert,
    AnalyticsSnapshot,
    Base,
    DailySummary,
    EmployeeAttendanceModel,
    EmployeeModel,
    Report,
    SeatDailySummaryModel,
    SeatHourlySummaryModel,
    SeatSessionModel,
    Setting,
    TrackEvent,
    Visit,
    Zone,
)
from utils.logger import get_logger

logger = get_logger(__name__)


class DatabaseManager:
    def __init__(self, config: Optional[Config] = None) -> None:
        self.config = config or get_config()
        url = self.config.database_url

        connect_args: Dict[str, Any] = {}
        if url.startswith("sqlite"):
            connect_args["check_same_thread"] = False

        self.engine = create_engine(
            url,
            echo=self.config.database.echo,
            pool_pre_ping=self.config.database.pool_pre_ping,
            connect_args=connect_args,
            future=True,
        )
        self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False, future=True)
        logger.info("Database engine created (%s)", url)


    def create_all(self) -> None:
        Base.metadata.create_all(self.engine)
        logger.info("Database schema ensured (%d tables).", len(Base.metadata.tables))

    def drop_all(self) -> None:
        Base.metadata.drop_all(self.engine)
        logger.warning("All database tables dropped.")

    @contextmanager
    def session(self) -> Iterator[Session]:
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            logger.exception("Database transaction rolled back.")
            raise
        finally:
            session.close()


    def open_visit(
        self,
        session_id: str,
        track_id: int,
        entry_time: Optional[datetime] = None,
        role: str = "customer",
    ) -> int:
        with self.session() as s:
            visit = Visit(
                session_id=session_id,
                track_id=track_id,
                role=role,
                entry_time=entry_time or utcnow(),
                is_active=True,
            )
            s.add(visit)
            s.flush()
            return visit.id

    def close_visit(
        self,
        visit_id: int,
        exit_time: Optional[datetime] = None,
        trajectory: Optional[List] = None,
        max_occupancy_seen: Optional[int] = None,
    ) -> None:
        with self.session() as s:
            visit = s.get(Visit, visit_id)
            if visit is None:
                logger.warning("close_visit: no visit with id=%s", visit_id)
                return
            visit.exit_time = exit_time or utcnow()
            visit.duration_seconds = (visit.exit_time - visit.entry_time).total_seconds()
            visit.is_active = False
            if trajectory is not None:
                visit.trajectory = trajectory
            if max_occupancy_seen is not None:
                visit.max_occupancy_seen = max_occupancy_seen

    def close_stale_visits(self, session_id: str) -> int:
        with self.session() as s:
            stmt = select(Visit).where(Visit.session_id == session_id, Visit.is_active.is_(True))
            stale = s.scalars(stmt).all()
            now = utcnow()
            for visit in stale:
                visit.exit_time = now
                visit.duration_seconds = (now - visit.entry_time).total_seconds()
                visit.is_active = False
            return len(stale)

    def get_visits(
        self, session_id: Optional[str] = None, limit: Optional[int] = None
    ) -> List[Visit]:
        with self.session() as s:
            stmt = select(Visit).order_by(Visit.entry_time.desc())
            if session_id:
                stmt = stmt.where(Visit.session_id == session_id)
            if limit:
                stmt = stmt.limit(limit)
            return list(s.scalars(stmt).all())


    def log_event(
        self,
        session_id: str,
        track_id: int,
        event_type: str,
        role: str = "customer",
        zone_name: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        timestamp: Optional[datetime] = None,
    ) -> None:
        with self.session() as s:
            s.add(
                TrackEvent(
                    session_id=session_id,
                    track_id=track_id,
                    event_type=event_type,
                    role=role,
                    zone_name=zone_name,
                    details=details,
                    timestamp=timestamp or utcnow(),
                )
            )


    def add_snapshot(self, session_id: str, **kwargs: Any) -> None:
        known = {c.name for c in AnalyticsSnapshot.__table__.columns}
        fields = {k: v for k, v in kwargs.items() if k in known}
        extra = {k: v for k, v in kwargs.items() if k not in known}
        if extra:
            fields["extra"] = {**(fields.get("extra") or {}), **extra}
        with self.session() as s:
            s.add(AnalyticsSnapshot(session_id=session_id, **fields))

    def get_snapshots(
        self,
        session_id: Optional[str] = None,
        since: Optional[datetime] = None,
        limit: Optional[int] = None,
    ) -> List[AnalyticsSnapshot]:
        with self.session() as s:
            stmt = select(AnalyticsSnapshot).order_by(AnalyticsSnapshot.timestamp.asc())
            if session_id:
                stmt = stmt.where(AnalyticsSnapshot.session_id == session_id)
            if since:
                stmt = stmt.where(AnalyticsSnapshot.timestamp >= since)
            if limit:
                stmt = stmt.limit(limit)
            return list(s.scalars(stmt).all())


    def add_alert(
        self,
        alert_type: str,
        message: str,
        severity: str = "warning",
        session_id: Optional[str] = None,
        snapshot_path: Optional[str] = None,
    ) -> int:
        with self.session() as s:
            alert = Alert(
                alert_type=alert_type,
                message=message,
                severity=severity,
                session_id=session_id,
                snapshot_path=snapshot_path,
            )
            s.add(alert)
            s.flush()
            logger.info("Alert [%s/%s]: %s", severity, alert_type, message)
            return alert.id

    def get_alerts(
        self, unacknowledged_only: bool = False, limit: Optional[int] = 100
    ) -> List[Alert]:
        with self.session() as s:
            stmt = select(Alert).order_by(Alert.timestamp.desc())
            if unacknowledged_only:
                stmt = stmt.where(Alert.acknowledged.is_(False))
            if limit:
                stmt = stmt.limit(limit)
            return list(s.scalars(stmt).all())

    def acknowledge_alert(self, alert_id: int) -> None:
        with self.session() as s:
            alert = s.get(Alert, alert_id)
            if alert:
                alert.acknowledged = True


    def upsert_zone(
        self,
        name: str,
        zone_type: str,
        points: List,
        reserved: bool = False,
        enabled: bool = True,
        meta: Optional[Dict[str, Any]] = None,
    ) -> int:
        with self.session() as s:
            zone = s.scalars(select(Zone).where(Zone.name == name)).first()
            if zone is None:
                zone = Zone(name=name, zone_type=zone_type, points=points)
                s.add(zone)
            zone.zone_type = zone_type
            zone.points = points
            zone.reserved = reserved
            zone.enabled = enabled
            zone.meta = meta
            s.flush()
            return zone.id

    def get_zones(self, zone_type: Optional[str] = None, enabled_only: bool = True) -> List[Zone]:
        with self.session() as s:
            stmt = select(Zone).order_by(Zone.name.asc())
            if zone_type:
                stmt = stmt.where(Zone.zone_type == zone_type)
            if enabled_only:
                stmt = stmt.where(Zone.enabled.is_(True))
            return list(s.scalars(stmt).all())

    def delete_zone(self, zone_id: int) -> None:
        with self.session() as s:
            zone = s.get(Zone, zone_id)
            if zone:
                s.delete(zone)


    def upsert_daily_summary(self, summary_date: date, **kwargs: Any) -> None:
        with self.session() as s:
            summary = s.scalars(
                select(DailySummary).where(DailySummary.summary_date == summary_date)
            ).first()
            if summary is None:
                summary = DailySummary(summary_date=summary_date)
                s.add(summary)
            for key, value in kwargs.items():
                if hasattr(summary, key):
                    setattr(summary, key, value)

    def get_daily_summaries(self, limit: Optional[int] = 90) -> List[DailySummary]:
        with self.session() as s:
            stmt = select(DailySummary).order_by(DailySummary.summary_date.desc())
            if limit:
                stmt = stmt.limit(limit)
            return list(s.scalars(stmt).all())


    def add_report(
        self,
        title: str,
        report_type: str,
        file_path: str,
        period_start: Optional[datetime] = None,
        period_end: Optional[datetime] = None,
    ) -> int:
        with self.session() as s:
            report = Report(
                title=title,
                report_type=report_type,
                file_path=file_path,
                period_start=period_start,
                period_end=period_end,
            )
            s.add(report)
            s.flush()
            return report.id

    def get_reports(self, limit: Optional[int] = 100) -> List[Report]:
        with self.session() as s:
            stmt = select(Report).order_by(Report.generated_at.desc())
            if limit:
                stmt = stmt.limit(limit)
            return list(s.scalars(stmt).all())


    def set_setting(self, key: str, value: Any) -> None:
        with self.session() as s:
            setting = s.get(Setting, key)
            if setting is None:
                s.add(Setting(key=key, value=value))
            else:
                setting.value = value

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self.session() as s:
            setting = s.get(Setting, key)
            return setting.value if setting is not None else default

    def get_all_settings(self) -> Dict[str, Any]:
        with self.session() as s:
            return {row.key: row.value for row in s.scalars(select(Setting)).all()}


    def clear_analytics(self) -> Dict[str, int]:
        from sqlalchemy import delete

        removed: Dict[str, int] = {}
        with self.session() as s:
            for model in (
                SeatSessionModel,
                SeatHourlySummaryModel,
                SeatDailySummaryModel,
                Visit,
                TrackEvent,
                AnalyticsSnapshot,
                Alert,
                DailySummary,
                EmployeeAttendanceModel,
            ):
                result = s.execute(delete(model))
                removed[model.__tablename__] = result.rowcount or 0
        logger.warning("Cleared analytics data: %s", removed)
        return removed

    def table_counts(self) -> Dict[str, int]:
        with self.session() as s:
            return {
                "seat_sessions": int(s.scalar(select(func.count(SeatSessionModel.id))) or 0),
                "seat_daily": int(s.scalar(select(func.count(SeatDailySummaryModel.id))) or 0),
                "seat_zones": int(
                    s.scalar(select(func.count(Zone.id)).where(Zone.zone_type == "seat")) or 0
                ),
                "employees": int(s.scalar(select(func.count(EmployeeModel.id))) or 0),
                "alerts": int(s.scalar(select(func.count(Alert.id))) or 0),
                "reports": int(s.scalar(select(func.count(Report.id))) or 0),
            }

    # =========================================================================
    # EMPLOYEE SEAT MONITORING SESSIONS & TIME SUMMARIES
    # =========================================================================

    def get_seat_zones(self, enabled_only: bool = True) -> List[Zone]:
        return self.get_zones(zone_type="seat", enabled_only=enabled_only)

    def assign_employee_to_seat(
        self,
        seat_name: str,
        employee_code: Optional[str] = None,
        employee_name: Optional[str] = None,
        department: Optional[str] = None,
        **meta_updates: Any,
    ) -> bool:
        with self.session() as s:
            zone = s.scalars(
                select(Zone).where(Zone.name == seat_name, Zone.zone_type == "seat")
            ).first()
            if zone is None:
                return False
            meta = dict(zone.meta or {})
            if employee_code is not None:
                meta["employee_code"] = employee_code or None
            if employee_name is not None:
                meta["employee_name"] = employee_name
            if department is not None:
                meta["department"] = department or None
            for k, v in meta_updates.items():
                meta[k] = v
            zone.meta = meta
            return True

    def open_seat_session(
        self,
        run_session_id: str,
        seat_name: str,
        state: str,
        employee_code: Optional[str] = None,
        employee_name: str = "",
        department: Optional[str] = None,
        start_time: Optional[datetime] = None,
        avg_confidence: float = 0.0,
    ) -> int:
        ts = start_time or utcnow()
        with self.session() as s:
            rec = SeatSessionModel(
                run_session_id=run_session_id,
                seat_name=seat_name,
                employee_code=employee_code,
                employee_name=employee_name or seat_name,
                department=department,
                state=state,
                start_time=ts,
                end_time=ts,
                duration_seconds=0.0,
                is_active=True,
                avg_confidence=float(avg_confidence or 0.0),
            )
            s.add(rec)
            s.flush()
            return rec.id

    def update_seat_session(
        self,
        session_row_id: int,
        end_time: Optional[datetime] = None,
        duration_seconds: Optional[float] = None,
        avg_confidence: Optional[float] = None,
    ) -> None:
        with self.session() as s:
            rec = s.get(SeatSessionModel, session_row_id)
            if rec is None:
                return
            ts = end_time or utcnow()
            rec.end_time = ts
            rec.duration_seconds = (
                float(duration_seconds)
                if duration_seconds is not None
                else max(0.0, (ts - rec.start_time).total_seconds())
            )
            if avg_confidence is not None:
                rec.avg_confidence = float(avg_confidence)

    def close_seat_session(
        self,
        session_row_id: int,
        end_time: Optional[datetime] = None,
        duration_seconds: Optional[float] = None,
        avg_confidence: Optional[float] = None,
    ) -> None:
        with self.session() as s:
            rec = s.get(SeatSessionModel, session_row_id)
            if rec is None:
                return
            ts = end_time or utcnow()
            rec.end_time = ts
            rec.duration_seconds = (
                float(duration_seconds)
                if duration_seconds is not None
                else max(0.0, (ts - rec.start_time).total_seconds())
            )
            if avg_confidence is not None:
                rec.avg_confidence = float(avg_confidence)
            rec.is_active = False

    def close_stale_seat_sessions(
        self, run_session_id: str, ended_at: Optional[datetime] = None
    ) -> int:
        ts = ended_at or utcnow()
        with self.session() as s:
            stmt = select(SeatSessionModel).where(
                SeatSessionModel.run_session_id == run_session_id,
                SeatSessionModel.is_active.is_(True),
            )
            rows = list(s.scalars(stmt).all())
            for rec in rows:
                end_ts = rec.end_time if rec.end_time and rec.end_time > rec.start_time else ts
                rec.end_time = end_ts
                rec.duration_seconds = max(
                    float(rec.duration_seconds or 0.0),
                    (end_ts - rec.start_time).total_seconds(),
                )
                rec.is_active = False
            return len(rows)

    def get_seat_sessions(
        self,
        run_session_id: Optional[str] = None,
        seat_name: Optional[str] = None,
        employee_code: Optional[str] = None,
        state: Optional[str] = None,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
        limit: Optional[int] = 500,
    ) -> List[SeatSessionModel]:
        with self.session() as s:
            stmt = select(SeatSessionModel).order_by(SeatSessionModel.start_time.desc())
            if run_session_id:
                stmt = stmt.where(SeatSessionModel.run_session_id == run_session_id)
            if seat_name:
                stmt = stmt.where(SeatSessionModel.seat_name == seat_name)
            if employee_code:
                stmt = stmt.where(SeatSessionModel.employee_code == employee_code)
            if state:
                stmt = stmt.where(SeatSessionModel.state == state)
            if since:
                stmt = stmt.where(SeatSessionModel.start_time >= since)
            if until:
                stmt = stmt.where(SeatSessionModel.start_time <= until)
            if limit:
                stmt = stmt.limit(limit)
            rows = list(s.scalars(stmt).all())
            for r in rows:
                s.expunge(r)
            return rows

    def upsert_seat_hourly_summary(
        self,
        summary_date: date,
        hour: int,
        seat_name: str,
        *,
        employee_code: Optional[str] = None,
        employee_name: str = "",
        department: Optional[str] = None,
        on_seat_seconds: float = 0.0,
        away_seconds: float = 0.0,
        observed_seconds: float = 0.0,
        break_count: int = 0,
        increment: bool = False,
    ) -> None:
        with self.session() as s:
            row = s.scalars(
                select(SeatHourlySummaryModel).where(
                    SeatHourlySummaryModel.summary_date == summary_date,
                    SeatHourlySummaryModel.hour == int(hour),
                    SeatHourlySummaryModel.seat_name == seat_name,
                )
            ).first()
            if row is None:
                row = SeatHourlySummaryModel(
                    summary_date=summary_date,
                    hour=int(hour),
                    seat_name=seat_name,
                    employee_code=employee_code,
                    employee_name=employee_name or seat_name,
                    department=department,
                    on_seat_seconds=float(on_seat_seconds),
                    away_seconds=float(away_seconds),
                    observed_seconds=float(observed_seconds),
                    break_count=int(break_count),
                )
                s.add(row)
                return

            if employee_code is not None:
                row.employee_code = employee_code
            if employee_name:
                row.employee_name = employee_name
            if department is not None:
                row.department = department
            if increment:
                row.on_seat_seconds = float(row.on_seat_seconds or 0.0) + float(on_seat_seconds)
                row.away_seconds = float(row.away_seconds or 0.0) + float(away_seconds)
                row.observed_seconds = float(row.observed_seconds or 0.0) + float(observed_seconds)
                row.break_count = int(row.break_count or 0) + int(break_count)
            else:
                row.on_seat_seconds = float(on_seat_seconds)
                row.away_seconds = float(away_seconds)
                row.observed_seconds = float(observed_seconds)
                row.break_count = int(break_count)

    def get_seat_hourly_summaries(
        self,
        summary_date: Optional[date] = None,
        since_date: Optional[date] = None,
        until_date: Optional[date] = None,
        seat_name: Optional[str] = None,
        employee_code: Optional[str] = None,
    ) -> List[SeatHourlySummaryModel]:
        with self.session() as s:
            stmt = select(SeatHourlySummaryModel).order_by(
                SeatHourlySummaryModel.summary_date.asc(),
                SeatHourlySummaryModel.hour.asc(),
                SeatHourlySummaryModel.seat_name.asc(),
            )
            if summary_date is not None:
                stmt = stmt.where(SeatHourlySummaryModel.summary_date == summary_date)
            if since_date is not None:
                stmt = stmt.where(SeatHourlySummaryModel.summary_date >= since_date)
            if until_date is not None:
                stmt = stmt.where(SeatHourlySummaryModel.summary_date <= until_date)
            if seat_name:
                stmt = stmt.where(SeatHourlySummaryModel.seat_name == seat_name)
            if employee_code:
                stmt = stmt.where(SeatHourlySummaryModel.employee_code == employee_code)
            rows = list(s.scalars(stmt).all())
            for r in rows:
                s.expunge(r)
            return rows

    def upsert_seat_daily_summary(
        self, summary_date: date, seat_name: str, **kwargs: Any
    ) -> None:
        with self.session() as s:
            row = s.scalars(
                select(SeatDailySummaryModel).where(
                    SeatDailySummaryModel.summary_date == summary_date,
                    SeatDailySummaryModel.seat_name == seat_name,
                )
            ).first()
            if row is None:
                row = SeatDailySummaryModel(summary_date=summary_date, seat_name=seat_name)
                s.add(row)
            for key, value in kwargs.items():
                if hasattr(row, key):
                    setattr(row, key, value)

    def get_seat_daily_summaries(
        self,
        since_date: Optional[date] = None,
        until_date: Optional[date] = None,
        seat_name: Optional[str] = None,
        employee_code: Optional[str] = None,
        limit: Optional[int] = 500,
    ) -> List[SeatDailySummaryModel]:
        with self.session() as s:
            stmt = select(SeatDailySummaryModel).order_by(
                SeatDailySummaryModel.summary_date.desc(),
                SeatDailySummaryModel.seat_name.asc(),
            )
            if since_date is not None:
                stmt = stmt.where(SeatDailySummaryModel.summary_date >= since_date)
            if until_date is not None:
                stmt = stmt.where(SeatDailySummaryModel.summary_date <= until_date)
            if seat_name:
                stmt = stmt.where(SeatDailySummaryModel.seat_name == seat_name)
            if employee_code:
                stmt = stmt.where(SeatDailySummaryModel.employee_code == employee_code)
            if limit:
                stmt = stmt.limit(limit)
            rows = list(s.scalars(stmt).all())
            for r in rows:
                s.expunge(r)
            return rows

    # =========================================================================
    # EMPLOYEE FACE RECOGNITION REGISTRY & ATTENDANCE
    # =========================================================================

    def next_employee_code(self) -> str:
        with self.session() as s:
            codes = list(s.scalars(select(EmployeeModel.employee_code)).all())
        max_num = 0
        for code in codes:
            if code and code.upper().startswith("EMP-"):
                tail = code.split("-", 1)[1]
                if tail.isdigit():
                    max_num = max(max_num, int(tail))
        return f"EMP-{max_num + 1:03d}"

    def upsert_employee(
        self,
        employee_code: str,
        name: str,
        role: str = "sales_person",
        department: Optional[str] = None,
        embeddings: Optional[List[List[float]]] = None,
        face_image_path: Optional[str] = None,
        sample_images: Optional[List[str]] = None,
        is_active: bool = True,
    ) -> EmployeeModel:
        with self.session() as s:
            emp = s.scalars(
                select(EmployeeModel).where(EmployeeModel.employee_code == employee_code)
            ).first()
            if emp is None:
                emp = EmployeeModel(
                    employee_code=employee_code,
                    name=name,
                    role=role,
                    department=department,
                    embeddings=embeddings or [],
                    face_image_path=face_image_path,
                    sample_images=sample_images or ([] if not face_image_path else [face_image_path]),
                    is_active=is_active,
                )
                s.add(emp)
            else:
                emp.name = name
                emp.role = role
                emp.department = department
                emp.is_active = is_active
                if embeddings is not None:
                    emp.embeddings = embeddings
                if face_image_path is not None:
                    emp.face_image_path = face_image_path
                if sample_images is not None:
                    emp.sample_images = sample_images
            s.flush()
            s.expunge(emp)
            return emp

    def add_employee_embedding(
        self,
        employee_code: str,
        embedding: List[float],
        image_path: Optional[str] = None,
        max_samples: int = 10,
    ) -> bool:
        with self.session() as s:
            emp = s.scalars(
                select(EmployeeModel).where(EmployeeModel.employee_code == employee_code)
            ).first()
            if emp is None:
                return False
            embs = list(emp.embeddings or [])
            embs.append(embedding)
            if len(embs) > max_samples:
                embs = embs[-max_samples:]
            emp.embeddings = embs

            if image_path:
                samples = list(emp.sample_images or [])
                if image_path not in samples:
                    samples.append(image_path)
                if len(samples) > max_samples:
                    samples = samples[-max_samples:]
                emp.sample_images = samples
                if not emp.face_image_path:
                    emp.face_image_path = image_path
            return True

    def get_employees(self, active_only: bool = False) -> List[EmployeeModel]:
        with self.session() as s:
            stmt = select(EmployeeModel).order_by(EmployeeModel.employee_code.asc())
            if active_only:
                stmt = stmt.where(EmployeeModel.is_active.is_(True))
            rows = list(s.scalars(stmt).all())
            for r in rows:
                s.expunge(r)
            return rows

    def get_employee(self, employee_code: str) -> Optional[EmployeeModel]:
        with self.session() as s:
            emp = s.scalars(
                select(EmployeeModel).where(EmployeeModel.employee_code == employee_code)
            ).first()
            if emp is not None:
                s.expunge(emp)
            return emp

    def delete_employee(self, employee_code: str) -> bool:
        with self.session() as s:
            emp = s.scalars(
                select(EmployeeModel).where(EmployeeModel.employee_code == employee_code)
            ).first()
            if emp is None:
                return False
            s.delete(emp)
            return True

    def update_employee_last_seen(
        self, employee_code: str, seen_at: Optional[datetime] = None
    ) -> None:
        with self.session() as s:
            emp = s.scalars(
                select(EmployeeModel).where(EmployeeModel.employee_code == employee_code)
            ).first()
            if emp is not None:
                emp.last_seen = seen_at or utcnow()

    def record_employee_sighting(
        self,
        session_id: str,
        employee_code: str,
        employee_name: str,
        role: str = "sales_person",
        global_id: Optional[str] = None,
        seen_at: Optional[datetime] = None,
        confidence: float = 0.0,
        snapshot_path: Optional[str] = None,
    ) -> int:
        ts = seen_at or utcnow()
        with self.session() as s:
            rec = s.scalars(
                select(EmployeeAttendanceModel).where(
                    EmployeeAttendanceModel.session_id == session_id,
                    EmployeeAttendanceModel.employee_code == employee_code,
                    EmployeeAttendanceModel.is_present.is_(True),
                )
            ).first()
            if rec is None:
                rec = EmployeeAttendanceModel(
                    session_id=session_id,
                    employee_code=employee_code,
                    employee_name=employee_name,
                    role=role,
                    global_id=global_id,
                    first_seen=ts,
                    last_seen=ts,
                    duration_seconds=0.0,
                    confidence=confidence,
                    sighting_count=1,
                    snapshot_path=snapshot_path,
                    is_present=True,
                )
                s.add(rec)
                s.flush()
                return rec.id
            rec.last_seen = ts
            rec.duration_seconds = max(0.0, (ts - rec.first_seen).total_seconds())
            rec.sighting_count = int(rec.sighting_count or 0) + 1
            if confidence > (rec.confidence or 0.0):
                rec.confidence = confidence
            if global_id:
                rec.global_id = global_id
            if snapshot_path and not rec.snapshot_path:
                rec.snapshot_path = snapshot_path
            return rec.id

    def close_employee_attendance(
        self,
        session_id: str,
        employee_code: Optional[str] = None,
        ended_at: Optional[datetime] = None,
    ) -> int:
        ts = ended_at or utcnow()
        with self.session() as s:
            stmt = select(EmployeeAttendanceModel).where(
                EmployeeAttendanceModel.session_id == session_id,
                EmployeeAttendanceModel.is_present.is_(True),
            )
            if employee_code:
                stmt = stmt.where(EmployeeAttendanceModel.employee_code == employee_code)
            rows = list(s.scalars(stmt).all())
            for rec in rows:
                rec.last_seen = ts
                rec.duration_seconds = max(
                    rec.duration_seconds or 0.0,
                    (ts - rec.first_seen).total_seconds(),
                )
                rec.is_present = False
            return len(rows)

    def get_employee_attendance(
        self,
        session_id: Optional[str] = None,
        employee_code: Optional[str] = None,
        limit: Optional[int] = 200,
    ) -> List[EmployeeAttendanceModel]:
        with self.session() as s:
            stmt = select(EmployeeAttendanceModel).order_by(EmployeeAttendanceModel.last_seen.desc())
            if session_id:
                stmt = stmt.where(EmployeeAttendanceModel.session_id == session_id)
            if employee_code:
                stmt = stmt.where(EmployeeAttendanceModel.employee_code == employee_code)
            if limit:
                stmt = stmt.limit(limit)
            rows = list(s.scalars(stmt).all())
            for r in rows:
                s.expunge(r)
            return rows

    def count_visits(self, session_id: Optional[str] = None, role: Optional[str] = None) -> int:
        with self.session() as s:
            stmt = select(func.count(Visit.id))
            if session_id:
                stmt = stmt.where(Visit.session_id == session_id)
            if role:
                stmt = stmt.where(Visit.role == role)
            return int(s.scalar(stmt) or 0)


_DB: Optional[DatabaseManager] = None


def get_db() -> DatabaseManager:
    global _DB
    if _DB is None:
        _DB = DatabaseManager()
        _DB.create_all()
    return _DB


def reset_db() -> None:
    global _DB
    if _DB is not None:
        _DB.engine.dispose()
    _DB = None

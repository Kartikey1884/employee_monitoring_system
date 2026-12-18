from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import streamlit as st

from config import get_config
from database.manager import DatabaseManager, get_db
from engine.runner import LiveRunner, RunnerState
from pipeline.orchestrator import AnalyticsOrchestrator
from tracking.face_recognizer import EmployeeFaceRegistry
from utils.logger import get_logger

logger = get_logger(__name__)


def get_config_cached():
    return get_config()


@st.cache_resource(show_spinner=False)
def get_database() -> DatabaseManager:
    return get_db()


def apply_saved_settings(db, cfg) -> None:
    for key, value in db.get_all_settings().items():
        parts = key.split(".")
        if len(parts) != 2:
            continue
        section = getattr(cfg, parts[0], None)
        if section is not None and hasattr(section, parts[1]):
            try:
                setattr(section, parts[1], value)
            except Exception:
                logger.debug("Skipped invalid setting %s=%r", key, value)


def ensure_state() -> None:
    ss = st.session_state
    ss.setdefault("orchestrator", None)
    ss.setdefault("runner", None)
    ss.setdefault("source_label", "")
    ss.setdefault("running", False)
    if not ss.get("_settings_loaded"):
        try:
            apply_saved_settings(get_database(), get_config())
        except Exception:
            logger.exception("Failed to apply saved settings.")
        ss["_settings_loaded"] = True


def get_orchestrator(create: bool = True) -> Optional[AnalyticsOrchestrator]:
    ss = st.session_state
    if ss.get("orchestrator") is None and create:
        ss["orchestrator"] = AnalyticsOrchestrator(
            config=get_config(),
            db=get_database(),
            session_id=datetime.now().strftime("session_%Y%m%d_%H%M%S"),
        )
    return ss.get("orchestrator")


def start_source(
    source: Union[int, str, Path],
    label: str,
    realtime: Optional[bool] = None,
    record_path: Optional[Union[str, Path]] = None,
    loop: bool = False,
) -> LiveRunner:
    stop_source()
    orch = AnalyticsOrchestrator(
        config=get_config(),
        db=get_database(),
        session_id=datetime.now().strftime("session_%Y%m%d_%H%M%S"),
    )
    runner = LiveRunner(
        orch, source=source, realtime=realtime, record_path=record_path, loop=loop
    )
    runner.start()
    ss = st.session_state
    ss["orchestrator"] = orch
    ss["runner"] = runner
    ss["source_label"] = label
    ss["running"] = True
    logger.info("Dashboard started source: %s", label)
    return runner


def stop_source() -> None:
    ss = st.session_state
    runner: Optional[LiveRunner] = ss.get("runner")
    if runner is not None:
        runner.stop()
    orch: Optional[AnalyticsOrchestrator] = ss.get("orchestrator")
    if orch is not None:
        try:
            orch.finalize()
        except Exception:
            logger.exception("Error finalising orchestrator.")
    ss["runner"] = None
    ss["running"] = False


def reset_all() -> Dict[str, int]:
    stop_source()
    removed: Dict[str, int] = {}
    try:
        removed = get_database().clear_analytics()
    except Exception:
        logger.exception("Failed to clear analytics data.")
    ss = st.session_state
    ss["orchestrator"] = None
    ss["source_label"] = ""
    logger.info("Owner reset: cleared %s", removed)
    return removed


def is_running() -> bool:
    runner: Optional[LiveRunner] = st.session_state.get("runner")
    return runner is not None and runner.is_running


def runner_state() -> Optional[RunnerState]:
    runner: Optional[LiveRunner] = st.session_state.get("runner")
    return runner.state if runner is not None else None


def get_latest_frame_result() -> Optional[Any]:
    runner: Optional[LiveRunner] = st.session_state.get("runner")
    return runner.get_latest() if runner is not None else None


def get_employee_registry() -> EmployeeFaceRegistry:
    orch = get_orchestrator(create=False)
    gallery = getattr(orch.engine.manager, "gallery", None) if orch is not None else None
    if gallery is not None and getattr(gallery, "employee_registry", None) is not None:
        return gallery.employee_registry

    ss = st.session_state
    reg: Optional[EmployeeFaceRegistry] = ss.get("_employee_registry")
    if reg is None:
        reg = EmployeeFaceRegistry(config=get_config(), db=get_database())
        ss["_employee_registry"] = reg
    return reg


def reload_employees_in_orchestrator() -> int:
    orch = get_orchestrator(create=False)
    if orch is not None and hasattr(orch, "reload_employees"):
        return orch.reload_employees()
    reg = st.session_state.get("_employee_registry")
    if reg is not None:
        return reg.reload()
    return 0


def reload_zones_in_orchestrator() -> None:
    orch = get_orchestrator(create=False)
    if orch is not None and hasattr(orch, "reload_zones"):
        orch.reload_zones()


def enroll_person_as_employee(
    global_id: str,
    employee_code: str,
    name: str,
    role: str = "staff",
    department: Optional[str] = None,
) -> Tuple[bool, str]:
    import cv2

    orch = get_orchestrator(create=False)
    gallery = getattr(orch.engine.manager, "gallery", None) if orch is not None else None
    if gallery is None:
        return False, "No active person gallery available."

    person = gallery.get_person(global_id)
    if person is None:
        return False, f"Person {global_id} not found."

    registry = gallery.employee_registry
    source_img = None
    if person.thumbnail_path and Path(person.thumbnail_path).exists():
        source_img = cv2.imread(person.thumbnail_path)

    ok, msg = registry.enroll_from_embeddings(
        employee_code=employee_code,
        name=name,
        embeddings=person.face_embeddings,
        role=role,
        department=department,
        source_image=source_img,
    )
    if ok:
        person.employee_code = employee_code.strip().upper()
        person.display_name = name.strip()
        person.role = role
        if orch is not None:
            orch.engine.manager.set_person_role(global_id, role=role, name=name.strip())
            orch.reload_employees()
    return ok, msg

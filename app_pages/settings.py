from __future__ import annotations

import os
from pathlib import Path
from typing import Any, List, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from dashboard import state
from dashboard.components.llm_config_card import render_llm_config_card
from dashboard.components.seat_canvas import seat_zone_canvas

st.title("Settings & seat zone setup")
st.caption("Calibrate seat polygons on camera frames, configure shift criteria weights, and tune detection")

cfg = state.get_config_cached()
db = state.get_database()


def _load_reference_frame() -> Tuple[np.ndarray, str]:
    mode = st.segmented_control(
        "Reference frame source",
        ["Live feed frame", "Sample frame from video", "Upload image", "Blank canvas"],
        default="Live feed frame" if state.get_latest_frame_result() is not None else "Sample frame from video",
        key="zone_ref_source",
    )

    if mode == "Live feed frame":
        result = state.get_latest_frame_result()
        if result is not None:
            return result.raw_frame.copy(), "live camera frame"
        st.caption("No live feed active right now; falling back to sample video or blank canvas.")

    if mode == "Sample frame from video":
        videos: List[Path] = []
        for scan_dir in [cfg.paths.uploads, cfg.paths.outputs / "uploads", cfg.paths.sample_videos, cfg.paths.videos]:
            if scan_dir.exists():
                for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv", "*.m4v"):
                    videos.extend(list(scan_dir.glob(ext)))
        unique_videos = sorted({str(p.resolve()): p for p in videos}.values(), key=lambda p: p.stat().st_mtime, reverse=True)
        if unique_videos:
            sel_vid = st.selectbox(
                "Pick video to extract a calibration frame",
                [str(p) for p in unique_videos],
                format_func=lambda v: Path(v).name,
                key="zone_vid_select",
            )
            frame_idx = int(st.number_input("Frame number", min_value=0, value=0, step=15, key="zone_vid_frame_idx"))
            cap = cv2.VideoCapture(sel_vid)
            if cap.isOpened():
                total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
                target_idx = min(frame_idx, total - 1)
                frame = None
                ok = False
                if target_idx <= 150:
                    for _ in range(target_idx + 1):
                        ok, frame = cap.read()
                        if not ok:
                            break
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                    ok, frame = cap.read()
                cap.release()
                if ok and frame is not None:
                    return frame, f"{Path(sel_vid).name} (frame {target_idx})"
            cap.release()

    if mode == "Upload image":
        up = st.file_uploader("Upload camera snapshot", type=["jpg", "jpeg", "png"], key="zone_img_up")
        if up is not None:
            arr = np.frombuffer(up.getbuffer(), np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                return img, up.name

    c1, c2 = st.columns(2)
    w = int(c1.number_input("Canvas width", 320, 3840, 960, 20, key="zone_blank_w"))
    h = int(c2.number_input("Canvas height", 240, 2160, 1080, 20, key="zone_blank_h"))
    return np.full((h, w, 3), 26, dtype=np.uint8), f"blank canvas ({w}x{h})"


def _clean_points(df: pd.DataFrame) -> List[List[int]]:
    pts: List[List[int]] = []
    for _, row in df.iterrows():
        x, y = row.get("x"), row.get("y")
        if pd.notna(x) and pd.notna(y):
            pts.append([int(x), int(y)])
    return pts


tab_zones, tab_policy, tab_det, tab_data = st.tabs(
    ["Seat zones calibration", "Criteria & shift policy", "Detection, camera & AI", "Database & reset"],
    on_change="rerun",
)

if tab_zones.open:
    with tab_zones:
        frame, src_desc = _load_reference_frame()
        h, w = frame.shape[:2]
        st.caption(f"Calibrating over: **{src_desc}** ({w}×{h} px)")

        existing_zones = db.get_zones(enabled_only=False)
        canvas_zones = [
            {
                "name": z.name,
                "label": (
                    f"{z.name} ({(z.meta or {}).get('employee_name')})"
                    if (z.meta or {}).get("employee_name") and (z.meta or {}).get("employee_name") != z.name
                    else z.name
                ),
                "points": z.points,
                "color": "#ff7675" if z.zone_type == "exclusion" else "#00cec9",
            }
            for z in existing_zones
        ]

        default_pts = [
            [int(w * 0.35), int(h * 0.35)],
            [int(w * 0.65), int(h * 0.35)],
            [int(w * 0.65), int(h * 0.65)],
            [int(w * 0.35), int(h * 0.65)],
        ]
        st.session_state.setdefault("seat_draft_points", default_pts)
        st.session_state.setdefault("seat_draft_version", 1)

        def _on_canvas_polygon() -> None:
            comp = st.session_state.get("seat_zone_canvas_widget")
            pts = getattr(comp, "polygon", None) if comp is not None else None
            if isinstance(comp, dict):
                pts = comp.get("polygon")
            if pts and len(pts) >= 3:
                st.session_state["seat_draft_points"] = [[int(p[0]), int(p[1])] for p in pts]
                st.session_state["seat_draft_version"] += 1

        col_canvas, col_form = st.columns([3, 2])
        with col_canvas:
            seat_zone_canvas(
                frame,
                existing_zones=canvas_zones,
                draft_points=st.session_state["seat_draft_points"],
                draft_key=f"v{st.session_state['seat_draft_version']}",
                key="seat_zone_canvas_widget",
                on_polygon_change=_on_canvas_polygon,
            )

        with col_form:
            with st.container(border=True):
                st.subheader("Save seat or exclusion zone")
                ztype = st.segmented_control(
                    "Zone type",
                    ["seat", "exclusion"],
                    default="seat",
                    key="zone_type_sel",
                )
                next_seat_idx = sum(1 for z in existing_zones if z.zone_type == "seat") + 1
                zname = st.text_input(
                    "Zone name",
                    value=f"Seat {next_seat_idx:02d}" if ztype == "seat" else "Exclusion 01",
                    key=f"zone_name_input_{ztype}",
                )

                employees = db.get_employees(active_only=True)
                emp_choices = ["(Unassigned)"] + [f"{e.employee_code} · {e.name}" for e in employees]
                emp_by_code = {e.employee_code: e for e in employees}

                emp_code = None
                emp_name = zname
                dept = None
                shift_start = cfg.seat_monitoring.default_shift_start
                shift_end = cfg.seat_monitoring.default_shift_end
                target_pct = float(cfg.seat_monitoring.target_utilization_pct)
                allowed_brk = float(cfg.seat_monitoring.allowed_break_minutes)

                if ztype == "seat":
                    sel_emp = st.selectbox("Assign employee (optional)", emp_choices, key="zone_emp_sel")
                    if sel_emp != "(Unassigned)":
                        emp_code = sel_emp.split(" · ", 1)[0].strip()
                        emp_obj = emp_by_code.get(emp_code)
                        emp_name = emp_obj.name if emp_obj else sel_emp
                        dept = emp_obj.department if emp_obj else None
                    c_s1, c_s2 = st.columns(2)
                    shift_start = c_s1.text_input("Shift start", value=shift_start, key="zone_sh_start")
                    shift_end = c_s2.text_input("Shift end", value=shift_end, key="zone_sh_end")
                    c_t1, c_t2 = st.columns(2)
                    target_pct = float(c_t1.number_input("Target util %", 10.0, 100.0, target_pct, 1.0, key="zone_tgt_pct"))
                    allowed_brk = float(c_t2.number_input("Allowed break (m)", 0.0, 240.0, allowed_brk, 5.0, key="zone_brk_min"))

                st.caption("Polygon coordinates (edit manually or drag on the frame)")
                pts_df = pd.DataFrame(st.session_state["seat_draft_points"], columns=["x", "y"])
                edited_pts = st.data_editor(
                    pts_df,
                    num_rows="dynamic",
                    hide_index=True,
                    height=180,
                    key=f"zone_pts_editor_{st.session_state['seat_draft_version']}",
                )
                clean_pts = _clean_points(edited_pts)
                can_save = bool(zname.strip()) and len(clean_pts) >= 3

                if st.button("Save zone", icon=":material/save:", type="primary", disabled=not can_save, width="stretch"):
                    meta = (
                        {
                            "employee_code": emp_code,
                            "employee_name": emp_name,
                            "department": dept,
                            "shift_start": shift_start.strip(),
                            "shift_end": shift_end.strip(),
                            "target_utilization_pct": target_pct,
                            "allowed_break_minutes": allowed_brk,
                        }
                        if ztype == "seat"
                        else None
                    )
                    db.upsert_zone(zname.strip(), ztype, clean_pts, enabled=True, meta=meta)
                    state.reload_zones_in_orchestrator()
                    st.success(f"Saved {ztype} zone '{zname.strip()}' ({len(clean_pts)} pts).")
                    st.rerun()

        st.subheader(f"Configured zones ({len(existing_zones)})")
        if not existing_zones:
            st.caption("No zones saved yet.")
        else:
            for z in existing_zones:
                meta = z.meta or {}
                owner = meta.get("employee_name") or "Unassigned"
                with st.container(border=True):
                    c1, c2, c3, c4, c5 = st.columns([2, 2, 1, 1, 1], vertical_alignment="center")
                    c1.markdown(f"**{z.name}** (`{z.zone_type}`)")
                    c2.caption(f"Employee: {owner}" if z.zone_type == "seat" else f"{len(z.points)} points")
                    c3.badge("Enabled" if z.enabled else "Disabled", color="green" if z.enabled else "gray")
                    if c4.button("Toggle", key=f"tog_zone_{z.id}"):
                        db.upsert_zone(z.name, z.zone_type, z.points, reserved=z.reserved, enabled=not z.enabled, meta=z.meta)
                        state.reload_zones_in_orchestrator()
                        st.rerun()
                    if c5.button("Delete", key=f"del_zone_{z.id}"):
                        db.delete_zone(z.id)
                        state.reload_zones_in_orchestrator()
                        st.rerun()

if tab_policy.open:
    with tab_policy:
        scfg = cfg.seat_monitoring
        st.subheader("Zone state machine timings")
        p1, p2, p3, p4 = st.columns(4)
        entry_deb = p1.number_input("Entry debounce (s)", 0.0, 30.0, float(scfg.entry_debounce_seconds), 0.5)
        grace_to = p2.number_input("Occlusion grace (s)", 0.0, 120.0, float(scfg.grace_timeout_seconds), 1.0)
        ov_modes = ["center_or_iou", "center", "iou"]
        ov_mode = p3.selectbox("Seat match mode", ov_modes, index=ov_modes.index(scfg.overlap_mode) if scfg.overlap_mode in ov_modes else 0)
        min_ov = p4.slider("Min box overlap", 0.05, 0.80, float(scfg.min_bbox_overlap), 0.05)

        st.subheader("Default shift schedule & break policy")
        s1, s2, s3, s4 = st.columns(4)
        def_start = s1.text_input("Shift start (HH:MM)", value=scfg.default_shift_start)
        def_end = s2.text_input("Shift end (HH:MM)", value=scfg.default_shift_end)
        unpaid_brk = s3.number_input("Unpaid lunch (min)", 0.0, 180.0, float(scfg.unpaid_break_minutes), 5.0)
        denom_opts = ["observed", "shift"]
        def_denom = s4.selectbox("Default benchmark", denom_opts, index=denom_opts.index(scfg.denominator_mode) if scfg.denominator_mode in denom_opts else 0)

        t1, t2, t3, t4 = st.columns(4)
        tgt_util = t1.slider("Target utilization %", 50.0, 100.0, float(scfg.target_utilization_pct), 1.0)
        allow_brk = t2.number_input("Allowed paid break (m)", 0.0, 180.0, float(scfg.allowed_break_minutes), 5.0)
        focus_min = t3.number_input("Focus block threshold (m)", 5.0, 120.0, float(scfg.focus_block_minutes), 5.0)
        abs_alert = t4.number_input("Away alert threshold (s)", 0.0, 7200.0, float(scfg.prolonged_absence_alert_seconds), 60.0)

        st.subheader("Performance criteria weights (auto-normalized)")
        w1, w2, w3, w4 = st.columns(4)
        wu = w1.slider("Utilization weight", 0.0, 1.0, float(scfg.weight_utilization), 0.05)
        wb = w2.slider("Break compliance weight", 0.0, 1.0, float(scfg.weight_break_compliance), 0.05)
        wf = w3.slider("Focus continuity weight", 0.0, 1.0, float(scfg.weight_focus_continuity), 0.05)
        wa = w4.slider("Shift adherence weight", 0.0, 1.0, float(scfg.weight_shift_adherence), 0.05)

        if st.button("Save policy & criteria weights", icon=":material/save:", type="primary"):
            updates = {
                "seat_monitoring.entry_debounce_seconds": float(entry_deb),
                "seat_monitoring.grace_timeout_seconds": float(grace_to),
                "seat_monitoring.overlap_mode": ov_mode,
                "seat_monitoring.min_bbox_overlap": float(min_ov),
                "seat_monitoring.default_shift_start": def_start.strip(),
                "seat_monitoring.default_shift_end": def_end.strip(),
                "seat_monitoring.unpaid_break_minutes": float(unpaid_brk),
                "seat_monitoring.denominator_mode": def_denom,
                "seat_monitoring.target_utilization_pct": float(tgt_util),
                "seat_monitoring.allowed_break_minutes": float(allow_brk),
                "seat_monitoring.focus_block_minutes": float(focus_min),
                "seat_monitoring.prolonged_absence_alert_seconds": float(abs_alert),
                "seat_monitoring.weight_utilization": float(wu),
                "seat_monitoring.weight_break_compliance": float(wb),
                "seat_monitoring.weight_focus_continuity": float(wf),
                "seat_monitoring.weight_shift_adherence": float(wa),
            }
            for key, val in updates.items():
                sect, attr = key.split(".")
                setattr(getattr(cfg, sect), attr, val)
                db.set_setting(key, val)
            st.success("Seat monitoring policy saved.")

if tab_det.open:
    with tab_det:
        st.subheader("Seated person detection thresholds")
        d1, d2, d3 = st.columns(3)
        conf = d1.slider("YOLO confidence", 0.1, 0.9, float(cfg.detection.confidence), 0.05)
        iou = d2.slider("YOLO IoU", 0.1, 0.9, float(cfg.detection.iou), 0.05)
        track_act = d3.slider("Track activation", 0.1, 0.9, float(cfg.tracking.track_activation_threshold), 0.05)

        d4, d5, d6 = st.columns(3)
        min_ar = d4.slider("Min seated aspect ratio (H/W)", 0.25, 1.2, float(cfg.detection.min_aspect_ratio), 0.05)
        min_h = d5.number_input("Min box height (px)", 12, 200, int(cfg.detection.min_height_px), 2)
        min_area = d6.number_input("Min box area (px²)", 100, 5000, int(cfg.detection.min_area_px), 50)

        st.subheader("Compute & remote GPU")
        c1, c2 = st.columns(2)
        devs = ["auto", "cpu", "cuda:0", "mps"]
        dev = c1.selectbox("Inference device", devs, index=devs.index(cfg.detection.device) if cfg.detection.device in devs else 0)
        remote_url = c2.text_input("Remote GPU endpoint (optional)", value=cfg.detection.remote_endpoint or "")

        if st.button("Apply & save detection settings", icon=":material/save:", type="primary"):
            updates = {
                "detection.confidence": float(conf),
                "detection.iou": float(iou),
                "detection.min_aspect_ratio": float(min_ar),
                "detection.min_height_px": int(min_h),
                "detection.min_area_px": int(min_area),
                "detection.device": dev,
                "tracking.track_activation_threshold": float(track_act),
            }
            for key, val in updates.items():
                sect, attr = key.split(".")
                setattr(getattr(cfg, sect), attr, val)
                db.set_setting(key, val)

            clean_remote = remote_url.strip() or None
            cfg.detection.remote_endpoint = clean_remote
            try:
                from dotenv import set_key, unset_key

                env_file = cfg.paths.root / ".env"
                env_file.touch(exist_ok=True)
                for env_k in ("GPU_ENDPOINT_URL", "CAFE_DETECTION_REMOTE_ENDPOINT"):
                    if clean_remote:
                        os.environ[env_k] = clean_remote
                        set_key(str(env_file), env_k, clean_remote, quote_mode="never")
                    else:
                        os.environ.pop(env_k, None)
                        unset_key(str(env_file), env_k)
            except Exception:
                pass
            st.success("Detection settings applied and saved.")

        render_llm_config_card(cfg, db, expanded=False)

if tab_data.open:
    with tab_data:
        st.subheader("Database record counts")
        counts = db.table_counts()
        with st.container(horizontal=True):
            for name, n in counts.items():
                st.metric(name.replace("_", " ").title(), n, border=True)

        st.subheader("Reset analytics data")
        confirm = st.checkbox("I understand this permanently clears seat sessions, summaries, and alerts.")
        with st.container(horizontal=True):
            if st.button("Clear seat analytics (keep zones & employees)", disabled=not confirm):
                removed = state.reset_all()
                st.success(f"Cleared {sum(removed.values())} analytics records.")
                st.rerun()
            if st.button("Full database reset (drops all tables)", disabled=not confirm):
                state.stop_source()
                db.drop_all()
                db.create_all()
                st.session_state["orchestrator"] = None
                st.success("Database recreated cleanly.")
                st.rerun()

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from dashboard import state
from dashboard.components.cards import app_header, empty_state, kpi_row, section_title, status_pill
from dashboard.theme import PALETTE
from utils.image import bgr_to_rgb


def _decode_uploaded_image(uploaded_file) -> Optional[np.ndarray]:
    if uploaded_file is None:
        return None
    data = np.frombuffer(uploaded_file.getvalue(), np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _format_duration(seconds: float) -> str:
    s = int(seconds or 0)
    m, sec = divmod(s, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h {m}m {sec}s"
    if m > 0:
        return f"{m}m {sec}s"
    return f"{sec}s"


def _draw_face_preview(image: np.ndarray, bbox) -> np.ndarray:
    canvas = image.copy()
    x1, y1, x2, y2 = (int(v) for v in bbox)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 215, 255), 3)
    return canvas


def _render_enrolled_directory(registry, db, gallery) -> None:
    employees = registry.list_employees(active_only=False)
    if not employees:
        empty_state(
            "No employees enrolled yet",
            ":material/badge:",
            "Switch to the 'Enroll employee face' tab to register employees with a photo, webcam snapshot, or detected person.",
        )
        return

    live_by_code = {}
    if gallery is not None:
        for person in gallery.get_all_persons():
            if person.employee_code:
                live_by_code[person.employee_code] = person

    section_title(f"Enrolled Employee Directory ({len(employees)})", "🪪")
    cols = st.columns(3)
    for idx, emp in enumerate(employees):
        live_p = live_by_code.get(emp.employee_code)
        with cols[idx % 3]:
            with st.container(border=True):
                h1, h2 = st.columns([2, 1])
                with h1:
                    role_label = "Sales Agent" if emp.role == "sales_person" else "Floor Staff"
                    st.markdown(f"**{emp.employee_code}** · `{role_label}`")
                with h2:
                    if not emp.is_active:
                        st.markdown(status_pill("Disabled", "err"), unsafe_allow_html=True)
                    elif live_p and live_p.is_active:
                        st.markdown(status_pill("On Floor", "ok"), unsafe_allow_html=True)
                    else:
                        st.markdown(status_pill("Offline", "idle"), unsafe_allow_html=True)

                if emp.face_image_path and Path(emp.face_image_path).exists():
                    st.image(emp.face_image_path, width="stretch")
                else:
                    st.markdown(
                        "<div style='height:110px;display:flex;align-items:center;justify-content:center;"
                        "background:#1e2330;border-radius:8px;font-size:2rem;'>🪪</div>",
                        unsafe_allow_html=True,
                    )

                st.markdown(f"**Name:** {emp.name}")
                if emp.department:
                    st.caption(f"Department: {emp.department}")
                st.caption(f"Face samples: `{len(emp.embeddings)}`")

                if live_p is not None:
                    conf_pct = f"{int(live_p.face_confidence * 100)}%" if live_p.face_confidence > 0 else "Matched"
                    st.caption(
                        f"Live session: `{live_p.global_id}` · Match `{conf_pct}` · Stay `{_format_duration(live_p.total_dwell_seconds)}`"
                    )
                elif emp.last_seen:
                    st.caption(f"Last recognized: {emp.last_seen.strftime('%Y-%m-%d %H:%M:%S')}")
                else:
                    st.caption("Not seen on camera yet")

                with st.expander("Manage employee"):
                    edit_name = st.text_input(
                        "Full name",
                        value=emp.name,
                        key=f"emp_edit_name_{emp.employee_code}",
                    )
                    role_opts = ["sales_person", "staff"]
                    edit_role = st.selectbox(
                        "Role",
                        role_opts,
                        index=role_opts.index(emp.role) if emp.role in role_opts else 0,
                        format_func=lambda r: "Sales Agent (sales_person)" if r == "sales_person" else "Floor Staff (staff)",
                        key=f"emp_edit_role_{emp.employee_code}",
                    )
                    edit_dept = st.text_input(
                        "Department / Title",
                        value=emp.department or "",
                        key=f"emp_edit_dept_{emp.employee_code}",
                    )
                    edit_active = st.checkbox(
                        "Recognition active",
                        value=emp.is_active,
                        key=f"emp_edit_active_{emp.employee_code}",
                    )

                    extra_sample = st.file_uploader(
                        "Add extra face angle photo",
                        type=["jpg", "jpeg", "png", "webp"],
                        key=f"emp_sample_up_{emp.employee_code}",
                    )
                    if extra_sample is not None:
                        if st.button(
                            "Add face sample",
                            key=f"emp_add_sample_btn_{emp.employee_code}",
                            width="stretch",
                        ):
                            img = _decode_uploaded_image(extra_sample)
                            if img is not None:
                                ok, msg, _ = registry.enroll_employee(
                                    employee_code=emp.employee_code,
                                    name=edit_name,
                                    image=img,
                                    role=edit_role,
                                    department=edit_dept or None,
                                    append_sample=True,
                                )
                                if ok:
                                    state.reload_employees_in_orchestrator()
                                    st.success(msg)
                                    st.rerun()
                                else:
                                    st.error(msg)

                    c_save, c_del = st.columns(2)
                    with c_save:
                        if st.button(
                            "Save",
                            key=f"emp_save_{emp.employee_code}",
                            width="stretch",
                            type="primary",
                        ):
                            registry.update_employee_metadata(
                                employee_code=emp.employee_code,
                                name=edit_name,
                                role=edit_role,
                                department=edit_dept or None,
                                is_active=edit_active,
                            )
                            state.reload_employees_in_orchestrator()
                            st.success("Employee updated.")
                            st.rerun()
                    with c_del:
                        if st.button(
                            "Delete",
                            key=f"emp_del_{emp.employee_code}",
                            width="stretch",
                        ):
                            registry.remove_employee(emp.employee_code)
                            state.reload_employees_in_orchestrator()
                            st.warning(f"Removed {emp.employee_code}.")
                            st.rerun()


def _render_enrollment_panel(registry, gallery) -> None:
    section_title("Enroll Employee for Face Recognition", "📸")
    st.caption(
        "Register employees once using photos, webcam capture, or an already detected person. "
        "Whenever they appear on camera, Face Recognition identifies them by name, tags their employee role, and tracks their attendance."
    )

    if not registry.recognizer.is_ready:
        st.error(
            f"Face recognition engine status: `{registry.recognizer.status_label}`. "
            "Verify YuNet and SFace ONNX weights exist in `models/`."
        )

    c1, c2 = st.columns(2)
    with c1:
        emp_code = st.text_input(
            "Employee ID",
            value=registry.next_employee_code(),
            key="enroll_emp_code",
            help="Unique employee badge or code (e.g. EMP-001).",
        )
        emp_name = st.text_input(
            "Employee Name",
            placeholder="e.g. Rahul Sharma",
            key="enroll_emp_name",
        )
    with c2:
        emp_role = st.selectbox(
            "Assigned Role",
            ["sales_person", "staff"],
            format_func=lambda r: "Sales Agent / Tour Lead (sales_person)" if r == "sales_person" else "Floor Staff (staff)",
            key="enroll_emp_role",
        )
        emp_dept = st.text_input(
            "Department / Designation (optional)",
            placeholder="e.g. Sales Team, Reception, Barista",
            key="enroll_emp_dept",
        )

    mode = st.segmented_control(
        "Enrollment source",
        ["Upload Photo(s)", "Webcam Capture", "From Detected Person"],
        default="Upload Photo(s)",
        key="enroll_source_mode",
    )

    if mode == "Upload Photo(s)":
        files = st.file_uploader(
            "Upload one or more clear front/angle photos of the employee",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            key="enroll_photo_uploader",
        )
        if files:
            prev_cols = st.columns(min(4, len(files)))
            decoded_imgs: List[np.ndarray] = []
            for idx, f in enumerate(files):
                img = _decode_uploaded_image(f)
                if img is not None:
                    decoded_imgs.append(img)
                    faces = registry.recognizer.detect_faces(img, min_score=0.40, extract_embeddings=False)
                    preview = _draw_face_preview(img, faces[0].bbox) if faces else img
                    caption = f"Face {faces[0].score:.0%}" if faces else "No face detected"
                    if idx < len(prev_cols):
                        prev_cols[idx].image(bgr_to_rgb(preview), caption=caption, width="stretch")

            if st.button("Enroll Employee", type="primary", key="btn_enroll_upload"):
                if not emp_name.strip():
                    st.error("Please enter an employee name.")
                elif not decoded_imgs:
                    st.error("Could not decode uploaded image(s).")
                else:
                    enrolled_count = 0
                    last_msg = ""
                    for i, img in enumerate(decoded_imgs):
                        ok, msg, _ = registry.enroll_employee(
                            employee_code=emp_code,
                            name=emp_name,
                            image=img,
                            role=emp_role,
                            department=emp_dept or None,
                            append_sample=(i > 0),
                        )
                        if ok:
                            enrolled_count += 1
                            last_msg = msg
                        elif i == 0:
                            last_msg = msg
                    if enrolled_count > 0:
                        state.reload_employees_in_orchestrator()
                        st.success(f"{last_msg} ({enrolled_count}/{len(decoded_imgs)} photo(s) added)")
                        st.rerun()
                    else:
                        st.error(last_msg)

    elif mode == "Webcam Capture":
        cam_photo = st.camera_input("Capture employee face snapshot", key="enroll_camera_input")
        if cam_photo is not None:
            img = _decode_uploaded_image(cam_photo)
            if img is not None:
                faces = registry.recognizer.detect_faces(img, min_score=0.40, extract_embeddings=False)
                if faces:
                    st.success(f"Face detected (confidence {faces[0].score:.0%}). Ready to enroll.")
                else:
                    st.warning("No face detected in snapshot. Look directly at the camera and try again.")
                if st.button("Enroll from Snapshot", type="primary", key="btn_enroll_webcam"):
                    if not emp_name.strip():
                        st.error("Please enter an employee name.")
                    else:
                        ok, msg, _ = registry.enroll_employee(
                            employee_code=emp_code,
                            name=emp_name,
                            image=img,
                            role=emp_role,
                            department=emp_dept or None,
                        )
                        if ok:
                            state.reload_employees_in_orchestrator()
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)

    else:
        persons = gallery.get_all_persons() if gallery is not None else []
        if not persons:
            empty_state(
                "No detected persons in active session",
                ":material/person_search:",
                "Start Live Monitor or Video Upload first, then promote any detected person directly into an enrolled employee.",
            )
            return

        sel_gid = st.selectbox(
            "Select detected person from current stream",
            [p.global_id for p in persons],
            format_func=lambda gid: (
                f"{gid} · {gallery.get_person(gid).display_name} "
                f"({len(gallery.get_person(gid).face_embeddings)} face sample(s))"
            ),
            key="enroll_detected_select",
        )
        sel_p = gallery.get_person(sel_gid)
        if sel_p is not None:
            col_img, col_info = st.columns([1, 2])
            with col_img:
                if sel_p.thumbnail_path and Path(sel_p.thumbnail_path).exists():
                    st.image(sel_p.thumbnail_path, width="stretch")
            with col_info:
                st.markdown(f"**Detected ID:** `{sel_p.global_id}`")
                st.markdown(f"**Captured face embeddings:** `{len(sel_p.face_embeddings)}`")
                st.markdown(f"**Current role:** `{sel_p.role}`")
                if st.button("Enroll & Link Selected Person", type="primary", key="btn_enroll_detected"):
                    if not emp_name.strip():
                        st.error("Please enter an employee name.")
                    else:
                        ok, msg = state.enroll_person_as_employee(
                            global_id=sel_gid,
                            employee_code=emp_code,
                            name=emp_name,
                            role=emp_role,
                            department=emp_dept or None,
                        )
                        if ok:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)


def _render_attendance_log(db) -> None:
    section_title("Employee Face Recognition & Attendance Log", "📋")
    records = db.get_employee_attendance(limit=300)
    if not records:
        empty_state(
            "No employee sightings recorded yet",
            ":material/history:",
            "Once enrolled employees appear in a live stream or uploaded video, their recognition timestamps and duty durations appear here.",
        )
        return

    rows = []
    for r in records:
        rows.append(
            {
                "Session": r.session_id,
                "Employee ID": r.employee_code,
                "Name": r.employee_name,
                "Role": "Sales Agent" if r.role == "sales_person" else r.role.title(),
                "Global ID": r.global_id or "—",
                "First Seen": r.first_seen.strftime("%Y-%m-%d %H:%M:%S"),
                "Last Seen": r.last_seen.strftime("%Y-%m-%d %H:%M:%S"),
                "Duration": _format_duration(r.duration_seconds),
                "Peak Match": f"{int((r.confidence or 0.0) * 100)}%",
                "Sightings": r.sighting_count,
                "Status": "Present" if r.is_present else "Completed",
            }
        )

    df = pd.DataFrame(rows)
    filter_text = st.text_input(
        "Filter attendance log",
        placeholder="Search by employee name, code, or session...",
        key="emp_att_filter",
    )
    if filter_text:
        mask = (
            df["Employee ID"].str.contains(filter_text, case=False, na=False)
            | df["Name"].str.contains(filter_text, case=False, na=False)
            | df["Session"].str.contains(filter_text, case=False, na=False)
        )
        df = df[mask]

    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button(
        "Download Employee Attendance CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=f"employee_attendance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        key="dl_emp_att_csv",
    )


def render() -> None:
    app_header(
        "Employee Face Recognition",
        "Enroll staff & sales agent faces for automatic recognition, role classification, and attendance tracking",
    )

    db = state.get_database()
    orch = state.get_orchestrator(create=False)
    gallery = getattr(orch.engine.manager, "gallery", None) if orch else None
    registry = state.get_employee_registry()

    employees = registry.list_employees(active_only=False)
    active_in_feed = (
        sum(1 for p in gallery.get_all_persons() if p.is_active and p.employee_code)
        if gallery is not None
        else 0
    )
    attendance_rows = db.get_employee_attendance(limit=300)

    kpi_row(
        [
            {"label": "Enrolled Employees", "value": len(employees), "icon": "🪪", "accent": PALETTE["primary"]},
            {"label": "Recognized On Floor", "value": active_in_feed, "icon": "🟢", "accent": PALETTE["success"]},
            {"label": "Face Engine", "value": registry.recognizer.status_label, "icon": "🧠", "accent": PALETTE["accent"]},
            {"label": "Sighting Records", "value": len(attendance_rows), "icon": "📋", "accent": PALETTE["warning"]},
        ],
        columns=4,
    )

    st.divider()

    tab_dir, tab_enroll, tab_log = st.tabs(
        ["🪪 Enrolled Employees", "📸 Enroll Employee Face", "📋 Attendance & Sightings"]
    )
    with tab_dir:
        _render_enrolled_directory(registry, db, gallery)
    with tab_enroll:
        _render_enrollment_panel(registry, gallery)
    with tab_log:
        _render_attendance_log(db)

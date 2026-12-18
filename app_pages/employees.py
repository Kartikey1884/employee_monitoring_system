from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from dashboard import state
from utils.image import bgr_to_rgb

st.title("Employees & seat mapping")
st.caption("Register employees, bind each person to their assigned seat polygon, and optionally store face samples")

db = state.get_database()
cfg = state.get_config_cached()
registry = state.get_employee_registry()


def _decode_image(uploaded_file) -> Optional[np.ndarray]:
    if uploaded_file is None:
        return None
    data = np.frombuffer(uploaded_file.getvalue(), np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


employees = db.get_employees(active_only=False)
seat_zones = db.get_seat_zones(enabled_only=False)
assigned_codes = {
    (z.meta or {}).get("employee_code")
    for z in seat_zones
    if (z.meta or {}).get("employee_code")
}

with st.container(horizontal=True):
    st.metric("Registered employees", len(employees), border=True)
    st.metric("Configured seat zones", len(seat_zones), border=True)
    st.metric("Assigned seats", sum(1 for z in seat_zones if (z.meta or {}).get("employee_code")), border=True)
    st.metric("Unassigned employees", sum(1 for e in employees if e.employee_code not in assigned_codes), border=True)

tab_dir, tab_add, tab_map = st.tabs(
    ["Employee directory", "Add employee", "Seat mapping matrix"],
    on_change="rerun",
)

if tab_dir.open:
    with tab_dir:
        if not employees:
            st.info("No employees registered yet. Switch to **Add employee** to register staff.", icon=":material/badge:")
        else:
            seat_by_emp = {}
            for z in seat_zones:
                code = (z.meta or {}).get("employee_code")
                if code:
                    seat_by_emp.setdefault(code, []).append(z.name)

            cols = st.columns(3)
            for idx, emp in enumerate(employees):
                assigned = seat_by_emp.get(emp.employee_code, [])
                with cols[idx % 3]:
                    with st.container(border=True):
                        h1, h2 = st.columns([2, 1], vertical_alignment="center")
                        h1.markdown(f"**{emp.name}** (`{emp.employee_code}`)")
                        if emp.is_active:
                            h2.badge("Active", color="green")
                        else:
                            h2.badge("Inactive", color="gray")

                        if emp.face_image_path and Path(emp.face_image_path).exists():
                            st.image(emp.face_image_path)
                        st.caption(f"Department: {emp.department or 'General'}")
                        st.caption(f"Assigned seat(s): {', '.join(assigned) if assigned else 'None assigned'}")

                        with st.expander("Edit or delete", icon=":material/edit:"):
                            e_name = st.text_input("Name", value=emp.name, key=f"ed_name_{emp.employee_code}")
                            e_dept = st.text_input("Department", value=emp.department or "", key=f"ed_dept_{emp.employee_code}")
                            e_act = st.toggle("Active", value=bool(emp.is_active), key=f"ed_act_{emp.employee_code}")
                            with st.container(horizontal=True):
                                if st.button("Save", key=f"ed_save_{emp.employee_code}", type="primary"):
                                    db.upsert_employee(
                                        employee_code=emp.employee_code,
                                        name=e_name.strip() or emp.name,
                                        role="staff",
                                        department=e_dept.strip() or None,
                                        is_active=e_act,
                                    )
                                    # Propagate name/dept to assigned seat zones
                                    for sname in assigned:
                                        db.assign_employee_to_seat(
                                            sname,
                                            employee_code=emp.employee_code,
                                            employee_name=e_name.strip() or emp.name,
                                            department=e_dept.strip() or None,
                                        )
                                    state.reload_employees_in_orchestrator()
                                    st.success("Employee updated.")
                                    st.rerun()
                                if st.button("Delete", key=f"ed_del_{emp.employee_code}"):
                                    for sname in assigned:
                                        db.assign_employee_to_seat(
                                            sname, employee_code="", employee_name=sname, department=""
                                        )
                                    registry.remove_employee(emp.employee_code)
                                    state.reload_employees_in_orchestrator()
                                    st.warning(f"Deleted {emp.employee_code}.")
                                    st.rerun()

if tab_add.open:
    with tab_add:
        st.subheader("Register employee")
        st.caption(
            "In zone-only monitoring, a face photo is optional—binding the employee to a seat zone is enough to summarize their seat time."
        )
        c1, c2 = st.columns(2)
        with c1:
            emp_code = st.text_input("Employee ID", value=db.next_employee_code(), key="add_emp_code")
            emp_name = st.text_input("Full name", placeholder="e.g. Rahul Sharma", key="add_emp_name")
        with c2:
            emp_dept = st.text_input("Department", placeholder="e.g. Engineering, Support, Sales", key="add_emp_dept")
            unassigned_seats = [z.name for z in seat_zones]
            bind_seat = st.selectbox(
                "Assign to seat zone (optional)",
                ["(Assign later)"] + unassigned_seats,
                key="add_emp_seat",
            )

        photo_file = st.file_uploader(
            "Optional profile / face photo",
            type=["jpg", "jpeg", "png", "webp"],
            key="add_emp_photo",
        )
        if photo_file is not None:
            img = _decode_image(photo_file)
            if img is not None:
                st.image(bgr_to_rgb(img), width=220, caption="Uploaded preview")

        if st.button("Save employee", icon=":material/person_add:", type="primary"):
            code_clean = emp_code.strip().upper()
            name_clean = emp_name.strip()
            if not code_clean or not name_clean:
                st.error("Both Employee ID and Full name are required.")
            else:
                saved_msg = f"Registered {name_clean} ({code_clean})."
                if photo_file is not None:
                    img = _decode_image(photo_file)
                    if img is not None and registry.recognizer.is_ready:
                        ok, msg, _ = registry.enroll_employee(
                            employee_code=code_clean,
                            name=name_clean,
                            image=img,
                            role="staff",
                            department=emp_dept.strip() or None,
                        )
                        if not ok:
                            st.warning(f"Face detector skipped ({msg}); saving profile without face vector.")
                            db.upsert_employee(
                                employee_code=code_clean,
                                name=name_clean,
                                role="staff",
                                department=emp_dept.strip() or None,
                            )
                        else:
                            saved_msg = msg
                    else:
                        db.upsert_employee(
                            employee_code=code_clean,
                            name=name_clean,
                            role="staff",
                            department=emp_dept.strip() or None,
                        )
                else:
                    db.upsert_employee(
                        employee_code=code_clean,
                        name=name_clean,
                        role="staff",
                        department=emp_dept.strip() or None,
                    )

                if bind_seat != "(Assign later)":
                    db.assign_employee_to_seat(
                        bind_seat,
                        employee_code=code_clean,
                        employee_name=name_clean,
                        department=emp_dept.strip() or None,
                    )
                state.reload_employees_in_orchestrator()
                st.success(saved_msg)
                st.rerun()

if tab_map.open:
    with tab_map:
        st.subheader("Seat zone to employee assignments")
        if not seat_zones:
            st.info("No seat zones defined yet. Create seat polygons in **Settings & Seat Zones** first.", icon=":material/desk:")
        else:
            emp_options = ["(Unassigned)"] + [f"{e.employee_code} · {e.name}" for e in employees]
            emp_by_code = {e.employee_code: e for e in employees}

            rows = []
            for z in seat_zones:
                meta = dict(z.meta or {})
                code = meta.get("employee_code") or ""
                emp_label = (
                    f"{code} · {emp_by_code[code].name}"
                    if code in emp_by_code
                    else "(Unassigned)"
                )
                rows.append(
                    {
                        "Seat": z.name,
                        "Enabled": bool(z.enabled),
                        "Assigned Employee": emp_label,
                        "Department": meta.get("department") or (emp_by_code[code].department if code in emp_by_code else "") or "General",
                        "Shift Start": str(meta.get("shift_start", cfg.seat_monitoring.default_shift_start)),
                        "Shift End": str(meta.get("shift_end", cfg.seat_monitoring.default_shift_end)),
                        "Target Util %": float(meta.get("target_utilization_pct", cfg.seat_monitoring.target_utilization_pct)),
                        "Allowed Break (m)": float(meta.get("allowed_break_minutes", cfg.seat_monitoring.allowed_break_minutes)),
                    }
                )

            edited = st.data_editor(
                pd.DataFrame(rows),
                disabled=["Seat"],
                column_config={
                    "Assigned Employee": st.column_config.SelectboxColumn(
                        "Assigned Employee", options=emp_options, required=True
                    ),
                    "Target Util %": st.column_config.NumberColumn("Target Util %", min_value=10.0, max_value=100.0, step=1.0),
                    "Allowed Break (m)": st.column_config.NumberColumn("Allowed Break (m)", min_value=0.0, max_value=240.0, step=5.0),
                },
                hide_index=True,
                key="seat_mapping_editor",
            )

            if st.button("Save seat assignments", icon=":material/save:", type="primary"):
                zone_by_name = {z.name: z for z in seat_zones}
                for _, row in edited.iterrows():
                    z = zone_by_name.get(row["Seat"])
                    if z is None:
                        continue
                    sel = str(row["Assigned Employee"])
                    if sel == "(Unassigned)":
                        code = None
                        ename = z.name
                    else:
                        code = sel.split(" · ", 1)[0].strip()
                        ename = emp_by_code[code].name if code in emp_by_code else sel
                    dept = str(row["Department"]).strip() or None
                    meta = dict(z.meta or {})
                    meta.update(
                        {
                            "employee_code": code,
                            "employee_name": ename,
                            "department": dept,
                            "shift_start": str(row["Shift Start"]).strip(),
                            "shift_end": str(row["Shift End"]).strip(),
                            "target_utilization_pct": float(row["Target Util %"]),
                            "allowed_break_minutes": float(row["Allowed Break (m)"]),
                        }
                    )
                    db.upsert_zone(
                        z.name,
                        "seat",
                        z.points,
                        reserved=z.reserved,
                        enabled=bool(row["Enabled"]),
                        meta=meta,
                    )
                state.reload_zones_in_orchestrator()
                st.success("Seat mapping updated.")
                st.rerun()

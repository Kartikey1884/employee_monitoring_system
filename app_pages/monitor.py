from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from analytics.seat_monitor import format_duration_hms
from dashboard import state
from utils.image import bgr_to_rgb

st.title("Live & video monitor")
st.caption("Process live CCTV streams, webcams, or recorded office footage for zone-only seat time tracking")

cfg = state.get_config_cached()
db = state.get_database()
running = state.is_running()
runner = st.session_state.get("runner")

with st.container(horizontal=True, vertical_alignment="center"):
    if runner and runner.stats.last_error:
        st.badge("Error", icon=":material/error:", color="red")
    elif running:
        st.badge("Running", icon=":material/sensors:", color="green")
    else:
        st.badge("Stopped", icon=":material/stop_circle:", color="gray")
    st.caption(st.session_state.get("source_label") or "Select a video input below")

if runner and runner.stats.last_error:
    st.error(f"Source error: {runner.stats.last_error}", icon=":material/error:")

if len(db.get_seat_zones(enabled_only=True)) == 0:
    st.warning(
        "No seat zones are defined yet. Draw seat polygons in **Settings & Seat Zones** before running to track seat time.",
        icon=":material/warning:",
    )

with st.container(border=True):
    kind = st.segmented_control(
        "Video input source",
        ["Upload video file", "Local file path", "Webcam", "CCTV / RTSP stream"],
        default="Local file path",
        key="monitor_input_kind",
    )

    source: object = None
    label: str = ""

    col_src, col_opt = st.columns([3, 1])
    with col_src:
        if kind == "Upload video file":
            uploaded = st.file_uploader(
                "Choose office CCTV / video file",
                type=["mp4", "avi", "mov", "mkv", "m4v"],
                disabled=running,
                key="monitor_video_uploader",
            )
            if uploaded is not None:
                upload_dir = cfg.paths.uploads
                upload_dir.mkdir(parents=True, exist_ok=True)
                save_path = upload_dir / f"{datetime.now():%Y%m%d_%H%M%S}_{uploaded.name}"
                if not save_path.exists():
                    file_size_mb = uploaded.size / (1024 * 1024)
                    prog = st.progress(0, text=f"Saving video ({file_size_mb:.1f} MB)...")
                    written = 0
                    with open(save_path, "wb") as fh:
                        while chunk := uploaded.read(16 * 1024 * 1024):
                            fh.write(chunk)
                            written += len(chunk)
                            prog.progress(min(1.0, written / max(1, uploaded.size)))
                    prog.empty()
                source = str(save_path)
                label = uploaded.name
                st.success(f"Ready: {uploaded.name}", icon=":material/check_circle:")

        elif kind == "Local file path":
            discovered = []
            for scan_dir in [cfg.paths.uploads, cfg.paths.outputs / "uploads", cfg.paths.sample_videos, cfg.paths.videos]:
                if scan_dir.exists():
                    for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv", "*.m4v"):
                        discovered.extend(list(scan_dir.glob(ext)))
            seen_paths = sorted({str(p.resolve()): p for p in discovered}.values(), key=lambda p: p.stat().st_mtime, reverse=True)
            options = [str(p) for p in seen_paths] + ["Enter custom path..."]
            selected_opt = st.selectbox(
                "Select video file",
                options,
                format_func=lambda v: v if v == "Enter custom path..." else f"{Path(v).name} ({Path(v).parent.name}/)",
                key="monitor_local_select",
            )
            path_input = (
                st.text_input("Full file path", placeholder="C:/videos/office_cam.mp4", key="monitor_custom_path")
                if selected_opt == "Enter custom path..."
                else selected_opt
            )
            if path_input and Path(path_input).exists():
                source = path_input
                sz_mb = Path(path_input).stat().st_size / (1024 * 1024)
                label = Path(path_input).name
                st.caption(f"File found: `{Path(path_input).name}` ({sz_mb:.1f} MB)")
            elif path_input:
                st.warning(f"File not found: `{path_input}`", icon=":material/warning:")

        elif kind == "Webcam":
            cam_idx = st.number_input("Webcam index", min_value=0, value=0, step=1, key="monitor_cam_idx")
            source = int(cam_idx)
            label = f"Webcam {cam_idx}"

        else:
            stream_url = st.text_input(
                "RTSP / HTTP stream URL",
                value=os.environ.get("RTSP_STREAM_URL", ""),
                placeholder="rtsp://user:pass@192.168.1.100:554/stream1",
                key="monitor_rtsp_url",
            )
            source = stream_url.strip()
            label = source or "RTSP stream"

    with col_opt:
        record = st.toggle("Record annotated video", value=False, disabled=running, key="monitor_record")
        loop = st.toggle("Loop video file", value=False, disabled=running, key="monitor_loop")

    can_start = (source is not None and str(source).strip() != "") and not running
    with st.container(horizontal=True):
        if st.button("Start monitoring", icon=":material/play_arrow:", type="primary", disabled=not can_start):
            rec_path = (
                cfg.paths.recordings / datetime.now().strftime("seat_monitor_%Y%m%d_%H%M%S.mp4")
                if record
                else None
            )
            is_file = isinstance(source, str) and not source.startswith(("rtsp://", "http://", "https://"))
            state.start_source(source, label=str(label), realtime=not is_file, record_path=rec_path, loop=loop)
            st.rerun()

        if st.button("Pause / resume", icon=":material/pause:", disabled=not running):
            if runner:
                runner.pause() if runner.state.value == "running" else runner.resume()

        if st.button("Stop", icon=":material/stop:", disabled=not running):
            state.stop_source()
            st.rerun()


@st.fragment(run_every=1.0)
def _live_feed_fragment() -> None:
    result = state.get_latest_frame_result()
    cur_runner = state.get_latest_frame_result()
    runner_obj = st.session_state.get("runner")
    orch = state.get_orchestrator(create=False)

    if runner_obj is not None:
        props = runner_obj.properties
        total = props.frame_count if props else 0
        read = runner_obj.stats.frames_read
        if total and total > 0:
            st.progress(min(1.0, read / total), text=f"Processed {read:,} / {total:,} frames")
        else:
            st.caption(f"Processed {read:,} frames")

    if result is None:
        st.info("Waiting for first video frame...", icon=":material/hourglass_top:")
        return

    left, right = st.columns([3, 2])
    with left:
        st.image(
            bgr_to_rgb(result.annotated_frame),
            caption=f"Frame {result.frame_index:,} · {result.fps:.1f} FPS",
        )
        if st.button("Capture snapshot", icon=":material/photo_camera:"):
            if runner_obj:
                snap_path = runner_obj.snapshot(prefix="seat_live")
                if snap_path:
                    st.toast(f"Saved snapshot: {snap_path.name}")

    with right:
        k = orch.metrics().kpis() if orch else {}
        with st.container(horizontal=True):
            st.metric("Occupied", f"{k.get('occupied_seats', 0)}/{k.get('total_seats', 0)}", border=True)
            st.metric("Away", k.get("away_seats", 0), border=True)
            st.metric("Avg util", f"{k.get('avg_utilization_pct', 0):.0f}%", border=True)

        seat_states = orch.seat_monitor.get_states() if orch else []
        if seat_states:
            rows = [
                {
                    "Seat": s.name,
                    "Employee": s.employee_name or s.name,
                    "Status": s.live_status_label,
                    "On seat": format_duration_hms(s.total_on_seat_seconds),
                    "Away": format_duration_hms(s.total_away_seconds),
                    "Util %": s.utilization_pct,
                }
                for s in seat_states
            ]
            st.dataframe(
                pd.DataFrame(rows),
                column_config={
                    "Util %": st.column_config.ProgressColumn("Util %", min_value=0, max_value=100, format="%.1f%%")
                },
                hide_index=True,
                height=360,
            )
        else:
            st.caption("No seat polygons configured. Draw seats in Settings & Seat Zones.")

    if runner_obj and not runner_obj.is_running and runner_obj.state.value == "finished":
        st.success("Video processing complete. Check Seat Timeline & Logs or Performance Summary.", icon=":material/check_circle:")


if running or state.get_latest_frame_result() is not None:
    _live_feed_fragment()
else:
    st.info("Select a source above and click **Start monitoring**.", icon=":material/videocam:")

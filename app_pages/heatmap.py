from __future__ import annotations

import streamlit as st

from dashboard import state
from utils.image import bgr_to_rgb

st.title("Floor & seat occupancy heatmap")
st.caption("Spatial movement intensity and workstation occupancy density from the active camera feed")

orch = state.get_orchestrator(create=False)

if orch is None or orch.heatmap_occupancy is None:
    st.info(
        "No spatial heatmap generated yet. Start a camera or video in **Live & Video Monitor** to accumulate floor & desk occupancy.",
        icon=":material/local_fire_department:",
    )
    st.stop()

with st.container(horizontal=True, vertical_alignment="center"):
    overlay = st.toggle("Overlay on camera frame", value=True, key="hm_overlay")
    if st.button("Save heatmap image", icon=":material/save:"):
        path = orch.heatmap_occupancy.save(base_frame=orch._last_frame)
        st.success(f"Saved heatmap: {path.name}", icon=":material/check_circle:")

heat = orch.render_heatmap(overlay=overlay)
if heat is None:
    st.warning("Heatmap is not ready yet.")
    st.stop()

st.image(bgr_to_rgb(heat), caption="Workstation & floor occupancy density")

col_a, col_b = st.columns(2)
with col_a:
    with st.container(border=True):
        st.subheader("Highest occupancy grid cells")
        for z in orch.heatmap_occupancy.most_visited(rows=3, cols=3, top=3):
            st.write(f":red[●] Row {z.row + 1}, Col {z.col + 1} — intensity **{z.score:,.0f}**")

with col_b:
    with st.container(border=True):
        st.subheader("Lowest occupancy grid cells")
        for z in orch.heatmap_occupancy.least_visited(rows=3, cols=3, bottom=3):
            st.write(f":blue[●] Row {z.row + 1}, Col {z.col + 1} — intensity **{z.score:,.0f}**")

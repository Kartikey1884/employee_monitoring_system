from __future__ import annotations

import base64
from collections.abc import Callable
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np
import streamlit as st

_CANVAS_HTML = """
<div class="seat-canvas-wrap">
  <div class="seat-toolbar">
    <div class="seat-modes">
      <button type="button" id="mode-rect" class="active">Rectangle desk (drag)</button>
      <button type="button" id="mode-poly">Polygon (click corners)</button>
    </div>
    <div class="seat-actions">
      <button type="button" id="btn-undo">Undo point</button>
      <button type="button" id="btn-clear">Clear draft</button>
      <button type="button" id="btn-apply" class="primary">Apply points to editor</button>
    </div>
  </div>
  <div class="seat-hint" id="canvas-hint">Drag a box over a seat, or switch to Polygon mode to click corners.</div>
  <canvas id="seat-canvas"></canvas>
</div>
"""

_CANVAS_CSS = """
.seat-canvas-wrap {
  font-family: var(--st-font, sans-serif);
  color: var(--st-text-color, #e6e9ef);
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.seat-toolbar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 8px;
}
.seat-modes, .seat-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
button {
  background: var(--st-secondary-background-color, #161a23);
  color: var(--st-text-color, #e6e9ef);
  border: 1px solid rgba(255, 255, 255, 0.16);
  border-radius: 6px;
  padding: 5px 10px;
  font-size: 12px;
  cursor: pointer;
}
button.active {
  border-color: var(--st-primary-color, #6c5ce7);
  background: rgba(108, 92, 231, 0.25);
}
button.primary {
  background: var(--st-primary-color, #6c5ce7);
  color: #ffffff;
  border-color: transparent;
  font-weight: 600;
}
.seat-hint {
  font-size: 12px;
  opacity: 0.8;
}
#seat-canvas {
  width: auto;
  height: auto;
  max-width: 100%;
  max-height: 76vh;
  margin: 0 auto;
  border-radius: 8px;
  border: 1px solid rgba(255, 255, 255, 0.14);
  cursor: crosshair;
  display: block;
}
"""

_CANVAS_JS = """
export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const canvas = parentElement.querySelector("#seat-canvas");
  const hint = parentElement.querySelector("#canvas-hint");
  const btnRect = parentElement.querySelector("#mode-rect");
  const btnPoly = parentElement.querySelector("#mode-poly");
  const btnUndo = parentElement.querySelector("#btn-undo");
  const btnClear = parentElement.querySelector("#btn-clear");
  const btnApply = parentElement.querySelector("#btn-apply");
  if (!canvas || !data) return;

  const ctx = canvas.getContext("2d");
  const imgW = Number(data.width || 1280);
  const imgH = Number(data.height || 720);
  const existing = Array.isArray(data.existing) ? data.existing : [];

  if (!parentElement._seatState) {
    parentElement._seatState = {
      mode: "rect",
      draft: Array.isArray(data.draft) ? data.draft.map((p) => [p[0], p[1]]) : [],
      dragging: false,
      dragStart: null,
      lastImgSrc: "",
      img: null,
    };
  }
  const st = parentElement._seatState;

  if (data.draftKey && st.lastDraftKey !== data.draftKey) {
    st.draft = Array.isArray(data.draft) ? data.draft.map((p) => [p[0], p[1]]) : [];
    st.lastDraftKey = data.draftKey;
  }

  const drawAll = () => {
    canvas.width = imgW;
    canvas.height = imgH;
    ctx.clearRect(0, 0, imgW, imgH);
    if (st.img && st.img.complete) {
      ctx.drawImage(st.img, 0, 0, imgW, imgH);
    } else {
      ctx.fillStyle = "#161a23";
      ctx.fillRect(0, 0, imgW, imgH);
    }

    for (const z of existing) {
      const pts = z.points || [];
      if (pts.length < 2) continue;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      if (pts.length >= 3) ctx.closePath();
      ctx.fillStyle = "rgba(0, 206, 201, 0.16)";
      ctx.strokeStyle = z.color || "#00cec9";
      ctx.lineWidth = 2;
      if (pts.length >= 3) ctx.fill();
      ctx.stroke();

      const label = z.label || z.name || "";
      if (label) {
        ctx.font = "bold 14px sans-serif";
        const tw = ctx.measureText(label).width + 10;
        const lx = pts[0][0];
        const ly = Math.max(20, pts[0][1]);
        ctx.fillStyle = "rgba(14, 17, 23, 0.82)";
        ctx.fillRect(lx, ly - 20, tw, 20);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(label, lx + 5, ly - 5);
      }
      ctx.restore();
    }

    if (st.draft.length > 0) {
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(st.draft[0][0], st.draft[0][1]);
      for (let i = 1; i < st.draft.length; i++) ctx.lineTo(st.draft[i][0], st.draft[i][1]);
      if (st.draft.length >= 3) {
        ctx.closePath();
        ctx.fillStyle = "rgba(108, 92, 231, 0.25)";
        ctx.fill();
      }
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2.5;
      ctx.stroke();

      for (const p of st.draft) {
        ctx.beginPath();
        ctx.arc(p[0], p[1], 5, 0, Math.PI * 2);
        ctx.fillStyle = "#fdcb6e";
        ctx.fill();
        ctx.strokeStyle = "#0e1117";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
      ctx.restore();
    }
    hint.textContent =
      st.mode === "rect"
        ? `Rectangle mode (${st.draft.length} points) — drag across a desk, then click "Apply points to editor".`
        : `Polygon mode (${st.draft.length} points) — click corners on the image, then click "Apply points to editor".`;
  };

  const toImageCoords = (evt) => {
    const rect = canvas.getBoundingClientRect();
    const sx = imgW / Math.max(1, rect.width);
    const sy = imgH / Math.max(1, rect.height);
    const x = Math.round(Math.max(0, Math.min(imgW, (evt.clientX - rect.left) * sx)));
    const y = Math.round(Math.max(0, Math.min(imgH, (evt.clientY - rect.top) * sy)));
    return [x, y];
  };

  if (data.image && st.lastImgSrc !== data.image) {
    st.lastImgSrc = data.image;
    const im = new Image();
    im.onload = () => {
      st.img = im;
      drawAll();
    };
    im.src = data.image;
  }

  const updateModeButtons = () => {
    btnRect.classList.toggle("active", st.mode === "rect");
    btnPoly.classList.toggle("active", st.mode === "poly");
  };

  btnRect.onclick = () => {
    st.mode = "rect";
    updateModeButtons();
    drawAll();
  };
  btnPoly.onclick = () => {
    st.mode = "poly";
    updateModeButtons();
    drawAll();
  };
  btnUndo.onclick = () => {
    if (st.draft.length > 0) {
      st.draft.pop();
      drawAll();
    }
  };
  btnClear.onclick = () => {
    st.draft = [];
    drawAll();
  };
  btnApply.onclick = () => {
    setTriggerValue("polygon", st.draft.slice());
  };

  canvas.onmousedown = (evt) => {
    const pt = toImageCoords(evt);
    if (st.mode === "rect") {
      st.dragging = true;
      st.dragStart = pt;
      st.draft = [pt, pt, pt, pt];
      drawAll();
    } else {
      st.draft.push(pt);
      drawAll();
    }
  };

  canvas.onmousemove = (evt) => {
    if (st.mode === "rect" && st.dragging && st.dragStart) {
      const cur = toImageCoords(evt);
      const x1 = Math.min(st.dragStart[0], cur[0]);
      const y1 = Math.min(st.dragStart[1], cur[1]);
      const x2 = Math.max(st.dragStart[0], cur[0]);
      const y2 = Math.max(st.dragStart[1], cur[1]);
      st.draft = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
      drawAll();
    }
  };

  canvas.onmouseup = () => {
    if (st.mode === "rect" && st.dragging) {
      st.dragging = false;
      st.dragStart = null;
      drawAll();
    }
  };

  updateModeButtons();
  drawAll();
}
"""

_SEAT_CANVAS_COMPONENT = st.components.v2.component(
    "employee_seat_zone_canvas",
    html=_CANVAS_HTML,
    css=_CANVAS_CSS,
    js=_CANVAS_JS,
)


def encode_frame_data_url(frame: np.ndarray, max_width: int = 1280) -> str:
    h, w = frame.shape[:2]
    work = frame
    if w > max_width:
        scale = max_width / float(w)
        work = cv2.resize(frame, (max_width, max(1, int(round(h * scale)))))
    ok, buf = cv2.imencode(".jpg", work, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def seat_zone_canvas(
    frame: np.ndarray,
    existing_zones: Sequence[Dict[str, Any]],
    draft_points: Sequence[Sequence[int]],
    *,
    draft_key: str,
    key: str = "seat_zone_canvas",
    on_polygon_change: Optional[Callable[[], None]] = None,
):
    h, w = frame.shape[:2]
    img_url = encode_frame_data_url(frame)
    if on_polygon_change is None:
        on_polygon_change = lambda: None
    return _SEAT_CANVAS_COMPONENT(
        key=key,
        data={
            "image": img_url,
            "width": int(w),
            "height": int(h),
            "existing": list(existing_zones),
            "draft": [[int(p[0]), int(p[1])] for p in draft_points],
            "draftKey": draft_key,
        },
        on_polygon_change=on_polygon_change,
    )

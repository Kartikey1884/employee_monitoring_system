from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from config import Config, get_config
from detection.detections import Detections
from utils import image as img_utils
from utils.image import Color

_PALETTE: Tuple[Color, ...] = (
    (231, 76, 60),
    (46, 204, 113),
    (241, 196, 15),
    (155, 89, 182),
    (26, 188, 156),
    (230, 126, 34),
    (52, 152, 219),
    (149, 165, 166),
)


class DetectionAnnotator:
    def __init__(
        self,
        config: Optional[Config] = None,
        color_by: str = "class",
        show_confidence: bool = True,
        thickness: int = 2,
    ) -> None:
        self.config = config or get_config()
        self.color_by = color_by
        self.show_confidence = show_confidence
        self.thickness = thickness

    def _color_for(self, class_id: int, tracker_id: Optional[int], role: Optional[str] = None) -> Color:
        if role in ("sales_person", "staff"):
            return (46, 204, 113)  # Emerald Green for Employee / Sales / Staff
        elif role == "visitor":
            return (155, 89, 182)  # Purple for Visitor
        key = tracker_id if (self.color_by == "track" and tracker_id is not None) else class_id
        return _PALETTE[int(key) % len(_PALETTE)]

    def _label_for(
        self,
        class_name: Optional[str],
        class_id: int,
        confidence: float,
        tracker_id: Optional[int],
        track_state: Optional[Any] = None,
    ) -> str:
        if track_state is not None and hasattr(track_state, "display_label"):
            return track_state.display_label

        name = class_name or str(class_id)
        parts = []
        if tracker_id is not None:
            parts.append(f"#{tracker_id}")
        parts.append(name)
        if self.show_confidence:
            parts.append(f"{confidence:.2f}")
        return " ".join(parts)

    def annotate(
        self,
        frame: np.ndarray,
        detections: Detections,
        track_result: Optional[Any] = None,
        copy: bool = True,
    ) -> np.ndarray:
        canvas = frame.copy() if copy else frame
        import cv2

        track_map = {}
        if track_result is not None and hasattr(track_result, "active_tracks"):
            for t in track_result.active_tracks:
                track_map[t.track_id] = t

        for det in detections:
            x1, y1, x2, y2 = (int(v) for v in det.xyxy)
            tstate = track_map.get(det.tracker_id) if det.tracker_id is not None else None
            role = getattr(tstate, "role", None)
            if tstate and getattr(tstate, "global_person", None):
                role = tstate.global_person.role or role

            if role == "non_human" or (tstate and not tstate.active):
                continue

            color = self._color_for(det.class_id, det.tracker_id, role=role)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, self.thickness)

            # Draw face recognition bounding box when available
            face_box = getattr(tstate, "face_box", None) if tstate is not None else None
            if face_box is not None and len(face_box) == 4:
                fx1, fy1, fx2, fy2 = (int(v) for v in face_box)
                if fx2 > fx1 and fy2 > fy1:
                    face_color = (0, 215, 255) if getattr(tstate, "employee_code", None) else (201, 206, 0)
                    cv2.rectangle(canvas, (fx1, fy1), (fx2, fy2), face_color, 2)

            label = self._label_for(
                det.class_name,
                det.class_id,
                det.confidence,
                det.tracker_id,
                track_state=tstate,
            )
            img_utils.draw_label(canvas, label, (x1, max(y1, 14)), color)
        return canvas

    def annotate_seats(
        self,
        frame: np.ndarray,
        seat_states: Any,
        copy: bool = False,
    ) -> np.ndarray:
        """Overlay color-coded seat zones and live seat-time timers onto a frame."""
        if not seat_states:
            return frame
        canvas = frame.copy() if copy else frame

        color_map = {
            "on_seat": (46, 204, 113),      # Green
            "grace": (15, 196, 241),        # Amber
            "debounce": (230, 176, 52),     # Soft Blue
            "away": (117, 118, 255),        # Coral / Red
            "unoccupied": (166, 165, 149),  # Slate Gray
        }

        for seat in seat_states:
            pts = getattr(seat, "polygon", None)
            if not pts or len(pts) < 3:
                continue
            state = getattr(seat, "state", "unoccupied")
            color = color_map.get(state, (166, 165, 149))
            alpha = 0.20 if state in ("on_seat", "away") else 0.12

            sec = int(getattr(seat, "total_on_seat_seconds", 0.0))
            m, rsec = divmod(sec, 60)
            h, m = divmod(m, 60)
            dur_str = f"{h}h {m}m" if h > 0 else (f"{m}m {rsec}s" if m > 0 else f"{rsec}s")
            owner = getattr(seat, "employee_name", "") or getattr(seat, "name", "")
            status_tag = getattr(seat, "live_status_label", state.title())
            label = f"{seat.name} ({owner}): {status_tag} | {dur_str}"

            img_utils.draw_polygon(
                canvas,
                pts,
                color=color,
                thickness=2,
                fill_alpha=alpha,
                label=label,
            )
        return canvas

    def annotate_count(
        self, frame: np.ndarray, detections: Detections, copy: bool = False
    ) -> np.ndarray:
        canvas = frame if not copy else frame.copy()
        counts: dict[str, int] = {}
        for det in detections:
            name = det.class_name or str(det.class_id)
            counts[name] = counts.get(name, 0) + 1
        y = 24
        for name, n in counts.items():
            img_utils.draw_label(canvas, f"{name}: {n}", (8, y), self.config_primary_bgr)
            y += 26
        return canvas

    @property
    def config_primary_bgr(self) -> Color:
        return img_utils.hex_to_bgr(self.config.dashboard.primary_color)

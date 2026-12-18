from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]
BBox = Tuple[float, float, float, float]
Polygon = Sequence[Point]
Segment = Tuple[Point, Point]


def bbox_center(box: BBox) -> Point:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def bbox_bottom_center(box: BBox) -> Point:
    x1, _, x2, y2 = box
    return ((x1 + x2) / 2.0, y2)


def bbox_area(box: BBox) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(box_a: BBox, box_b: BBox) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h
    if intersection <= 0.0:
        return 0.0

    union = bbox_area(box_a) + bbox_area(box_b) - intersection
    return intersection / union if union > 0.0 else 0.0


def euclidean(p: Point, q: Point) -> float:
    return float(np.hypot(p[0] - q[0], p[1] - q[1]))


def point_to_segment_distance(point: Point, segment: Segment) -> float:
    p = np.asarray(point, dtype=float)
    a = np.asarray(segment[0], dtype=float)
    b = np.asarray(segment[1], dtype=float)

    ab = b - a
    ab_len_sq = float(ab @ ab)
    if ab_len_sq == 0.0:
        return float(np.linalg.norm(p - a))
    t = float(np.clip((p - a) @ ab / ab_len_sq, 0.0, 1.0))
    projection = a + t * ab
    return float(np.linalg.norm(p - projection))


def point_in_polygon(point: Point, polygon: Polygon) -> bool:
    x, y = point
    verts = list(polygon)
    n = len(verts)
    if n < 3:
        return False

    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = verts[i]
        xj, yj = verts[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def distance_to_polygon(point: Point, polygon: Polygon) -> float:
    verts = list(polygon)
    if len(verts) < 2:
        return float("inf")
    if len(verts) >= 3 and point_in_polygon(point, verts):
        return 0.0
    n = len(verts)
    best = float("inf")
    for i in range(n):
        edge = (verts[i], verts[(i + 1) % n])
        best = min(best, point_to_segment_distance(point, edge))
    return best


def polygon_area(polygon: Polygon) -> float:
    verts = np.asarray(polygon, dtype=float)
    if len(verts) < 3:
        return 0.0
    x = verts[:, 0]
    y = verts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _orientation(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def side_of_line(point: Point, line: Segment) -> int:
    value = _orientation(line[0], line[1], point)
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def segments_intersect(seg1: Segment, seg2: Segment) -> bool:
    p1, p2 = seg1
    p3, p4 = seg2
    d1 = _orientation(p3, p4, p1)
    d2 = _orientation(p3, p4, p2)
    d3 = _orientation(p1, p2, p3)
    d4 = _orientation(p1, p2, p4)

    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)):
        return True

    def _on_segment(a: Point, b: Point, c: Point) -> bool:
        return (
            min(a[0], b[0]) <= c[0] <= max(a[0], b[0])
            and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])
        )

    if d1 == 0 and _on_segment(p3, p4, p1):
        return True
    if d2 == 0 and _on_segment(p3, p4, p2):
        return True
    if d3 == 0 and _on_segment(p1, p2, p3):
        return True
    if d4 == 0 and _on_segment(p1, p2, p4):
        return True
    return False


def clamp_point(point: Point, width: int, height: int) -> Point:
    x = min(max(point[0], 0.0), float(width))
    y = min(max(point[1], 0.0), float(height))
    return (x, y)


def normalize_polygon(polygon: Iterable[Sequence[float]]) -> list[Point]:
    return [(float(p[0]), float(p[1])) for p in polygon]


def _clip_polygon_edge(
    pts: list[Point], is_inside, intersect
) -> list[Point]:
    if not pts:
        return []
    output: list[Point] = []
    prev = pts[-1]
    prev_in = is_inside(prev)
    for curr in pts:
        curr_in = is_inside(curr)
        if curr_in:
            if not prev_in:
                output.append(intersect(prev, curr))
            output.append(curr)
        elif prev_in:
            output.append(intersect(prev, curr))
        prev = curr
        prev_in = curr_in
    return output


def clip_polygon_to_bbox(polygon: Polygon, box: BBox) -> list[Point]:
    """Clip an arbitrary simple polygon against an axis-aligned bounding box."""
    verts = [(float(x), float(y)) for x, y in polygon]
    if len(verts) < 3:
        return []
    x1, y1, x2, y2 = (float(v) for v in box)
    if x2 <= x1 or y2 <= y1:
        return []

    def _lerp_x(a: Point, b: Point, edge_x: float) -> Point:
        dx = b[0] - a[0]
        t = (edge_x - a[0]) / dx if abs(dx) > 1e-9 else 0.0
        return (edge_x, a[1] + t * (b[1] - a[1]))

    def _lerp_y(a: Point, b: Point, edge_y: float) -> Point:
        dy = b[1] - a[1]
        t = (edge_y - a[1]) / dy if abs(dy) > 1e-9 else 0.0
        return (a[0] + t * (b[0] - a[0]), edge_y)

    pts = verts
    pts = _clip_polygon_edge(pts, lambda p: p[0] >= x1, lambda a, b: _lerp_x(a, b, x1))
    pts = _clip_polygon_edge(pts, lambda p: p[0] <= x2, lambda a, b: _lerp_x(a, b, x2))
    pts = _clip_polygon_edge(pts, lambda p: p[1] >= y1, lambda a, b: _lerp_y(a, b, y1))
    pts = _clip_polygon_edge(pts, lambda p: p[1] <= y2, lambda a, b: _lerp_y(a, b, y2))
    return pts


def bbox_polygon_overlap_ratio(box: BBox, polygon: Polygon) -> float:
    """Return fraction of bbox area overlapping the polygon (0.0 to 1.0)."""
    area = bbox_area(box)
    if area <= 0.0:
        return 0.0
    clipped = clip_polygon_to_bbox(polygon, box)
    if len(clipped) < 3:
        return 0.0
    return float(min(1.0, polygon_area(clipped) / area))


def box_matches_polygon(
    box: BBox,
    polygon: Polygon,
    mode: str = "center_or_iou",
    min_overlap: float = 0.20,
) -> Tuple[bool, float]:
    """Check whether a person bounding box occupies a seat polygon."""
    center = bbox_center(box)
    center_in = point_in_polygon(center, polygon)
    overlap = bbox_polygon_overlap_ratio(box, polygon)
    score = max(1.0 if center_in else 0.0, overlap)
    mode_norm = (mode or "center_or_iou").lower()
    if mode_norm == "center":
        return center_in, (1.0 if center_in else 0.0)
    if mode_norm in ("iou", "overlap"):
        return overlap >= min_overlap, overlap
    return (center_in or overlap >= min_overlap), score

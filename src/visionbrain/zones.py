"""Zone analytics — pure-Python 2D line-crossing counter (zero supervision import)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Tuple

Point = Tuple[float, float]


def _cross(o: Point, a: Point, b: Point) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _iter_track_centers(detections: Any) -> Iterable[tuple[int, Point]]:
    """Yield ``(track_id, (cx, cy))`` from sv.Detections-like objects or item dicts."""
    if detections is None:
        return
    if hasattr(detections, "xyxy") and hasattr(detections, "tracker_id"):
        tids = detections.tracker_id
        if tids is None:
            return
        for box, tid in zip(detections.xyxy, tids):
            if tid is None:
                continue
            yield int(tid), ((float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5)
        return
    for item in detections:
        if not isinstance(item, dict):
            continue
        tid = item.get("track_id")
        box = item.get("box") or item.get("bbox_xyxy")
        if tid is None or not box or len(box) < 4:
            continue
        yield int(tid), ((float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5)


@dataclass
class LineZoneCounter:
    """Count tracked objects whose trajectories cross the segment ``start -> end``."""

    start: tuple[int, int]
    end: tuple[int, int]
    in_count: int = 0
    out_count: int = 0
    _triggered: set[int] = field(default_factory=set, repr=False)
    _prev_pos: dict[int, Point] = field(default_factory=dict, repr=False)

    def update(self, detections: Any) -> dict[str, Any]:
        """Process one frame of tracked detections and return crossing counts."""
        a = (float(self.start[0]), float(self.start[1]))
        b = (float(self.end[0]), float(self.end[1]))
        crossed_in: list[int] = []
        crossed_out: list[int] = []

        for tid, pos in _iter_track_centers(detections):
            d_curr = _cross(a, b, pos)
            prev = self._prev_pos.get(tid)
            if prev is not None and tid not in self._triggered:
                d_prev = _cross(a, b, prev)
                if (d_prev < 0.0 < d_curr) or (d_prev > 0.0 > d_curr):
                    d3 = _cross(prev, pos, a)
                    d4 = _cross(prev, pos, b)
                    if (d3 >= 0.0 >= d4) or (d3 <= 0.0 <= d4):
                        self._triggered.add(tid)
                        if d_prev < 0.0 < d_curr:
                            self.in_count += 1
                            crossed_in.append(tid)
                        else:
                            self.out_count += 1
                            crossed_out.append(tid)
            if d_curr != 0.0:
                self._prev_pos[tid] = pos

        return {
            "in": self.in_count,
            "out": self.out_count,
            "crossed_in": crossed_in,
            "crossed_out": crossed_out,
        }

    def reset(self) -> None:
        """Reset all counts and tracked positions."""
        self.in_count = 0
        self.out_count = 0
        self._triggered.clear()
        self._prev_pos.clear()

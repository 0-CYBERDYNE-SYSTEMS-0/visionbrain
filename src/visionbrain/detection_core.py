"""Shared detection primitives — geometry, identity tracking, validation.

This is the single implementation of "what a detection is and how detections
relate" for every surface that shows one: the Ground Control web app, CLI
pipelines, and the live bridge hub (which imports this package directly).
Lifted from the bridge's engines.py/tracking.py after field-hardening, so the
live-tested semantics (IoU matching, ambiguity margin, cross-engine soft/hard
validation, Falcon duplicate suppression) are canonical everywhere.

All functions are pure Python with no MLX/model dependencies, so they are
safe to use and test on any host.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence

log = logging.getLogger("visionbrain.detection_core")

AGREE_IOU_THRESHOLD = 0.5
VALIDATE_MODES = ("off", "soft", "hard")

# Identity persistence must outlive engine throttle gaps (Falcon >=1s,
# LFM >=1.5s) so held re-publishes keep the same track_id/color_id instead of
# cycling the palette on every re-detect.
DEFAULT_TRACK_TTL_MS = 4000
DEFAULT_MAX_FRAME_GAP = 60
DEFAULT_MATCH_IOU = 0.30
DEFAULT_AMBIGUITY_MARGIN = 0.05
DEFAULT_PALETTE_SIZE = 8


def box_iou(a: list[float], b: list[float]) -> float:
    """IoU of two xyxy boxes in any shared coordinate space (0.0 if invalid)."""
    if len(a) < 4 or len(b) < 4:
        return 0.0
    ax1, ay1, ax2, ay2 = (float(v) for v in a[:4])
    bx1, by1, bx2, by2 = (float(v) for v in b[:4])
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def labels_compatible(a: str, b: str) -> bool:
    """Casefold equal, or one label contains the other (e.g. cow vs brown cow)."""
    la = (a or "").casefold().strip()
    lb = (b or "").casefold().strip()
    if not la or not lb:
        return False
    if la == lb:
        return True
    return la in lb or lb in la


def dedup_detections(
    items: Iterable[dict[str, Any]],
    *,
    threshold: float,
) -> list[dict[str, Any]]:
    """Merge near-duplicate boxes whose centers sit within ``threshold``.

    Unit-agnostic: boxes must share one coordinate space and the threshold is
    expressed in that same space (the bridge passes normalized boxes with the
    TII-official 0.01; offline pixel-space callers pass a pixel value).

    mlx-vlm does not expose Falcon's ``SamplingParams.coord_dedup_threshold``,
    so it is applied here as post-processing — the documented defense against
    Falcon's residual duplicate boxes on dense scenes. A non-positive
    threshold disables dedup.
    """
    if threshold <= 0:
        return list(items)
    kept: list[dict[str, Any]] = []
    for item in items:
        box = item.get("box")
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            kept.append(item)
            continue
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0
        dup = False
        for k in kept:
            kb = k.get("box")
            if not isinstance(kb, (list, tuple)) or len(kb) < 4:
                continue
            kcx = (kb[0] + kb[2]) / 2.0
            kcy = (kb[1] + kb[3]) / 2.0
            if abs(cx - kcx) <= threshold and abs(cy - kcy) <= threshold:
                dup = True
                break
        if not dup:
            kept.append(item)
    return kept


@dataclass
class _Track:
    track_id: int
    label: str
    box: list[float]
    last_frame_id: int
    last_seen_ms: int
    color_id: int


class PersistentTrackManager:
    """Assign session-local IDs without adding GPU work or unbounded history."""

    def __init__(
        self,
        *,
        ttl_ms: int = DEFAULT_TRACK_TTL_MS,
        max_frame_gap: int = DEFAULT_MAX_FRAME_GAP,
        match_iou: float = DEFAULT_MATCH_IOU,
        ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN,
        palette_size: int = DEFAULT_PALETTE_SIZE,
    ) -> None:
        self.ttl_ms = max(1, int(ttl_ms))
        self.max_frame_gap = max(1, int(max_frame_gap))
        self.match_iou = max(0.0, min(float(match_iou), 1.0))
        self.ambiguity_margin = max(0.0, float(ambiguity_margin))
        self.palette_size = max(1, int(palette_size))
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1
        self.epoch = 0

    def reset(self) -> int:
        """Clear all tracks; returns the new epoch counter."""
        self._tracks.clear()
        self._next_id = 1
        self.epoch += 1
        return self.epoch

    def _expire(self, frame_id: int, now_ms: int) -> None:
        expired = [
            track_id
            for track_id, track in self._tracks.items()
            if now_ms - track.last_seen_ms > self.ttl_ms
            or frame_id - track.last_frame_id > self.max_frame_gap
            or frame_id < track.last_frame_id
        ]
        for track_id in expired:
            self._tracks.pop(track_id, None)

    def assign(
        self,
        items: list[dict[str, Any]],
        *,
        frame_id: int,
        now_ms: int,
    ) -> list[dict[str, Any]]:
        """Attach track_id/color_id/track_state to each item (copies returned)."""
        self._expire(frame_id, now_ms)
        used_tracks: set[int] = set()
        output: list[dict[str, Any]] = []

        for raw in items:
            item = dict(raw)
            label = str(item.get("label") or "object")
            box = list(item.get("box") or [])
            candidates: list[tuple[float, _Track]] = []
            if len(box) >= 4:
                for track in self._tracks.values():
                    if track.track_id in used_tracks:
                        continue
                    if not labels_compatible(label, track.label):
                        continue
                    iou = box_iou(box, track.box)
                    if iou >= self.match_iou:
                        candidates.append((iou, track))
            candidates.sort(key=lambda pair: pair[0], reverse=True)

            ambiguous = (
                len(candidates) > 1
                and candidates[0][0] - candidates[1][0] < self.ambiguity_margin
            )
            if candidates and not ambiguous:
                confidence, track = candidates[0]
                track.label = label
                track.box = box[:4]
                track.last_frame_id = frame_id
                track.last_seen_ms = now_ms
                state = "active"
            else:
                track_id = self._next_id
                self._next_id += 1
                track = _Track(
                    track_id=track_id,
                    label=label,
                    box=box[:4],
                    last_frame_id=frame_id,
                    last_seen_ms=now_ms,
                    color_id=(track_id - 1) % self.palette_size,
                )
                self._tracks[track_id] = track
                confidence = 0.0 if ambiguous else 1.0
                state = "uncertain" if ambiguous else "new"

            used_tracks.add(track.track_id)
            item["track_id"] = track.track_id
            item["color_id"] = track.color_id
            item["track_state"] = state
            item["track_confidence"] = round(float(confidence), 4)
            output.append(item)
        return output


def merge_validate(
    sam_items: Iterable[dict[str, Any]],
    falcon_items: Iterable[dict[str, Any]],
    mode: str = "soft",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Cross-validate two engine lists (IoU + label match).

    Returns ``(overlay_items, llm_items, stats)``.

    Modes:
      off  — all sam + falcon; llm = all
      soft — all items; also emit agree for matches; llm prefers agrees first
      hard — only agrees survive; solos suppressed (counted in stats)

    Single-engine input: validate is a no-op (no agree possible).
    """
    sam = [dict(i, source=i.get("source") or "sam") for i in sam_items]
    fal = [dict(i, source=i.get("source") or "falcon") for i in falcon_items]
    mode = mode if mode in VALIDATE_MODES else "soft"

    stats = {"sam": len(sam), "falcon": len(fal), "agree": 0, "suppressed": 0}

    if not sam or not fal:
        combined = sam + fal
        for i, it in enumerate(combined):
            # Preserve pre-assigned (e.g. SAM-tracking) ids; else stable index.
            it.setdefault("track_id", i)
        return combined, list(combined), stats

    used_f: set[int] = set()
    agrees: list[dict[str, Any]] = []
    sam_solo: list[dict[str, Any]] = []
    for s in sam:
        best_j = -1
        best_iou = 0.0
        for j, f in enumerate(fal):
            if j in used_f:
                continue
            if not labels_compatible(str(s.get("label", "")), str(f.get("label", ""))):
                continue
            iou = box_iou(list(s.get("box") or []), list(f.get("box") or []))
            if iou >= AGREE_IOU_THRESHOLD and iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0:
            used_f.add(best_j)
            f = fal[best_j]
            score_s = float(s.get("score") or 0.0)
            score_f = float(f.get("score") or 0.0)
            agree = {
                "label": s.get("label", f.get("label", "object")),
                "score": round((score_s + score_f) / 2.0, 4),
                "box": list(s.get("box") or f.get("box") or [0, 0, 0, 0]),
                "source": "agree",
            }
            if "polygon" in s:
                agree["polygon"] = s["polygon"]
            agrees.append(agree)
        else:
            sam_solo.append(s)

    fal_solo = [f for j, f in enumerate(fal) if j not in used_f]
    stats["agree"] = len(agrees)

    if mode == "off":
        overlay = sam + fal
        llm = list(overlay)
    elif mode == "hard":
        overlay = list(agrees)
        llm = list(agrees)
        stats["suppressed"] = len(sam_solo) + len(fal_solo)
        if stats["suppressed"]:
            log.debug("hard validate suppressed %d solo boxes", stats["suppressed"])
    else:  # soft
        overlay = agrees + sam_solo + fal_solo
        llm = agrees + sam_solo + fal_solo

    for i, it in enumerate(overlay):
        it.setdefault("track_id", i)
    if llm is not overlay:
        for i, it in enumerate(llm):
            it.setdefault("track_id", i)
    return overlay, llm, stats


def _slice_mask_roi(
    m: Any, bbox_xyxy: Optional[Sequence[float]]
) -> tuple[Any, int, int, bool]:
    """Return a zero-copy 2D ROI view of *m* from pixel-space ``bbox_xyxy``."""
    if bbox_xyxy is None or len(bbox_xyxy) < 4:
        return m, 0, 0, False
    mh, mw = m.shape
    x1, y1, x2, y2 = (
        float(bbox_xyxy[0]),
        float(bbox_xyxy[1]),
        float(bbox_xyxy[2]),
        float(bbox_xyxy[3]),
    )
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    rx1 = max(0, int(math.floor(x1)) - 1)
    ry1 = max(0, int(math.floor(y1)) - 1)
    rx2 = min(mw, int(math.ceil(x2)) + 1)
    ry2 = min(mh, int(math.ceil(y2)) + 1)
    if rx2 <= rx1 or ry2 <= ry1 or (rx1 == 0 and ry1 == 0 and rx2 == mw and ry2 == mh):
        return m, 0, 0, False
    return m[ry1:ry2, rx1:rx2], rx1, ry1, True


def _rows_to_normalized_polygon(
    ys_list: list[int],
    left_list: list[int],
    right_list: list[int],
    width: int,
    height: int,
) -> list[list[float]]:
    sx = max(1.0, float(width))
    sy = max(1.0, float(height))
    n = len(ys_list)
    out = [
        [
            round(max(0.0, min(1.0, float(left_list[k]) / sx)), 4),
            round(max(0.0, min(1.0, float(ys_list[k]) / sy)), 4),
        ]
        for k in range(n)
    ]
    out.extend(
        [
            round(max(0.0, min(1.0, float(right_list[k]) / sx)), 4),
            round(max(0.0, min(1.0, float(ys_list[k]) / sy)), 4),
        ]
        for k in range(n - 1, -1, -1)
    )
    return out


def mask_to_polygon(
    mask: Any,
    width: int,
    height: int,
    max_points: int = 48,
    *,
    bbox_xyxy: Optional[Sequence[float]] = None,
) -> Optional[list[list[float]]]:
    """Extract a normalized outline polygon from a binary mask.

    Traces per-row pixel runs (leftmost/rightmost true pixel) top-down then
    back up — a dependency-free contour approximation suited to the blobby
    single-object masks SAM produces. When ``bbox_xyxy`` (pixel space) is
    provided, slices a zero-copy ROI first so 4K masks scan only the object's
    footprint while producing bit-exact identical coordinates.

    Returns ``[[x, y], ...]`` normalized to 0-1 and rounded to 4 decimals, or
    ``None`` when the mask is empty/invalid or numpy is unavailable.
    """
    if mask is None:
        return None
    try:
        import numpy as np
    except ImportError:
        return None

    m = np.asarray(mask)
    if m.ndim != 2 or m.size == 0:
        return None

    sub, rx1, ry1, sliced = _slice_mask_roi(m, bbox_xyxy)
    true_rows = np.flatnonzero(sub.any(axis=1))
    if true_rows.size == 0 and sliced:
        sub, rx1, ry1 = m, 0, 0
        true_rows = np.flatnonzero(sub.any(axis=1))
    if true_rows.size == 0:
        return None

    # Subsample rows so the emitted polygon stays bounded on wire + canvas.
    max_points = max(6, int(max_points))
    step = max(1, true_rows.size // (max_points // 2))
    sampled_idx = true_rows[::step]
    if sampled_idx[-1] != true_rows[-1]:
        sampled_idx = np.append(sampled_idx, true_rows[-1])

    rows_slice = sub[sampled_idx]
    if rows_slice.dtype != np.bool_:
        rows_slice = rows_slice != 0
    left = np.argmax(rows_slice, axis=1) + rx1
    right = (rows_slice.shape[1] - 1) - np.argmax(rows_slice[:, ::-1], axis=1) + rx1
    ys = sampled_idx + ry1

    return _rows_to_normalized_polygon(
        ys.tolist(), left.tolist(), right.tolist(), width, height
    )


def mask_to_contour_polygon(
    mask: Any,
    width: int,
    height: int,
    *,
    max_points: int = 48,
    bbox_xyxy: Optional[Sequence[float]] = None,
) -> Optional[list[list[float]]]:
    """Extract a simplified external contour polygon from a binary mask.

    Uses OpenCV ``findContours`` + ``approxPolyDP`` over a zero-copy ROI when
    available, falling back cleanly to :func:`mask_to_polygon` when OpenCV is
    absent or the mask contour has fewer than 3 vertices.
    """
    if mask is None:
        return None
    try:
        import numpy as np
    except ImportError:
        return None

    m = np.asarray(mask)
    if m.ndim != 2 or m.size == 0:
        return None

    try:
        import cv2
    except ImportError:
        return mask_to_polygon(
            m, width, height, max_points=max_points, bbox_xyxy=bbox_xyxy
        )

    sub, rx1, ry1, sliced = _slice_mask_roi(m, bbox_xyxy)
    if not sub.any():
        if not sliced or not m.any():
            return None
        sub, rx1, ry1 = m, 0, 0

    if sub.dtype == np.uint8:
        bin_u8 = np.ascontiguousarray(sub)
    else:
        bin_u8 = np.ascontiguousarray(sub != 0, dtype=np.uint8)

    contours, _ = cv2.findContours(bin_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=lambda c: (cv2.contourArea(c), len(c)))
    cap = max(6, int(max_points))
    approx = largest
    if len(approx) > cap:
        peri = cv2.arcLength(largest, True)
        if peri > 0:
            eps = 0.002
            while len(approx) > cap and eps <= 0.25:
                approx = cv2.approxPolyDP(largest, eps * peri, True)
                eps *= 1.6

    pts = approx.reshape(-1, 2)
    if len(pts) > cap:
        idx = np.linspace(0, len(pts) - 1, num=cap, dtype=int)
        pts = pts[idx]
    if len(pts) < 3:
        return mask_to_polygon(
            m, width, height, max_points=cap, bbox_xyxy=bbox_xyxy
        )

    sx = max(1.0, float(width))
    sy = max(1.0, float(height))
    return [
        [
            round(max(0.0, min(1.0, float(x + rx1) / sx)), 4),
            round(max(0.0, min(1.0, float(y + ry1) / sy)), 4),
        ]
        for x, y in pts.tolist()
    ]


def _parse_coco_rle_counts(rle: dict[str, Any]) -> tuple[int, int, list[int]]:
    """Parse compressed (LEB128 str/bytes) or uncompressed COCO RLE into runs."""
    if not isinstance(rle, dict) or "size" not in rle or "counts" not in rle:
        raise ValueError("COCO RLE must be a dict with 'size' and 'counts'")
    size = rle["size"]
    if not isinstance(size, (list, tuple)) or len(size) != 2:
        raise ValueError("COCO RLE 'size' must be a 2-element [height, width]")
    h, w = int(size[0]), int(size[1])
    raw = rle["counts"]
    if isinstance(raw, (str, bytes, bytearray)):
        buf = raw.encode("ascii") if isinstance(raw, str) else bytes(raw)
        cnts: list[int] = []
        n = len(buf)
        p = 0
        while p < n:
            x = 0
            k = 0
            more = 1
            while more and p < n:
                c = buf[p] - 48
                x |= (c & 0x1F) << (5 * k)
                more = c & 0x20
                p += 1
                k += 1
                if not more and (c & 0x10):
                    x |= -(1 << (5 * k))
            if len(cnts) > 2:
                x += cnts[-2]
            cnts.append(x)
        return h, w, cnts
    return h, w, [int(v) for v in raw]


def decode_coco_rle(rle: dict[str, Any]) -> Any:
    """Decode a compressed or uncompressed COCO RLE mask using pure NumPy.

    Returns a ``(H, W)`` ``uint8`` binary mask (values 0/1) bit-identical to
    ``pycocotools.mask.decode``.
    """
    import numpy as np

    h, w, cnts = _parse_coco_rle_counts(rle)
    if h <= 0 or w <= 0:
        return np.zeros((max(0, h), max(0, w)), dtype=np.uint8)
    total = h * w
    out = np.zeros(total, dtype=np.uint8)
    if len(cnts) < 2:
        return out.reshape((h, w), order="F")

    n_fg = len(cnts) // 2
    if n_fg <= 8192:
        starts = np.cumsum(np.asarray(cnts, dtype=np.int64))
        fg_starts = starts[0 : 2 * n_fg : 2].tolist()
        fg_lens = cnts[1 : 2 * n_fg : 2]
        for s_idx, length in zip(fg_starts, fg_lens):
            if length > 0 and s_idx < total:
                end = s_idx + length
                out[s_idx : end if end < total else total] = 1
        return out.reshape((h, w), order="F")

    vals = np.zeros(len(cnts), dtype=np.uint8)
    vals[1::2] = 1
    flat = np.repeat(vals, np.asarray(cnts, dtype=np.int64))
    if flat.size < total:
        out[: flat.size] = flat
        return out.reshape((h, w), order="F")
    return flat[:total].reshape((h, w), order="F")


def rle_to_polygon_fast(
    rle: dict[str, Any],
    *,
    max_points: int = 48,
) -> Optional[list[list[float]]]:
    """Extract a normalized polygon directly from COCO RLE without full-canvas decode.

    Decodes sparse foreground column strips directly into per-row min/max
    bounds (O(H) memory instead of O(H*W)), matching :func:`mask_to_polygon`
    bit-for-bit on the decoded mask.
    """
    try:
        import numpy as np
    except ImportError:
        return None

    try:
        h, w, cnts = _parse_coco_rle_counts(rle)
    except (ValueError, TypeError):
        return None
    if h <= 0 or w <= 0 or len(cnts) < 2:
        return None

    total = h * w
    starts = np.cumsum(np.asarray(cnts, dtype=np.int64))
    n_fg = len(cnts) // 2
    fg_starts = starts[0 : 2 * n_fg : 2]
    fg_lens = np.asarray(cnts[1 : 2 * n_fg : 2], dtype=np.int64)
    valid = (fg_lens > 0) & (fg_starts < total)
    if not valid.any():
        return None

    fg_starts = fg_starts[valid]
    fg_ends = np.minimum(fg_starts + fg_lens[valid] - 1, total - 1)

    c_starts = (fg_starts // h).tolist()
    r_starts = (fg_starts % h).tolist()
    c_ends = (fg_ends // h).tolist()
    r_ends = (fg_ends % h).tolist()

    row_min = np.full(h, w, dtype=np.int32)
    row_max = np.full(h, -1, dtype=np.int32)

    strips_max: list[tuple[int, int, int]] = []
    strips_min: list[tuple[int, int, int]] = []
    for cs, rs, ce, re in zip(c_starts, r_starts, c_ends, r_ends):
        if cs == ce:
            strips_max.append((cs, rs, re + 1))
            strips_min.append((cs, rs, re + 1))
        else:
            strips_max.append((cs, rs, h))
            strips_min.append((cs, rs, h))
            if ce > cs + 1:
                strips_max.append((ce - 1, 0, h))
                strips_min.append((cs + 1, 0, h))
            strips_max.append((ce, 0, re + 1))
            strips_min.append((ce, 0, re + 1))

    # Columns are non-decreasing in Fortran order: forward writes yield exact
    # per-row max_col and reverse writes yield exact per-row min_col.
    for col, r0, r1 in strips_max:
        row_max[r0:r1] = col
    for col, r0, r1 in reversed(strips_min):
        row_min[r0:r1] = col

    true_rows = np.flatnonzero(row_max >= 0)
    if true_rows.size == 0:
        return None

    max_points = max(6, int(max_points))
    step = max(1, true_rows.size // (max_points // 2))
    sampled_idx = true_rows[::step]
    if sampled_idx[-1] != true_rows[-1]:
        sampled_idx = np.append(sampled_idx, true_rows[-1])

    return _rows_to_normalized_polygon(
        sampled_idx.tolist(),
        row_min[sampled_idx].tolist(),
        row_max[sampled_idx].tolist(),
        w,
        h,
    )


def polygon_to_q16(
    poly: Optional[Sequence[Sequence[float]]],
    *,
    max_points: Optional[int] = None,
) -> list[int]:
    """Quantize a normalized ``[[x, y], ...]`` polygon to flat uint16 pairs."""
    if not poly:
        return []
    pts = poly[:max_points] if max_points is not None else poly
    coords: list[int] = []
    for pt in pts:
        if len(pt) < 2:
            continue
        x = int(round(float(pt[0]) * 65535.0))
        y = int(round(float(pt[1]) * 65535.0))
        coords.append(0 if x < 0 else (65535 if x > 65535 else x))
        coords.append(0 if y < 0 else (65535 if y > 65535 else y))
    return coords


def q16_to_polygon(q16: Optional[Sequence[int]]) -> list[list[float]]:
    """Decode flat uint16 pairs ``[x0, y0, ...]`` back to normalized ``[[x, y], ...]``."""
    if not q16:
        return []
    n = (len(q16) // 2) * 2
    out: list[list[float]] = []
    for i in range(0, n, 2):
        x = int(q16[i])
        y = int(q16[i + 1])
        x = 0 if x < 0 else (65535 if x > 65535 else x)
        y = 0 if y < 0 else (65535 if y > 65535 else y)
        out.append([round(x / 65535.0, 4), round(y / 65535.0, 4)])
    return out

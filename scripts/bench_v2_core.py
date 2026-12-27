#!/usr/bin/env python3
"""Reproducible before/after microbenchmarks for VisionBrain v2 Hyperfast Core.

Measures the exact v1 baseline implementations side-by-side with the v2
upgrades on synthetic 4K/300-query workloads (zero MLX weights required):

  1. mask_to_polygon on 4K (3840x2160) mask — v1 full-canvas vs v2 ROI+argmax
  2. COCO RLE -> polygon on 4K — v1 pycocotools full decode vs v2 sparse strip
  3. Motion delta on 4K BGR — v1 full-res float64 diff vs v2 64x36 uint8 thumb
  4. RF-DETR 300-query postprocess — v1 Python loop vs v2 vectorized NumPy
  5. gemma_inference.available_backend() — uncached probe vs 15s TTL cache hit
"""

from __future__ import annotations

import statistics
import time
import types
from unittest import mock

import cv2
import numpy as np
from pycocotools import mask as mask_utils

from visionbrain import gemma_inference as gi
from visionbrain.detection_core import mask_to_polygon, rle_to_polygon_fast
from visionbrain.rfdetr_inference import IGNORED_LABELS, to_items
from visionbrain.sam3_inference import _thumbnail_motion_delta


def _bench(fn, *, warmup: int = 5, iters: int = 50) -> float:
    """Return median latency in milliseconds."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


# ── Legacy v1 baselines (preserved verbatim for apples-to-apples comparison) ──


def _v1_mask_to_polygon(mask: np.ndarray, width: int, height: int, max_points: int = 48):
    m = np.asarray(mask)
    m = m != 0
    true_rows = np.nonzero(m.any(axis=1))[0]
    if true_rows.size == 0:
        return None
    max_points = max(6, int(max_points))
    step = max(1, true_rows.size // (max_points // 2))
    sampled = true_rows[::step].tolist()
    if sampled[-1] != int(true_rows[-1]):
        sampled.append(int(true_rows[-1]))
    left, right = [], []
    for r in sampled:
        cols = np.nonzero(m[r])[0]
        left.append(int(cols[0]))
        right.append(int(cols[-1]))
    poly = [[left[k], int(sampled[k])] for k in range(len(sampled))]
    poly += [[right[k], int(sampled[k])] for k in range(len(sampled) - 1, -1, -1)]
    sx, sy = max(1.0, float(width)), max(1.0, float(height))
    return [
        [round(max(0.0, min(1.0, float(x) / sx)), 4),
         round(max(0.0, min(1.0, float(y) / sy)), 4)]
        for x, y in poly
    ]


def _v1_motion_delta_4k(frame_bgr: np.ndarray, prev_gray: np.ndarray) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(np.abs(gray.astype(float) - prev_gray.astype(float)).mean() / 255.0)


def _v1_detr_to_items(boxes, scores, labels, width: int, height: int, threshold: float = 0.30, limit: int = 32):
    items = []
    for box, score, label in zip(boxes, scores, labels):
        s = float(score)
        if s < threshold:
            continue
        name = str(label).strip()
        if name.lower() in IGNORED_LABELS:
            continue
        x1, y1, x2, y2 = (float(v) for v in box[:4])
        norm = [
            round(max(0.0, min(x1 / width, 1.0)), 4),
            round(max(0.0, min(y1 / height, 1.0)), 4),
            round(max(0.0, min(x2 / width, 1.0)), 4),
            round(max(0.0, min(y2 / height, 1.0)), 4),
        ]
        if norm[2] <= norm[0] or norm[3] <= norm[1]:
            continue
        items.append({"label": name, "score": round(s, 4), "box": norm, "source": "detr"})
    items.sort(key=lambda it: -it["score"])
    return items[:limit]


def main() -> None:
    print("VisionBrain v2 Hyperfast Core — Reproducible Before/After Benchmark")
    print("=" * 72)

    # 1. mask_to_polygon on 4K (3840x2160) with a typical 320x240 object
    W, H = 3840, 2160
    mask_4k = np.zeros((H, W), dtype=np.uint8)
    mask_4k[920:1160, 1700:2020] = 1
    bbox_4k = (1700.0, 920.0, 2020.0, 1160.0)

    p_v1 = _v1_mask_to_polygon(mask_4k, W, H)
    p_v2 = mask_to_polygon(mask_4k, W, H, bbox_xyxy=bbox_4k)
    assert p_v1 == p_v2, "mask_to_polygon parity mismatch!"

    t_m_v1 = _bench(lambda: _v1_mask_to_polygon(mask_4k, W, H), iters=30)
    t_m_v2 = _bench(lambda: mask_to_polygon(mask_4k, W, H, bbox_xyxy=bbox_4k), iters=200)
    print(f"1. mask_to_polygon (4K, 320x240 ROI):   v1={t_m_v1:7.3f} ms -> v2={t_m_v2:7.3f} ms  ({t_m_v1 / t_m_v2:6.1f}x faster)")

    # 2. Sparse COCO RLE -> polygon on 4K
    rle_4k = mask_utils.encode(np.asfortranarray(mask_4k))
    rle_4k_str = {"size": list(rle_4k["size"]), "counts": rle_4k["counts"].decode("utf-8")}
    p_rle_v2 = rle_to_polygon_fast(rle_4k_str)
    assert p_rle_v2 == p_v1, "rle_to_polygon_fast parity mismatch!"

    def _v1_rle_to_poly():
        r = {"size": rle_4k_str["size"], "counts": rle_4k_str["counts"].encode("utf-8")}
        decoded = mask_utils.decode(r)
        return _v1_mask_to_polygon(decoded, W, H)

    t_rle_v1 = _bench(_v1_rle_to_poly, iters=30)
    t_rle_v2 = _bench(lambda: rle_to_polygon_fast(rle_4k_str), iters=200)
    print(f"2. RLE -> polygon (4K sparse):          v1={t_rle_v1:7.3f} ms -> v2={t_rle_v2:7.3f} ms  ({t_rle_v1 / t_rle_v2:6.1f}x faster)")

    # 3. Motion delta on 4K BGR frame
    rng = np.random.default_rng(123)
    frame_a = rng.integers(0, 255, size=(H, W, 3), dtype=np.uint8)
    frame_b = frame_a.copy()
    frame_b[500:700, 500:700] = 200
    prev_gray_4k = cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY)
    _, prev_thumb = _thumbnail_motion_delta(frame_a, None)

    t_mot_v1 = _bench(lambda: _v1_motion_delta_4k(frame_b, prev_gray_4k), warmup=2, iters=15)
    t_mot_v2 = _bench(lambda: _thumbnail_motion_delta(frame_b, prev_thumb), warmup=5, iters=100)
    print(f"3. Motion diff (4K BGR -> gray):        v1={t_mot_v1:7.3f} ms -> v2={t_mot_v2:7.3f} ms  ({t_mot_v1 / t_mot_v2:6.1f}x faster)")

    # 4. RF-DETR 300-query postprocess (8 hits above threshold)
    boxes_300 = np.column_stack([
        rng.uniform(0, 1500, 300),
        rng.uniform(0, 800, 300),
        rng.uniform(1520, 1920, 300),
        rng.uniform(820, 1080, 300),
    ]).astype(np.float32)
    scores_300 = rng.uniform(0.01, 0.25, 300).astype(np.float32)
    scores_300[:8] = rng.uniform(0.40, 0.98, 8).astype(np.float32)
    labels_300 = ["car"] * 300

    assert _v1_detr_to_items(boxes_300, scores_300, labels_300, 1920, 1080) == to_items(
        boxes_300, scores_300, labels_300, 1920, 1080
    )
    t_detr_v1 = _bench(lambda: _v1_detr_to_items(boxes_300, scores_300, labels_300, 1920, 1080), iters=300)
    t_detr_v2 = _bench(lambda: to_items(boxes_300, scores_300, labels_300, 1920, 1080), iters=300)
    print(f"4. RF-DETR 300-query postprocess:       v1={t_detr_v1:7.3f} ms -> v2={t_detr_v2:7.3f} ms  ({t_detr_v1 / t_detr_v2:6.1f}x faster)")

    # 5. gemma_inference.available_backend() — simulated 50ms probe stall vs 15s TTL cache
    def _simulated_probe(req, timeout=None):
        time.sleep(0.05)  # simulates 50ms LAN probe (real unreachable stall was up to 15,000ms)
        raise OSError("unreachable")

    with (
        mock.patch.object(gi, "custom_backend_configured", return_value=False),
        mock.patch.object(gi.loader, "gemma4_record", return_value=types.SimpleNamespace(is_cached=False)),
        mock.patch.object(gi.urllib.request, "urlopen", side_effect=_simulated_probe),
    ):
        gi.invalidate_backend_cache()
        t0 = time.perf_counter()
        gi.available_backend()  # uncached cold probe (2 probes x 50ms = ~100ms)
        t_ab_cold = (time.perf_counter() - t0) * 1000.0
        t_ab_cached = _bench(lambda: gi.available_backend(), warmup=5, iters=500)
    print(f"5. available_backend() (cold vs cache): cold={t_ab_cold:6.2f} ms -> cached={t_ab_cached:6.4f} ms ({t_ab_cold / t_ab_cached:8.0f}x faster)")
    print("=" * 72)


if __name__ == "__main__":
    main()

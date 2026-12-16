"""Comprehensive verification suite for VisionBrain v2 Hyperfast Core & Bloat Strip.

Zero MLX hardware and zero external model weights required.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from pycocotools import mask as mask_utils


# ──────────────────────────────────────────────────────────────────────────────
# 1. Canonical Hyperfast Geometry & RLE (detection_core.py)
# ──────────────────────────────────────────────────────────────────────────────


class TestDetectionCoreV2:
    @staticmethod
    def _encode_rle(binary: np.ndarray, *, as_str: bool = True) -> dict:
        rle = mask_utils.encode(np.asfortranarray(binary.astype(np.uint8)))
        if as_str and isinstance(rle["counts"], bytes):
            rle["counts"] = rle["counts"].decode("utf-8")
        return rle

    def test_detection_core_has_zero_mlx_imports(self):
        src = Path(__file__).resolve().parents[1] / "src" / "visionbrain" / "detection_core.py"
        text = src.read_text(encoding="utf-8")
        assert "import mlx" not in text
        assert "from mlx" not in text

    @pytest.mark.parametrize("shape", ["rect", "circle", "l_shape", "4k_blob"])
    def test_mask_to_polygon_roi_bit_exact_parity(self, shape):
        from visionbrain.detection_core import mask_to_polygon

        if shape == "rect":
            h, w = 200, 320
            m = np.zeros((h, w), dtype=np.uint8)
            m[30:140, 50:220] = 1
            bbox = (50.0, 30.0, 220.0, 140.0)
        elif shape == "circle":
            h, w = 240, 320
            yy, xx = np.ogrid[:h, :w]
            m = (((xx - 170) ** 2 + (yy - 110) ** 2) <= 45 ** 2).astype(np.uint8)
            bbox = (125.0, 65.0, 215.0, 155.0)
        elif shape == "l_shape":
            h, w = 180, 260
            m = np.zeros((h, w), dtype=bool)
            m[20:120, 40:80] = True
            m[90:120, 40:180] = True
            bbox = (40.0, 20.0, 180.0, 120.0)
        else:
            h, w = 2160, 3840
            m = np.zeros((h, w), dtype=np.uint8)
            m[900:1120, 1600:1880] = 1
            m[940:1080, 1550:1910] = 1
            bbox = (1550.0, 900.0, 1910.0, 1120.0)

        full = mask_to_polygon(m, w, h, max_points=48)
        roi = mask_to_polygon(m, w, h, max_points=48, bbox_xyxy=bbox)
        assert full is not None
        assert roi == full

    def test_mask_to_polygon_roi_empty_slice_falls_back_to_full(self):
        from visionbrain.detection_core import mask_to_polygon

        m = np.zeros((100, 100), dtype=np.uint8)
        m[60:80, 60:80] = 1
        # Deliberately misaligned bbox pointing at empty corner
        full = mask_to_polygon(m, 100, 100)
        fallback = mask_to_polygon(m, 100, 100, bbox_xyxy=(0.0, 0.0, 10.0, 10.0))
        assert fallback == full

    def test_mask_to_contour_polygon_cv2_and_fallback(self, monkeypatch):
        from visionbrain.detection_core import mask_to_contour_polygon, mask_to_polygon

        h, w = 200, 300
        yy, xx = np.ogrid[:h, :w]
        m = (((xx - 150) ** 2 + (yy - 100) ** 2) <= 40 ** 2).astype(np.uint8)
        bbox = (110.0, 60.0, 190.0, 140.0)

        poly = mask_to_contour_polygon(m, w, h, max_points=24, bbox_xyxy=bbox)
        assert poly is not None
        assert 3 <= len(poly) <= 24
        assert all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in poly)
        assert mask_to_contour_polygon(np.zeros((50, 50), dtype=np.uint8), 50, 50) is None

        # Simulate cv2 missing -> falls back to mask_to_polygon
        monkeypatch.setitem(sys.modules, "cv2", None)
        fb = mask_to_contour_polygon(m, w, h, max_points=24, bbox_xyxy=bbox)
        assert fb == mask_to_polygon(m, w, h, max_points=24, bbox_xyxy=bbox)

    def test_decode_coco_rle_matches_pycocotools_bit_exact(self):
        from visionbrain.detection_core import decode_coco_rle

        rng = np.random.default_rng(42)
        cases = [
            np.zeros((64, 80), dtype=np.uint8),
            np.ones((32, 48), dtype=np.uint8),
            np.eye(50, dtype=np.uint8),
            (rng.random((90, 120)) > 0.7).astype(np.uint8),
        ]
        # Single pixel + multi-blob + 4K sparse
        single = np.zeros((100, 100), dtype=np.uint8)
        single[0, 0] = 1
        single[99, 99] = 1
        cases.append(single)

        big = np.zeros((1080, 1920), dtype=np.uint8)
        big[200:360, 400:700] = 1
        big[0:1080, 1200:1205] = 1  # full-height multi-column span
        cases.append(big)

        for mask in cases:
            rle_str = self._encode_rle(mask, as_str=True)
            rle_bytes = self._encode_rle(mask, as_str=False)
            assert np.array_equal(decode_coco_rle(rle_str), mask)
            assert np.array_equal(decode_coco_rle(rle_bytes), mask)

        # Uncompressed list counts
        uncompressed = {"size": [4, 4], "counts": [0, 3, 2, 4, 7]}
        decoded = decode_coco_rle(uncompressed)
        expected = np.zeros(16, dtype=np.uint8)
        expected[0:3] = 1
        expected[5:9] = 1
        assert np.array_equal(decoded, expected.reshape((4, 4), order="F"))

    def test_rle_to_polygon_fast_bit_exact_vs_full_decode(self):
        from visionbrain.detection_core import (
            decode_coco_rle,
            mask_to_polygon,
            rle_to_polygon_fast,
        )

        # Empty mask
        empty_rle = self._encode_rle(np.zeros((100, 100), dtype=np.uint8))
        assert rle_to_polygon_fast(empty_rle) is None

        # Multi-column + sparse 4K masks
        for h, w in [(120, 160), (2160, 3840)]:
            m = np.zeros((h, w), dtype=np.uint8)
            m[h // 4 : h // 2, w // 3 : w // 3 + 220] = 1
            m[0:h, w // 2 : w // 2 + 4] = 1  # spans full interior columns
            rle = self._encode_rle(m)
            fast_poly = rle_to_polygon_fast(rle, max_points=48)
            ref_poly = mask_to_polygon(decode_coco_rle(rle), w, h, max_points=48)
            assert fast_poly is not None
            assert fast_poly == ref_poly

    def test_polygon_q16_roundtrip_and_bounds(self):
        from visionbrain.detection_core import polygon_to_q16, q16_to_polygon

        poly = [[0.0, 0.0], [0.1234, 0.5678], [0.9999, 0.25], [1.0, 1.0]]
        q16 = polygon_to_q16(poly)
        assert len(q16) == len(poly) * 2
        assert all(isinstance(v, int) and 0 <= v <= 65535 for v in q16)
        assert q16_to_polygon(q16) == poly

        # Out-of-range coordinates clamp cleanly
        clamped = polygon_to_q16([[-0.5, 1.5], [0.5, 0.5]])
        assert clamped[:2] == [0, 65535]
        assert polygon_to_q16([]) == []
        assert q16_to_polygon([]) == []


# ──────────────────────────────────────────────────────────────────────────────
# 2. Canonical RF-DETR & TieredDetectorCascade (rfdetr_inference.py)
# ──────────────────────────────────────────────────────────────────────────────


class TestRFDETRAndCascade:
    def test_to_items_300_queries_vectorized(self):
        from visionbrain.rfdetr_inference import to_items

        rng = np.random.default_rng(7)
        boxes = np.zeros((300, 4), dtype=np.float32)
        boxes[:, 0] = rng.uniform(0, 400, 300)
        boxes[:, 1] = rng.uniform(0, 300, 300)
        boxes[:, 2] = boxes[:, 0] + rng.uniform(20, 150, 300)
        boxes[:, 3] = boxes[:, 1] + rng.uniform(20, 150, 300)
        scores = np.full(300, 0.05, dtype=np.float32)
        labels = ["car"] * 300

        # 5 high-scoring hits + 1 ignored label + 1 degenerate box
        scores[10] = 0.92
        labels[10] = "person"
        scores[20] = 0.85
        labels[20] = "unused"
        scores[30] = 0.77
        labels[30] = "truck"
        scores[40] = 0.65
        labels[40] = "car"
        boxes[40] = [100, 100, 100, 150]  # zero width -> dropped

        items = to_items(boxes, scores, labels, 640, 480, threshold=0.30, limit=32)
        assert [it["label"] for it in items] == ["person", "truck"]
        assert items[0]["score"] > items[1]["score"]
        assert all(it["source"] == "detr" for it in items)
        assert all(0.0 <= c <= 1.0 for it in items for c in it["box"])

    def test_is_blank_pil_and_numpy(self):
        from visionbrain.rfdetr_inference import is_blank

        black_pil = Image.fromarray(np.full((120, 160, 3), 3, dtype=np.uint8))
        bright_pil = Image.fromarray(np.full((120, 160, 3), 120, dtype=np.uint8))
        black_arr = np.zeros((120, 160, 3), dtype=np.uint8)
        night_arr = np.full((120, 160, 3), 2, dtype=np.uint8)
        night_arr[40:60, 60:90] = 220  # bright headlights in dark scene

        assert is_blank(black_pil) is True
        assert is_blank(black_arr) is True
        assert is_blank(bright_pil) is False
        assert is_blank(night_arr) is False

    def test_tiered_detector_cascade_routing(self):
        from visionbrain.rfdetr_inference import TieredDetectorCascade

        calls = {"t1": 0, "t2": 0}

        def fake_t1(img, thresh):
            calls["t1"] += 1
            return [
                {"label": "car", "score": 0.9, "box": [0.1, 0.1, 0.3, 0.3], "source": "detr"},
                {"label": "dog", "score": 0.8, "box": [0.5, 0.5, 0.6, 0.6], "source": "detr"},
            ]

        def fake_t2(img, prompts, thresh, task):
            calls["t2"] += 1
            return [
                {"label": prompts[0], "score": 0.88, "box": [0.2, 0.2, 0.4, 0.4], "source": "sam"}
            ]

        cascade = TieredDetectorCascade(
            tier1_fn=fake_t1,
            tier2_fn=fake_t2,
            motion_threshold=0.02,
            scene_cut_threshold=0.25,
            escalate_every=3,
        )

        # 1. Blank frame -> Tier 0 blank guard (zero detector calls)
        blank = np.zeros((64, 64, 3), dtype=np.uint8)
        r0 = cascade.step(blank, ["car"])
        assert r0.tier == 0 and r0.reason == "blank" and r0.items == []
        assert calls == {"t1": 0, "t2": 0}

        # 2. Closed-vocab moving frame -> Tier 1 RF-DETR, filtered to "car"
        scene_a = np.full((64, 64, 3), 80, dtype=np.uint8)
        r1 = cascade.step(scene_a, ["car"])
        assert r1.tier == 1 and r1.reason == "closed_vocab"
        assert [it["label"] for it in r1.items] == ["car"]
        assert calls == {"t1": 1, "t2": 0}

        # 3. Identical frame -> Tier 0 static cache hit
        r2 = cascade.step(scene_a.copy(), ["car"])
        assert r2.tier == 0 and r2.cached is True and r2.reason == "static_cache"
        assert [it["label"] for it in r2.items] == ["car"]
        assert calls == {"t1": 1, "t2": 0}

        # 4. Small motion change -> Tier 1 runs again (streak=2)
        scene_a2 = np.full((64, 64, 3), 95, dtype=np.uint8)
        r3 = cascade.step(scene_a2, ["car"])
        assert r3.tier == 1 and calls["t1"] == 2

        # 5. Escalation cadence hit (3rd non-cached closed-vocab step -> Tier 2)
        scene_a3 = np.full((64, 64, 3), 110, dtype=np.uint8)
        r4 = cascade.step(scene_a3, ["car"])
        assert r4.tier == 2 and r4.reason == "escalate_cadence"
        assert calls["t2"] == 1

        # 6. Scene cut (big delta >= 0.25) -> immediate Tier 2 escalation
        scene_cut = np.full((64, 64, 3), 240, dtype=np.uint8)
        r5 = cascade.step(scene_cut, ["car"])
        assert r5.tier == 2 and r5.reason == "scene_cut"
        assert calls["t2"] == 2

        # 7. Novel open-vocab prompt -> Tier 2 (even on same scene because config changed)
        r6 = cascade.step(scene_cut, ["solar panel"])
        assert r6.tier == 2 and r6.reason == "novel_prompt"
        assert calls["t2"] == 3

        # 8. Segment task requires masks -> Tier 2
        r7 = cascade.step(scene_cut, ["car"], task="segment")
        assert r7.tier == 2 and r7.reason == "segment_task"
        assert calls["t2"] == 4

        st = cascade.stats()
        assert st["tier0_blank"] == 1
        assert st["tier0_cached"] == 1
        assert st["tier1_runs"] == 2
        assert st["tier2_runs"] == 4
        assert st["scene_cuts"] == 1


# ──────────────────────────────────────────────────────────────────────────────
# 3. SAM 3.1 Pipeline Bug Fixes & Dead-Code Strip (sam3_inference.py)
# ──────────────────────────────────────────────────────────────────────────────


def _make_video(path: Path, frames: list[np.ndarray], fps: float = 10.0) -> None:
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert writer.isOpened()
    for f in frames:
        writer.write(f)
    writer.release()


class TestSam3InferenceFixes:
    def test_dead_functions_removed(self):
        from visionbrain import sam3_inference

        assert not hasattr(sam3_inference, "track_realtime")
        assert not hasattr(sam3_inference, "_iou_match_track_ids")

    def test_write_video_false_adaptive_motion_and_lazy_backbone(self, tmp_path, monkeypatch):
        from contextlib import nullcontext
        from visionbrain import sam3_inference as sam3

        # 6 frames: 0=gray40, 1=gray40 (static), 2=gray40 (static -> skipped!),
        # 3=gray50 (small motion -> detect with cached backbone, NO preprocess!),
        # 4=gray240 (scene cut -> forces backbone refresh!), 5=gray240 (static -> skipped!)
        vals = [40, 40, 40, 55, 240, 240]
        frames = [np.full((48, 64, 3), v, dtype=np.uint8) for v in vals]
        video = tmp_path / "clip.avi"
        _make_video(video, frames, fps=10.0)
        json_out = tmp_path / "dets.json"

        events = {"preprocess": 0, "backbone": 0, "detect": 0, "with_masks": []}

        class FakeProc:
            def preprocess_image(self, pil_img):
                events["preprocess"] += 1
                return {"pixel_values": np.zeros((1, 3, 16, 16), dtype=np.float32)}

        class FakeTracker:
            def __init__(self, **kw):
                pass

            def update(self, res):
                res.track_ids = np.arange(len(res.scores))
                return res

        def fake_backbone(model, px):
            events["backbone"] += 1
            return f"bb_{events['backbone']}"

        def fake_detect(predictor, bb, prompts, image_size, threshold, *, encoder_cache=None, with_masks=True):
            events["detect"] += 1
            events["with_masks"].append(with_masks)
            return types.SimpleNamespace(
                scores=np.array([0.9], dtype=np.float32),
                boxes=np.array([[10.0, 10.0, 40.0, 40.0]], dtype=np.float32),
                labels=[prompts[0]],
                masks=None,
            )

        fake_mlx = types.ModuleType("mlx")
        fake_mx = types.ModuleType("mlx.core")
        fake_mx.array = lambda x: x
        fake_mlx.core = fake_mx

        fake_mlx_vlm = types.ModuleType("mlx_vlm")
        fake_gen = types.ModuleType("mlx_vlm.generate")
        fake_gen.wired_limit = lambda model: nullcontext()
        fake_models = types.ModuleType("mlx_vlm.models")
        fake_sam31 = types.ModuleType("mlx_vlm.models.sam3_1")
        fake_sam31_gen = types.ModuleType("mlx_vlm.models.sam3_1.generate")
        fake_sam31_gen.SimpleTracker = FakeTracker
        fake_sam31_gen._get_backbone_features = fake_backbone
        fake_sam31_gen.draw_frame = lambda *a, **k: None

        for name, mod in [
            ("mlx", fake_mlx),
            ("mlx.core", fake_mx),
            ("mlx_vlm", fake_mlx_vlm),
            ("mlx_vlm.generate", fake_gen),
            ("mlx_vlm.models", fake_models),
            ("mlx_vlm.models.sam3_1", fake_sam31),
            ("mlx_vlm.models.sam3_1.generate", fake_sam31_gen),
        ]:
            monkeypatch.setitem(sys.modules, name, mod)

        monkeypatch.setattr(sam3, "_ensure_sam31", lambda *a, **k: (object(), FakeProc(), object()))
        monkeypatch.setattr(sam3, "detect_with_backbone_fast", fake_detect)

        stats, frame_data = sam3.track_video_with_json(
            str(video),
            ["car"],
            json_path=str(json_out),
            every_n_frames=1,
            backbone_every=10,
            write_video=False,
            adaptive_motion=True,
            motion_threshold=0.03,
            scene_cut_threshold=0.25,
        )

        # No UnboundLocalError when write_video=False; masks skipped on every detect
        assert stats.output_path == ""
        assert events["with_masks"] == [False, False, False]
        # Frame 0 (init), Frame 3 (small motion -> cached backbone), Frame 4 (scene cut -> backbone refresh)
        assert [f["frame_index"] for f in frame_data] == [0, 3, 4]
        assert events["detect"] == 3
        # Preprocess & backbone ran ONLY on frame 0 and scene-cut frame 4 (NOT on frame 3!)
        assert events["backbone"] == 2
        assert events["preprocess"] == 2

    def test_track_video_chunked_overlap_dedup_and_linear_ids(self, tmp_path, monkeypatch):
        from visionbrain import sam3_inference as sam3

        # 40 frames @ 10 fps = 4.0s; chunk_duration=1s, overlap=1s -> 4 chunks
        frames = [np.full((48, 64, 3), i * 5, dtype=np.uint8) for i in range(40)]
        video = tmp_path / "long.avi"
        _make_video(video, frames, fps=10.0)
        json_out = tmp_path / "chunked.json"

        monkeypatch.setattr(sam3, "_extract_segment", lambda src, s, d, out, max_width=0: out)

        def fake_track(seg_path, prompts, **kwargs):
            # Each chunk covers 1.0s + 1.0s overlap = 20 frames (indices 0, 5, 10, 15)
            # Local track IDs are always 0 and 1 per chunk.
            chunk_frames = [
                {
                    "frame_index": fi,
                    "timestamp": round(fi / 10.0, 3),
                    "n_detections": 2,
                    "detections": [
                        {"label": "car", "score": 0.9, "track_id": 0, "bbox_xyxy": [1, 1, 10, 10]},
                        {"label": "car", "score": 0.8, "track_id": 1, "bbox_xyxy": [20, 20, 30, 30]},
                    ],
                }
                for fi in (0, 5, 10, 15)
            ]
            return sam3.VideoTrackStats(20, 4, 10.0, 2, ""), chunk_frames

        monkeypatch.setattr(sam3, "track_video_with_json", fake_track)

        stats, merged = sam3.track_video_chunked(
            str(video),
            ["car"],
            json_path=str(json_out),
            chunk_duration=1,
            overlap_duration=1,
            write_video=False,
        )

        # No duplicate global frame indices across overlap regions
        indices = [f["frame_index"] for f in merged]
        assert len(indices) == len(set(indices))
        assert stats.output_path == ""

        # Track IDs grow linearly: 4 chunks x 2 tracks = IDs 0..7 (NOT 2^k explosion!)
        all_ids = sorted({d["track_id"] for f in merged for d in f["detections"]})
        assert all_ids == [0, 1, 2, 3, 4, 5, 6, 7]

    def test_predict_multi_fast_clips_x_to_w_and_y_to_h(self, monkeypatch):
        from visionbrain import sam3_inference as sam3

        # Image 200x100 (W > H); raw box has y2 = 1.5 -> must clip to H=100, NOT W=200!
        class FakeArray(np.ndarray):
            pass

        fake_mx = types.ModuleType("mlx.core")
        fake_mx.array = lambda x: np.asarray(x)
        fake_mx.stack = lambda arrs, axis=-1: np.stack(arrs, axis=axis)
        fake_mx.eval = lambda *a: None
        fake_mlx = types.ModuleType("mlx")
        fake_mlx.core = fake_mx

        class FakeDetRes:
            def __init__(self, boxes, masks, scores, labels=None):
                self.boxes = boxes
                self.masks = masks
                self.scores = scores
                self.labels = labels

        fake_sam3_gen = types.ModuleType("mlx_vlm.models.sam3.generate")
        fake_sam3_gen.DetectionResult = FakeDetRes
        fake_sam3_gen._sigmoid = lambda x: 1.0 / (1.0 + np.exp(-x))
        fake_sam3_gen._resize_masks = lambda m, hw: m
        fake_sam3_gen.nms = lambda r: r

        for name, mod in [
            ("mlx", fake_mlx),
            ("mlx.core", fake_mx),
            ("mlx_vlm", types.ModuleType("mlx_vlm")),
            ("mlx_vlm.models", types.ModuleType("mlx_vlm.models")),
            ("mlx_vlm.models.sam3", types.ModuleType("mlx_vlm.models.sam3")),
            ("mlx_vlm.models.sam3.generate", fake_sam3_gen),
        ]:
            monkeypatch.setitem(sys.modules, name, mod)

        class FakeDet:
            def vision_encoder(self, *a, **k):
                return ([np.zeros((1, 2, 2, 4), dtype=np.float32)],)

            def _pos_enc(self, feat):
                return np.zeros_like(feat)

            def detr_encoder(self, *a, **k):
                return np.zeros((1, 4, 4), dtype=np.float32)

            def detr_decoder(self, **k):
                # cx=0.5, cy=1.0, w=0.5, h=1.0 -> xyxy=[0.25, 0.5, 0.75, 1.5]
                ref = np.array([[[[0.5, 1.0, 0.5, 1.0]]]], dtype=np.float32)
                pres = np.array([[[5.0]]], dtype=np.float32)
                return np.zeros((1, 1, 1, 4), dtype=np.float32), ref, pres

            def dot_product_scoring(self, *a, **k):
                return np.array([[[[5.0]]]], dtype=np.float32)

        predictor = types.SimpleNamespace(
            score_threshold=0.1,
            processor=types.SimpleNamespace(
                preprocess_image=lambda img: {"pixel_values": np.zeros((1, 3, 16, 16))}
            ),
            model=types.SimpleNamespace(detector_model=FakeDet()),
            _get_input_embeddings=lambda prompt: (np.zeros((1, 1, 4)), np.ones((1, 1))),
        )
        img = Image.new("RGB", (200, 100))
        res = sam3.predict_multi_fast(predictor, img, ["car"], 0.1, with_masks=False)
        assert res.masks is None
        assert res.boxes[0][3] == pytest.approx(100.0)  # clipped to H=100, not W=200!
        assert res.boxes[0][2] == pytest.approx(150.0)


# ──────────────────────────────────────────────────────────────────────────────
# 4. Falcon Perception, Frame Selector, Viz, Agent Tools
# ──────────────────────────────────────────────────────────────────────────────


class TestFPFrameSelectorViz:
    def test_fp_default_token_cap_160_and_single_rle_decode(self, monkeypatch):
        from visionbrain import agent_tools, fp_inference

        assert inspect.signature(fp_inference.segment).parameters["max_new_tokens"].default == 160
        assert inspect.signature(fp_inference.detect).parameters["max_new_tokens"].default == 160
        assert inspect.signature(agent_tools.run_ground_expression).parameters["max_new_tokens"].default == 160

        arr = np.zeros((50, 50), dtype=np.uint8)
        arr[10:30, 10:30] = 1
        rle = mask_utils.encode(np.asfortranarray(arr))
        rle["counts"] = rle["counts"].decode("utf-8")

        decode_calls = {"n": 0}
        orig_decode = mask_utils.decode

        def counting_decode(*args, **kwargs):
            decode_calls["n"] += 1
            return orig_decode(*args, **kwargs)

        monkeypatch.setattr(mask_utils, "decode", counting_decode)
        aux = types.SimpleNamespace(masks_rle=[rle])
        masks = fp_inference._postprocess_masks(aux, orig_w=100, orig_h=100)
        assert len(masks) == 1
        # Must decode ONCE (resize + metadata on the same array), NOT twice!
        assert decode_calls["n"] == 1
        assert masks[0].area_fraction == pytest.approx(0.16, abs=0.01)

    def test_viz_render_som_no_double_scaling_and_dead_renderers_removed(self):
        from visionbrain import viz
        from visionbrain.fp_inference import MaskResult

        assert not hasattr(viz, "render_supervision")
        assert not hasattr(viz, "render_supervision_to_pil")
        assert not hasattr(viz, "render_zone_overlay")

        # 2400x1200 black image scaled to max_size=1200 -> output is 1200x600 (scale=0.5).
        # Object centered at normalized (0.5, 0.5) must place label at (600, 300), NOT (300, 150)!
        img = Image.new("RGB", (2400, 1200), (0, 0, 0))
        empty = np.zeros((60, 120), dtype=np.uint8)
        rle = mask_utils.encode(np.asfortranarray(empty))
        rle["counts"] = rle["counts"].decode("utf-8")
        mask = MaskResult(
            mask_id=1, centroid_x=0.5, centroid_y=0.5,
            bbox_x1=0.4, bbox_y1=0.4, bbox_x2=0.6, bbox_y2=0.6,
            area_fraction=0.04, image_region="center", rle=rle,
        )
        out = viz.render_som(img, [mask], max_size=1200)
        assert out.size == (1200, 600)
        arr = np.array(out)
        # Circle radius=14 around (600, 300) has bright red/white pixels
        assert arr[286:315, 586:615].max() > 150
        # Double-scaled buggy location (300, 150) remains black!
        assert arr[140:160, 290:310].max() == 0

    def test_frame_selector_injectable_detect_and_dedup(self, tmp_path):
        from visionbrain.frame_selector import score_frames

        # 6 identical static frames -> dedup_threshold skips 5 redundant detector calls!
        frames = [np.full((64, 64, 3), 100, dtype=np.uint8) for _ in range(30)]
        clip = tmp_path / "static.avi"
        _make_video(clip, frames, fps=10.0)

        calls = {"n": 0}

        def fake_detect(pil_img, query):
            calls["n"] += 1
            return [{"label": "truck"}]

        # Injectable detect_fn works even without Falcon weights!
        res = score_frames(
            str(clip),
            "truck",
            sample_every_n_seconds=0.5,
            dedup_threshold=0.02,
            detect_fn=fake_detect,
        )
        assert res.frames_scored == 6
        assert calls["n"] == 1
        assert res.is_relevant is True


# ──────────────────────────────────────────────────────────────────────────────
# 5. Gemma TTL Cache, Zones, VLM Registry Isolation, Live Engine Q16, CLI, Pyproject
# ──────────────────────────────────────────────────────────────────────────────


class TestGemmaZonesVlmLiveCli:
    def test_gemma_ttl_cache_and_invalidation(self, tmp_path, monkeypatch):
        from visionbrain import gemma_inference as gi

        gi.invalidate_backend_cache()
        monkeypatch.setattr(gi, "custom_backend_configured", lambda: False)
        monkeypatch.setattr(gi.loader, "gemma4_record", lambda: types.SimpleNamespace(is_cached=False))

        probe_calls = {"n": 0}

        def fail_urlopen(req, timeout=None):
            probe_calls["n"] += 1
            raise OSError("offline")

        monkeypatch.setattr(gi.urllib.request, "urlopen", fail_urlopen)

        assert gi.available_backend() is None
        first_probes = probe_calls["n"]
        assert first_probes == 2  # Ollama + Remote probed once

        # Repeated calls within 15s TTL hit cache (zero network probes!)
        for _ in range(5):
            assert gi.available_backend() is None
        assert probe_calls["n"] == first_probes

        # save_vlm_settings() clears the cache
        gi.save_vlm_settings(path=tmp_path / "settings.json")
        assert gi.available_backend() is None
        assert probe_calls["n"] == first_probes + 2

        # Env override VB_REMOTE_GEMMA_URL respected
        monkeypatch.setenv("VB_REMOTE_GEMMA_URL", "http://10.0.0.5:9090/")
        assert gi._remote_base_url() == "http://10.0.0.5:9090"

    def test_pure_python_line_zone_counter_no_supervision(self):
        from visionbrain import zones

        assert not hasattr(zones, "horizontal_line_zone")
        assert not hasattr(zones, "PolygonZoneCounter")
        assert not hasattr(zones, "ZoneManager")

        line = zones.LineZoneCounter(start=(0, 100), end=(200, 100))
        # Track 1 crosses top -> bottom (in); Track 2 crosses bottom -> top (out)
        # Track 3 moves parallel without crossing.
        r1 = line.update([
            {"track_id": 1, "box": [40, 40, 60, 60]},   # center (50, 50)
            {"track_id": 2, "box": [90, 140, 110, 160]},  # center (100, 150)
            {"track_id": 3, "box": [10, 40, 30, 60]},   # center (20, 50)
        ])
        assert r1 == {"in": 0, "out": 0, "crossed_in": [], "crossed_out": []}

        # Intermediate frame where track 1 sits right ON the line (y=100)
        r_mid = line.update([{"track_id": 1, "box": [40, 90, 60, 110]}])
        assert r_mid["in"] == 0

        # Track 1 finishes crossing; Track 2 crosses opposite way via sv.Detections-like duck type
        r2 = line.update(types.SimpleNamespace(
            xyxy=[[40, 140, 60, 160], [90, 40, 110, 60], [150, 40, 170, 60]],
            tracker_id=[1, 2, 3],
        ))
        assert r2["in"] == 1 and r2["out"] == 1
        assert r2["crossed_in"] == [1]
        assert r2["crossed_out"] == [2]

        # Already-triggered track does not re-fire until reset()
        r3 = line.update([{"track_id": 1, "box": [40, 40, 60, 60]}])
        assert r3["in"] == 1 and r3["out"] == 1
        line.reset()
        assert line.in_count == 0 and line.out_count == 0

    def test_vlm_registry_model_key_does_not_mutate_global_wanted(self, monkeypatch):
        from visionbrain import vlm_registry as vlmr

        vlmr.set_model("gemma")
        assert vlmr.current_key() == "gemma"

        seen_targets: list[str] = []

        def fake_generate(user_text, image, max_tokens, *, model_key=None):
            seen_targets.append(vlmr._resolve_model_id(model_key))
            return "YES"

        monkeypatch.setattr(vlmr, "_generate", fake_generate)

        ans = vlmr.ask("condition?", image=object(), model_key="lfm")
        assert ans == "YES"
        assert seen_targets == [vlmr.MODELS["lfm"]]
        # Global selection stayed untouched!
        assert vlmr.current_key() == "gemma"

        rep = vlmr.generate_report("1x car", image=object(), model_key="lfm3b")
        assert rep == "YES"
        assert seen_targets[-1] == vlmr.MODELS["lfm3b"]
        assert vlmr.current_key() == "gemma"

        with pytest.raises(ValueError):
            vlmr.ask("x", image=object(), model_key="bogus")

    def test_live_tracking_passes_bbox_xyxy_to_mask_to_polygon(self, monkeypatch):
        from visionbrain import live_tracking as lt

        captured_bbox = []

        def spy_poly(mask, width, height, *, bbox_xyxy=None):
            captured_bbox.append(bbox_xyxy)
            return [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]]

        mask = np.zeros((200, 200), dtype=np.uint8)
        mask[20:80, 30:90] = 1
        fake_res = types.SimpleNamespace(
            scores=[0.9], boxes=[[30.0, 20.0, 90.0, 80.0]],
            labels=["boat"], track_ids=[1], masks=[mask],
        )
        monkeypatch.setattr(lt, "_ensure_loaded", lambda *a: (None, None, None))
        tracker = lt.LiveSamTracker(
            backbone_fn=lambda m, p: object(),
            detect_fn=lambda *a, **k: fake_res,
            preprocess_fn=lambda p, i: "px",
            tracker=types.SimpleNamespace(update=lambda r: r),
            mask_to_polygon=spy_poly,
        )
        items = tracker.step("img", ["boat"], "segment", 200, 200, 1, 1000)
        assert captured_bbox == [[30.0, 20.0, 90.0, 80.0]]
        assert "polygon" in items[0]

    def test_live_engine_polygon_q16_negotiation_and_dual_viewers(self):
        from visionbrain import live_engine as le
        from visionbrain.detection_core import polygon_to_q16

        # validate_control parses hello capabilities
        action, payload = le.validate_control({
            "type": "hello",
            "capabilities": ["tracking.v1", "geometry.polygon_q16.v1"],
        })
        assert action == "hello"
        assert "geometry.polygon_q16.v1" in payload["capabilities"]

        # Two viewers: one legacy (float polygon), one q16-capable
        class FakeWS:
            def __init__(self) -> None:
                self.sent: list[dict] = []

            async def send_bytes(self, data) -> None:
                pass

            async def send_text(self, text: str) -> None:
                self.sent.append(json.loads(text))

        poly = [[0.1, 0.2], [0.4, 0.2], [0.4, 0.6], [0.1, 0.6]]
        item = le.make_item([10, 20, 40, 60], 100, 100, "car", 0.9, 1, "east", polygon=poly)

        async def run_dual():
            loop = asyncio.get_running_loop()
            sink_legacy = le._ClientSink(loop)
            sink_q16 = le._ClientSink(loop)
            sink_q16.prefer_q16 = True
            worker = le._EngineWorker(
                {"source": "webcam", "camera": 0, "prompts": ["car"]},
                {sink_legacy, sink_q16},
            )
            ws_legacy, ws_q16 = FakeWS(), FakeWS()
            t1 = asyncio.create_task(le._sender(ws_legacy, sink_legacy))
            t2 = asyncio.create_task(le._sender(ws_q16, sink_q16))
            worker.push_detections([item])
            await asyncio.sleep(0.05)
            t1.cancel()
            t2.cancel()
            for t in (t1, t2):
                try:
                    await t
                except asyncio.CancelledError:
                    pass
            return ws_legacy.sent[0], ws_q16.sent[0]

        legacy_msg, q16_msg = asyncio.run(run_dual())
        assert legacy_msg["items"][0]["polygon"] == poly
        assert "polygon_q16" not in legacy_msg["items"][0]
        assert q16_msg["items"][0]["polygon_q16"] == polygon_to_q16(poly)
        assert "polygon" not in q16_msg["items"][0]

    def test_cli_analyze_wires_flags_and_pyproject_drops_pycocoa(self, tmp_path, monkeypatch, capsys):
        from visionbrain import cli, gemma_inference, loader, sam3_inference

        pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
        assert "pycocoa" not in pyproject
        assert "httpx2" in pyproject

        video = tmp_path / "v.avi"
        _make_video(video, [np.full((48, 64, 3), 80, dtype=np.uint8) for _ in range(5)], fps=10.0)
        custom_stills = tmp_path / "my_stills"

        captured: dict = {}

        def fake_track(video_path, prompts, **kwargs):
            captured["prompts"] = prompts
            captured["write_video"] = kwargs.get("write_video")
            return sam3_inference.VideoTrackStats(5, 1, 10.0, 0, ""), []

        def fake_review(video_path, frame_data, **kwargs):
            captured["still_dir"] = kwargs.get("still_dir")
            return {"still_dir": kwargs.get("still_dir")}

        monkeypatch.setattr(sam3_inference, "sam31_available", lambda: True)
        monkeypatch.setattr(sam3_inference, "track_video_with_json", fake_track)
        monkeypatch.setattr(sam3_inference, "render_review_outputs", fake_review)
        monkeypatch.setattr(gemma_inference, "available_backend", lambda **k: None)
        monkeypatch.setattr(gemma_inference, "gemma_available", lambda: False)

        args = argparse.Namespace(
            video=str(video),
            query="inspect roof",
            prompts=["solar panel", "vent"],
            output=None,
            include_video=False,
            json_output=str(tmp_path / "out.json"),
            report_output=str(tmp_path / "out.txt"),
            review_reel_output=None,
            hold_seconds=2.0,
            still_dir=str(custom_stills),
            threshold=0.15,
            every=2,
            backbone_every=1,
            resolution=504,
            opacity=0.6,
            report=False,
            report_type="field",
            question=None,
            max_tokens=200,
            falcon_refine=False,
            no_crosscheck=True,
            lfm_ground=False,
            fast=False,
            fast_output=None,
            adaptive=False,
            motion_threshold=0.03,
            propagate=0,
            relevance_filter=False,
            chunk_duration=0,
            chunk_overlap=3,
        )
        cli.cmd_analyze(args)
        out = capsys.readouterr().out
        assert captured["prompts"] == ["solar panel", "vent"]
        assert captured["write_video"] is False
        assert captured["still_dir"] == str(custom_stills)
        assert out.count("=== VisionBrain Pipeline ===") == 1


# ──────────────────────────────────────────────────────────────────────────────
# 6. Standalone Zero-Conflict Apache-2.0 RF-DETR Compat (rfdetr_compat.py)
# ──────────────────────────────────────────────────────────────────────────────


class TestRFDETRCompat:
    """Verify standalone RF-DETR config, weight sanitize, preprocessing, and
    checkpoint inspection work identically across mlx-vlm==0.4.4, mlx-vlm==0.6.3,
    and minimal CI environments with zero mlx_vlm or AGPL dependencies."""

    def test_rfdetr_compat_has_zero_mlx_or_agpl_imports(self, tmp_path):
        """WHY: Production M2 pins mlx-vlm==0.6.3 for SAM 3.1/Gemma 4 while
        rfdetr_compat must remain importable AND executable in minimal CI
        without pulling mlx, mlx_vlm, or ultralytics into sys.modules."""
        import ast
        import subprocess

        src = Path(__file__).resolve().parents[1] / "src" / "visionbrain" / "rfdetr_compat.py"
        text = src.read_text(encoding="utf-8")
        tree = ast.parse(text)
        imported_roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_roots.add(node.module.split(".")[0])
        assert imported_roots.isdisjoint({"mlx", "mlx_vlm", "ultralytics"})
        assert "import mlx_vlm" not in text
        assert "from mlx_vlm" not in text

        # Runtime subprocess proof: importing and running inspect_checkpoint_dir()
        # + mlx_vlm_rfdetr_available() MUST NOT load mlx or mlx_vlm into sys.modules!
        src_root = str(Path(__file__).resolve().parents[1] / "src")
        probe = (
            "import sys, visionbrain.rfdetr_compat as rc; "
            "rc.mlx_vlm_rfdetr_available(); "
            f"rc.inspect_checkpoint_dir({str(tmp_path)!r}); "
            "leaked = [m for m in sys.modules if m == 'mlx' or m.startswith('mlx.') or m == 'mlx_vlm' or m.startswith('mlx_vlm.')]; "
            "assert not leaked, f'leaked modules: {leaked}'"
        )
        res = subprocess.run(
            [sys.executable, "-c", probe],
            env={"PYTHONPATH": src_root},
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"subprocess failed: {res.stderr}"

    @pytest.mark.parametrize(
        "variant,expected_res,expected_enc,expected_dec,expected_seg,expected_blocks",
        [
            ("rfdetr-small", 512, "dinov2_windowed_small", 3, False, 4),
            ("rfdetr-base", 560, "dinov2_windowed_small", 3, False, 4),
            ("rfdetr-large", 704, "dinov2_windowed_base", 6, False, 4),
            ("rfdetr-seg-small", 384, "dinov2_windowed_small", 4, True, 4),
            ("rfdetr-seg-large", 504, "dinov2_windowed_small", 5, True, 5),
        ],
    )
    def test_model_config_all_five_apache2_variants_and_dir_roundtrip(
        self,
        tmp_path,
        variant,
        expected_res,
        expected_enc,
        expected_dec,
        expected_seg,
        expected_blocks,
    ):
        """WHY: All 5 Apache-2.0 RF-DETR checkpoints must parse identically from
        config.json (including HF 1-indexed out_feature_indexes on seg models)
        without requiring mlx_vlm.models.rfdetr.config."""
        from visionbrain.rfdetr_compat import RFDETRModelConfig, validate_apache2_variant

        cfg = RFDETRModelConfig.for_variant(variant, num_classes=7)
        assert cfg.resolution == expected_res
        assert cfg.encoder == expected_enc
        assert cfg.dec_layers == expected_dec
        assert cfg.segmentation is expected_seg
        assert cfg.out_feature_indexes == [2, 5, 8, 11]
        assert cfg.transformer_num_classes == 8  # +1 background slot
        assert cfg.infer_variant() == variant
        if expected_seg:
            assert cfg.segmentation_config is not None
            assert cfg.segmentation_config.num_blocks == expected_blocks
        else:
            assert cfg.segmentation_config is None

        # Round-trip through config.json on disk via from_dir() preserves both
        # out_feature_indexes and window_block_indexes identically across all 5 variants
        d = tmp_path / variant
        d.mkdir()
        (d / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
        reloaded = RFDETRModelConfig.from_dir(d)
        assert reloaded.resolution == expected_res
        assert reloaded.segmentation is expected_seg
        assert reloaded.num_classes == 7
        assert reloaded.infer_variant() == variant
        assert reloaded.out_feature_indexes == cfg.out_feature_indexes
        assert reloaded.window_block_indexes == cfg.window_block_indexes
        roundtrip_dict = RFDETRModelConfig.from_dict(cfg.to_dict())
        assert roundtrip_dict.out_feature_indexes == cfg.out_feature_indexes
        assert roundtrip_dict.window_block_indexes == cfg.window_block_indexes

        # Hard zero-AGPL / zero-PML license enforcement
        with pytest.raises(ValueError, match="AGPL"):
            validate_apache2_variant("yolov8n")
        with pytest.raises(ValueError, match="PML"):
            validate_apache2_variant("rfdetr-seg-2xl")
        with pytest.raises(ValueError, match="PML"):
            validate_apache2_variant("rfdetr-plus")

    def test_sanitize_rfdetr_weights_exact_parity_with_mlx_vlm_and_idempotent(self):
        """WHY: Weight sanitization must match mlx_vlm Model.sanitize() bit-for-bit
        across all 8 rules AND never double-transpose Conv2d tensors when called twice."""
        from visionbrain.rfdetr_compat import sanitize_rfdetr_weights

        rng = np.random.default_rng(123)
        raw_pytorch: dict[str, np.ndarray] = {
            "model.backbone.0.encoder.encoder.embeddings.patch_embeddings.projection.weight": rng.standard_normal(
                (384, 3, 14, 14)
            ).astype(np.float32),
            "model.backbone.0.encoder.encoder.embeddings.mask_token": np.zeros((1, 1, 384), dtype=np.float32),
            "model.backbone.0.encoder.encoder.encoder.layer.0.attention.attention.query.weight": rng.standard_normal(
                (384, 384)
            ).astype(np.float32),
            "model.backbone.0.encoder.encoder.encoder.layer.0.attention.attention.key.weight": rng.standard_normal(
                (384, 384)
            ).astype(np.float32),
            "model.backbone.0.encoder.encoder.encoder.layer.0.attention.attention.value.weight": rng.standard_normal(
                (384, 384)
            ).astype(np.float32),
            "model.backbone.0.encoder.encoder.encoder.layer.0.attention.output.dense.weight": rng.standard_normal(
                (384, 384)
            ).astype(np.float32),
            "model.backbone.0.encoder.encoder.encoder.layer.0.layer_scale1.lambda1": np.ones((384,), dtype=np.float32),
            "model.backbone.0.encoder.encoder.encoder.layer.0.layer_scale2.lambda1": np.ones((384,), dtype=np.float32),
            "model.backbone.0.encoder.encoder.layernorm.weight": np.ones((384,), dtype=np.float32),
            "model.backbone.0.projector.stages.0.0.cv1.conv.weight": rng.standard_normal(
                (256, 1536, 1, 1)
            ).astype(np.float32),
            "model.backbone.0.projector.stages.0.0.m.0.cv1.conv.weight": rng.standard_normal(
                (128, 128, 3, 3)
            ).astype(np.float32),
            "model.transformer.decoder.layers.0.self_attn.in_proj_weight": rng.standard_normal(
                (768, 256)
            ).astype(np.float32),
            "model.transformer.decoder.layers.0.self_attn.in_proj_bias": rng.standard_normal(
                (768,)
            ).astype(np.float32),
            "model.segmentation_head.blocks.0.dwconv.weight": rng.standard_normal(
                (256, 1, 3, 3)
            ).astype(np.float32),
            "model.segmentation_head.spatial_features_proj.weight": rng.standard_normal(
                (256, 256, 1, 1)
            ).astype(np.float32),
            "model.backbone.0.projector.stages.0.0.ambiguous_conv.weight": rng.standard_normal(
                (256, 3, 3, 3)
            ).astype(np.float32),
            "model.class_embed.weight": rng.standard_normal((91, 256)).astype(np.float32),
        }

        sanitized = sanitize_rfdetr_weights(raw_pytorch)

        # mask_token stripped; fused QKV split into q/k/v; all Conv2d single-transposed OIHW -> OHWI
        assert all("mask_token" not in k for k in sanitized)
        assert sanitized["backbone.embeddings.patch_embeddings.projection.weight"].shape == (384, 14, 14, 3)
        assert sanitized["projector.stages.0.0.cv1.conv.weight"].shape == (256, 1, 1, 1536)
        assert sanitized["projector.stages.0.0.m.0.cv1.conv.weight"].shape == (128, 3, 3, 128)
        assert sanitized["segmentation_head.blocks.0.dwconv.weight"].shape == (256, 3, 3, 1)
        assert sanitized["segmentation_head.spatial_features_proj.weight"].shape == (256, 1, 1, 256)
        assert sanitized["projector.stages.0.0.ambiguous_conv.weight"].shape == (256, 3, 3, 3)
        assert sanitized["transformer.decoder.layers.0.self_attn.q_proj.weight"].shape == (256, 256)
        assert sanitized["transformer.decoder.layers.0.self_attn.k_proj.bias"].shape == (256,)
        assert sanitized["backbone.encoder.layers.0.layer_scale1"].shape == (384,)

        # Idempotent double-transpose guard (including ambiguous (256, 3, 3, 3) tensor!):
        # calling sanitize a second time MUST have max_diff == 0 across every key.
        sanitized_twice = sanitize_rfdetr_weights(sanitized)
        assert set(sanitized_twice.keys()) == set(sanitized.keys())
        for k in sanitized:
            assert sanitized_twice[k].shape == sanitized[k].shape
            assert float(np.max(np.abs(sanitized_twice[k] - sanitized[k]))) == 0.0

        # Explicit source_layout override also respected cleanly
        explicit_mlx = sanitize_rfdetr_weights(sanitized, source_layout="mlx_ohwi")
        assert np.array_equal(
            explicit_mlx["projector.stages.0.0.ambiguous_conv.weight"],
            sanitized["projector.stages.0.0.ambiguous_conv.weight"],
        )
        with pytest.raises(ValueError, match="source_layout"):
            sanitize_rfdetr_weights(sanitized, source_layout="bogus")

        # Exact parity with mlx_vlm.models.rfdetr.rfdetr.Model.sanitize() when installed
        try:
            import mlx.core as mx
            from mlx_vlm.models.rfdetr.rfdetr import Model as MlxRFDETRModel
        except Exception:
            MlxRFDETRModel = None
            mx = None

        if MlxRFDETRModel is not None and mx is not None:
            ref = MlxRFDETRModel.sanitize({k: mx.array(v) for k, v in raw_pytorch.items()})
            assert set(sanitized.keys()) == set(ref.keys())
            for k in ref:
                ref_np = np.array(ref[k])
                assert sanitized[k].shape == ref_np.shape
                assert np.allclose(sanitized[k], ref_np, atol=1e-6)

    def test_preprocess_rfdetr_image_and_preprocessor_parity(self, tmp_path):
        """WHY: ImageNet NHWC/NCHW preprocessing must match mlx_vlm's RFDETRProcessor
        bit-for-bit so standalone preprocessing and ONNX export stay calibrated."""
        from visionbrain.rfdetr_compat import (
            RFDETRImagePreprocessor,
            preprocess_rfdetr_image,
        )

        rng = np.random.default_rng(9)
        rgb = rng.integers(0, 256, size=(120, 180, 3), dtype=np.uint8)
        pil_img = Image.fromarray(rgb)
        bgr = rgb[..., ::-1].copy()

        nhwc = preprocess_rfdetr_image(pil_img, resolution=512)
        nchw = preprocess_rfdetr_image(pil_img, resolution=512, layout="NCHW")
        assert nhwc.shape == (1, 512, 512, 3) and nhwc.dtype == np.float32
        assert nchw.shape == (1, 3, 512, 512) and nchw.dtype == np.float32
        assert np.array_equal(nchw, nhwc.transpose(0, 3, 1, 2))

        (tmp_path / "config.json").write_text(json.dumps({"resolution": 384}), encoding="utf-8")
        (tmp_path / "preprocessor_config.json").write_text(
            json.dumps(
                {
                    "config": {
                        "image_mean": [0.485, 0.456, 0.406],
                        "image_std": [0.229, 0.224, 0.225],
                    },
                    "post_process_config": {"num_select": 100},
                }
            ),
            encoding="utf-8",
        )
        proc = RFDETRImagePreprocessor.from_dir(tmp_path)
        assert proc.resolution == 384 and proc.num_select == 100
        out_rgb = proc.preprocess_image(pil_img)
        out_bgr = proc.preprocess_bgr(bgr)
        assert out_rgb["original_size"] == (120, 180)
        assert np.array_equal(out_rgb["pixel_values"], out_bgr["pixel_values"])

        # Bit-exact parity with mlx_vlm's RFDETRProcessor when installed
        try:
            from mlx_vlm.models.rfdetr.processing_rfdetr import RFDETRProcessor
        except Exception:
            RFDETRProcessor = None

        if RFDETRProcessor is not None:
            ref_proc = RFDETRProcessor.from_pretrained(tmp_path)
            ref_out = ref_proc.preprocess_image(pil_img)
            assert ref_out["original_size"] == out_rgb["original_size"]
            assert np.array_equal(ref_out["pixel_values"], out_rgb["pixel_values"])

    def test_inspect_checkpoint_dir_and_backend_status_without_mlx_vlm(self, tmp_path, monkeypatch):
        """WHY: M2 runs mlx-vlm==0.6.3 (no rfdetr module) — checkpoint inspection
        and Apache-2.0 validation must still succeed and report standalone_compat."""
        import struct

        from visionbrain import rfdetr_inference as rfi
        from visionbrain.rfdetr_compat import RFDETRModelConfig, inspect_checkpoint_dir

        def _write_minimal_safetensors(dst: Path, shapes: dict[str, tuple[int, ...]]) -> None:
            header: dict[str, object] = {}
            payload = bytearray()
            offset = 0
            for name, shape in shapes.items():
                arr = np.zeros(shape, dtype=np.float32)
                raw = arr.tobytes()
                header[name] = {
                    "dtype": "F32",
                    "shape": list(shape),
                    "data_offsets": [offset, offset + len(raw)],
                }
                payload.extend(raw)
                offset += len(raw)
            header_bytes = json.dumps(header).encode("utf-8")
            dst.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload))

        ckpt = tmp_path / "rfdetr_small_ok"
        ckpt.mkdir()
        _write_minimal_safetensors(
            ckpt / "model.safetensors",
            {
                "model.backbone.0.projector.stages.0.0.cv1.conv.weight": (4, 8, 1, 1),
                "model.backbone.0.encoder.encoder.embeddings.patch_embeddings.projection.weight": (
                    8,
                    3,
                    14,
                    14,
                ),
            },
        )
        cfg = RFDETRModelConfig.for_variant("rfdetr-small", num_classes=2)
        (ckpt / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
        (ckpt / "preprocessor_config.json").write_text(
            json.dumps(
                {
                    "config": {
                        "image_mean": [0.485, 0.456, 0.406],
                        "image_std": [0.229, 0.224, 0.225],
                    }
                }
            ),
            encoding="utf-8",
        )
        (ckpt / "class_names.json").write_text(json.dumps(["person", "vehicle"]), encoding="utf-8")

        # Simulate mlx-vlm==0.6.3 where mlx_vlm.models.rfdetr.generate is absent
        monkeypatch.setitem(sys.modules, "mlx_vlm.models.rfdetr.generate", None)

        status = rfi.backend_status()
        assert status["mlx_vlm_inference"] is False
        assert status["standalone_compat"] is True
        assert status["active_backend"] == "standalone_compat"

        rep = rfi.inspect_checkpoint(ckpt)
        assert rep.valid is True
        assert rep.apache2_ready is True
        assert rep.variant == "rfdetr-small"
        assert rep.weight_layout == "pytorch_oihw"
        assert rep.tensor_count == 2
        assert rep.class_names == ["person", "vehicle"]
        assert rep.backend == "standalone_compat"
        assert rep.errors == []

        # load() gives an actionable RuntimeError instead of an opaque ImportError
        with pytest.raises(RuntimeError, match="rfdetr_compat"):
            rfi.load(str(ckpt))

        # Corrupt class_names.json (dict instead of flat list) -> invalid!
        (ckpt / "class_names.json").write_text(json.dumps({"0": "person"}), encoding="utf-8")
        bad_names = inspect_checkpoint_dir(ckpt)
        assert bad_names.valid is False
        assert bad_names.apache2_ready is False
        assert any("class_names.json" in e for e in bad_names.errors)

        # PML variant in config.json -> rejected by zero-AGPL / zero-PML guard!
        (ckpt / "class_names.json").write_text(json.dumps(["person"]), encoding="utf-8")
        pml_cfg = cfg.to_dict()
        pml_cfg["architecture"] = "rfdetr-seg-2xl"
        (ckpt / "config.json").write_text(json.dumps(pml_cfg), encoding="utf-8")
        bad_lic = inspect_checkpoint_dir(ckpt)
        assert bad_lic.valid is False
        assert bad_lic.apache2_ready is False
        assert any("PML" in e for e in bad_lic.errors)

        # Zero / negative / non-finite image_std rejected (prevents div-by-zero in preprocess)
        (ckpt / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
        (ckpt / "preprocessor_config.json").write_text(
            json.dumps({"config": {"image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.0, 0.225]}}),
            encoding="utf-8",
        )
        bad_std = inspect_checkpoint_dir(ckpt)
        assert bad_std.valid is False
        assert any("image_std" in e for e in bad_std.errors)

        # Truncated safetensors -> caught without raising unhandled exceptions
        (ckpt / "model.safetensors").write_bytes(b"short")
        corrupt = inspect_checkpoint_dir(ckpt)
        assert corrupt.valid is False
        assert any("model.safetensors" in e for e in corrupt.errors)

    def test_read_safetensors_header_rejects_bogus_dtype_overlap_and_truncated_header(self, tmp_path):
        """WHY: Strict safetensors spec validation prevents silently accepting
        corrupt/forged checkpoints with unknown dtypes, overlapping tensor byte
        spans, or truncated headers."""
        import struct

        from visionbrain.rfdetr_compat import read_safetensors_header

        # 1. Unknown dtype
        bogus = tmp_path / "bogus_dtype.safetensors"
        hdr = json.dumps({"w": {"dtype": "FLOAT99", "shape": [2, 2], "data_offsets": [0, 16]}}).encode()
        bogus.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 16)
        with pytest.raises(ValueError, match="unsupported dtype"):
            read_safetensors_header(bogus)

        # 2. Overlapping tensor byte intervals ([0, 16] and [8, 24])
        overlap = tmp_path / "overlap.safetensors"
        hdr = json.dumps(
            {
                "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
                "b": {"dtype": "F32", "shape": [4], "data_offsets": [8, 24]},
            }
        ).encode()
        overlap.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 24)
        with pytest.raises(ValueError, match="overlapping"):
            read_safetensors_header(overlap)

        # 3. Truncated header (header_len claims 200 bytes, file only has 20 header bytes)
        trunc = tmp_path / "trunc_hdr.safetensors"
        trunc.write_bytes(struct.pack("<Q", 200) + b'{"a": {"dtype": "F32')
        with pytest.raises(ValueError, match="exceeds file size|truncated"):
            read_safetensors_header(trunc)


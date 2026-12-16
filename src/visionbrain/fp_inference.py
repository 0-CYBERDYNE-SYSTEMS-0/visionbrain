"""Falcon Perception inference — MLX path (no torch required).

Wraps the Falcon-Perception MLX batch_inference pipeline read-only and hosts
canonical RLE/mask-metadata helpers shared with ``agent_tools`` and ``viz``.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from PIL import Image

from .loader import falcon_perception_record, fp_module_path

# Cap Falcon decodes by default to prevent the documented repetition loop.
DEFAULT_MAX_NEW_TOKENS = 160


@dataclass
class MaskResult:
    """A single segmentation mask with metadata."""
    mask_id: int
    centroid_x: float
    centroid_y: float
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float
    area_fraction: float
    image_region: str
    rle: dict

    def to_dict(self) -> dict:
        return {
            "id": self.mask_id,
            "centroid_norm": {"x": self.centroid_x, "y": self.centroid_y},
            "bbox_norm": {
                "x1": self.bbox_x1, "y1": self.bbox_y1,
                "x2": self.bbox_x2, "y2": self.bbox_y2,
            },
            "area_fraction": self.area_fraction,
            "image_region": self.image_region,
        }


@dataclass
class DetectionResult:
    """A single bounding box detection."""
    label: str
    score: float
    cx: float
    cy: float
    h: float
    w: float

    def to_dict(self) -> dict:
        return {
            "label": self.label, "score": self.score,
            "cx": self.cx, "cy": self.cy, "h": self.h, "w": self.w,
        }


@dataclass
class InferenceStats:
    """Timing and throughput statistics for a single inference run."""
    preprocess_ms: float
    generation_ms: float
    total_ms: float
    prefill_tokens: int
    decoded_tokens: int
    tokens_per_sec: float
    n_masks: int
    n_detections: int


# ── Canonical RLE & mask metadata helpers (shared with agent_tools and viz) ──

def _to_bytes_rle(rle: dict) -> dict:
    out = rle.copy()
    if isinstance(out.get("counts"), str):
        out["counts"] = out["counts"].encode("utf-8")
    return out


def _resize_rle_with_binary(rle: dict, target_h: int, target_w: int) -> tuple[dict, np.ndarray]:
    """Decode *rle* ONCE, resize to ``(target_h, target_w)`` if needed, return ``(rle, binary)``."""
    from pycocotools import mask as mask_utils

    cur_h, cur_w = rle["size"]
    binary = mask_utils.decode(_to_bytes_rle(rle))
    if cur_h == target_h and cur_w == target_w:
        return rle, binary
    resized = np.asfortranarray(
        np.array(Image.fromarray(binary).resize((target_w, target_h), Image.NEAREST)).astype(np.uint8)
    )
    new_rle = mask_utils.encode(resized)
    if isinstance(new_rle.get("counts"), bytes):
        new_rle["counts"] = new_rle["counts"].decode("utf-8")
    return new_rle, resized


def _resize_rle(rle: dict, target_h: int, target_w: int) -> dict:
    cur_h, cur_w = rle["size"]
    return rle if (cur_h == target_h and cur_w == target_w) else _resize_rle_with_binary(rle, target_h, target_w)[0]


def _image_region(cx_norm: float, cy_norm: float) -> str:
    h = "left" if cx_norm < 0.33 else ("center" if cx_norm < 0.67 else "right")
    v = "top" if cy_norm < 0.33 else ("middle" if cy_norm < 0.67 else "bottom")
    if v == "middle":
        return "center" if h == "center" else h
    return f"{v}-{h}"


def _compute_mask_metadata(rle: dict, img_w: int, img_h: int, mask_id: int) -> Optional[dict]:
    """Decode *rle* once (resizing if needed) and compute spatial metadata."""
    rle_orig, binary = _resize_rle_with_binary(rle, img_h, img_w)
    if binary is None or binary.size == 0:
        return None
    row_idx = np.flatnonzero(binary.any(axis=1))
    col_idx = np.flatnonzero(binary.any(axis=0)) if row_idx.size else np.empty(0, dtype=np.intp)
    if row_idx.size == 0 or col_idx.size == 0:
        return None

    rmin, rmax = int(row_idx[0]), int(row_idx[-1])
    cmin, cmax = int(col_idx[0]), int(col_idx[-1])
    area = int(binary[rmin : rmax + 1, cmin : cmax + 1].sum())
    cx = round((cmin + cmax + 1) / 2.0 / img_w, 4)
    cy = round((rmin + rmax + 1) / 2.0 / img_h, 4)
    return {
        "id": mask_id,
        "area_fraction": round(area / (img_h * img_w), 4),
        "centroid_norm": {"x": cx, "y": cy},
        "bbox_norm": {
            "x1": round(cmin / img_w, 4), "y1": round(rmin / img_h, 4),
            "x2": round((cmax + 1) / img_w, 4), "y2": round((rmax + 1) / img_h, 4),
        },
        "image_region": _image_region(cx, cy),
        "rle": rle_orig,
    }


# ── Core inference ───────────────────────────────────────────────────────────

_model_cache: dict = {}


def _ensure_falcon_path() -> None:
    falcon_root = str(fp_module_path().parent)
    if falcon_root not in sys.path:
        sys.path.insert(0, falcon_root)


def _selected_model_id(default_id: str) -> str:
    """Falcon checkpoint selection: VB_FALCON_MODEL overrides, else default."""
    return os.environ.get("VB_FALCON_MODEL", "").strip() or default_id


def _ensure_model() -> tuple:
    """Load Falcon Perception model + tokenizer once, cache in process memory."""
    if "model" not in _model_cache:
        rec = falcon_perception_record()
        if not rec.can_load:
            raise RuntimeError(
                f"Falcon Perception cannot load: {rec.note}\nCache: {rec.cache_dir} ({rec.disk_gb} GB)"
            )
        _ensure_falcon_path()
        from falcon_perception import PERCEPTION_MODEL_ID, load_and_prepare_model
        from falcon_perception.mlx.batch_inference import BatchInferenceEngine

        model_id = _selected_model_id(PERCEPTION_MODEL_ID)
        print(f"Loading Falcon Perception ({model_id})...")
        t0 = time.perf_counter()
        model, tokenizer, model_args = load_and_prepare_model(
            hf_model_id=model_id, dtype="float16", backend="mlx",
        )
        engine = BatchInferenceEngine(model, tokenizer)
        print(f"  Loaded in {time.perf_counter() - t0:.2f}s")
        _model_cache.update(model=model, tokenizer=tokenizer, model_args=model_args, engine=engine)
    return _model_cache["engine"], _model_cache["tokenizer"], _model_cache["model_args"]


def _postprocess_masks(
    aux_outputs: Any, orig_w: int, orig_h: int, min_dim: int = 256, max_dim: int = 1024,
) -> list[MaskResult]:
    """Convert raw aux_outputs from BatchInferenceEngine to MaskResult list (single RLE decode)."""
    masks_rle = list(aux_outputs.masks_rle) if getattr(aux_outputs, "masks_rle", None) else []
    results: list[MaskResult] = []
    assigned_id = 1
    for raw_rle in masks_rle:
        if not isinstance(raw_rle, dict) or "counts" not in raw_rle:
            continue
        meta = _compute_mask_metadata(raw_rle, orig_w, orig_h, mask_id=assigned_id)
        if meta is None:
            continue
        bbox = meta["bbox_norm"]
        results.append(MaskResult(
            mask_id=assigned_id,
            centroid_x=meta["centroid_norm"]["x"], centroid_y=meta["centroid_norm"]["y"],
            bbox_x1=bbox["x1"], bbox_y1=bbox["y1"], bbox_x2=bbox["x2"], bbox_y2=bbox["y2"],
            area_fraction=meta["area_fraction"], image_region=meta["image_region"], rle=meta["rle"],
        ))
        assigned_id += 1
    return results


def _postprocess_detections(aux_outputs: Any) -> list[DetectionResult]:
    """Extract bounding-box detections from aux_outputs."""
    bboxes, cur = [], {}
    for entry in (getattr(aux_outputs, "bboxes_raw", None) or ()):
        if isinstance(entry, dict):
            cur.update(entry)
            if all(k in cur for k in ("x", "y", "h", "w")):
                bboxes.append(dict(cur))
                cur = {}
    raw_scores = list(getattr(aux_outputs, "scores", None) or getattr(aux_outputs, "logits", None) or ())
    return [
        DetectionResult(
            label="detection",
            score=float(raw_scores[i] if i < len(raw_scores) else 1.0),
            cx=float(b["x"]), cy=float(b["y"]), h=float(b["h"]), w=float(b["w"]),
        )
        for i, b in enumerate(bboxes)
    ]


def _run_task(
    image: Image.Image, text: str, task: str, *,
    max_new_tokens: int, min_dimension: int, max_dimension: int,
) -> tuple[Any, int, int, Any, list[int], dict[str, Any]]:
    """Shared Falcon Perception preprocess -> MLX generate -> token-stats runner."""
    _ensure_falcon_path()
    from falcon_perception import build_prompt_for_task
    from falcon_perception.mlx.batch_inference import process_batch_and_generate

    engine, tokenizer, model_args = _ensure_model()
    pil_img = image.convert("RGB")
    orig_w, orig_h = pil_img.size
    prompt = build_prompt_for_task(text, task)

    t1 = time.perf_counter()
    batch = process_batch_and_generate(
        tokenizer, [(pil_img, prompt)],
        max_length=model_args.max_seq_len, min_dimension=min_dimension, max_dimension=max_dimension,
    )
    preprocess_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    output_tokens, aux_outputs = engine.generate(
        tokens=batch["tokens"], pos_t=batch["pos_t"], pos_hw=batch["pos_hw"],
        pixel_values=batch["pixel_values"], pixel_mask=batch["pixel_mask"],
        max_new_tokens=max_new_tokens, temperature=0.0, task=task,
    )
    generation_ms = (time.perf_counter() - t2) * 1000.0

    eos_toks = np.array(output_tokens[0]).flatten()
    prefill_n = int(batch["tokens"].shape[1])
    dec_toks = eos_toks[prefill_n:]
    eos_pos = np.where((dec_toks == tokenizer.eos_token_id) | (dec_toks == tokenizer.pad_token_id))[0]
    n_dec = int(eos_pos[0] + 1) if len(eos_pos) > 0 else len(dec_toks)
    tok_s = n_dec / (generation_ms / 1000.0) if generation_ms > 0 else 0.0
    timing = {
        "preprocess_ms": round(preprocess_ms, 1),
        "generation_ms": round(generation_ms, 1),
        "total_ms": round(preprocess_ms + generation_ms, 1),
        "prefill_tokens": prefill_n, "decoded_tokens": n_dec, "tokens_per_sec": round(tok_s, 1),
    }
    return aux_outputs[0], orig_w, orig_h, tokenizer, dec_toks[:n_dec].tolist(), timing


# ── Public API ───────────────────────────────────────────────────────────────

def segment(
    image: Image.Image, expression: str, *,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, min_dimension: int = 256, max_dimension: int = 1024,
) -> tuple[list[MaskResult], InferenceStats]:
    """Segment objects in *image* matching *expression*."""
    aux, orig_w, orig_h, _tok, _ids, timing = _run_task(
        image, expression, "segmentation",
        max_new_tokens=max_new_tokens, min_dimension=min_dimension, max_dimension=max_dimension,
    )
    masks = _postprocess_masks(aux, orig_w, orig_h, min_dimension, max_dimension)
    return masks, InferenceStats(**timing, n_masks=len(masks), n_detections=0)


def detect(
    image: Image.Image, expression: str, *,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, min_dimension: int = 256, max_dimension: int = 1024,
) -> tuple[list[DetectionResult], InferenceStats]:
    """Detect bounding boxes for objects matching *expression* (no mask overhead)."""
    aux, _w, _h, _tok, _ids, timing = _run_task(
        image, expression, "detection",
        max_new_tokens=max_new_tokens, min_dimension=min_dimension, max_dimension=max_dimension,
    )
    labeled = [
        DetectionResult(label=expression, score=d.score, cx=d.cx, cy=d.cy, h=d.h, w=d.w)
        for d in _postprocess_detections(aux)
    ]
    return labeled, InferenceStats(**timing, n_masks=0, n_detections=len(labeled))


def ocr(
    image: Image.Image, question: str = "read all text in the image", *,
    max_new_tokens: int = 500, min_dimension: int = 256, max_dimension: int = 1024,
) -> tuple[list[DetectionResult], str, InferenceStats]:
    """Read text from an image (signage, labels, markings)."""
    aux, _w, _h, tokenizer, text_tokens, timing = _run_task(
        image, question, "ocr",
        max_new_tokens=max_new_tokens, min_dimension=min_dimension, max_dimension=max_dimension,
    )
    extracted = tokenizer.decode(text_tokens, skip_special_tokens=False).strip()
    detections = _postprocess_detections(aux)
    return detections, extracted, InferenceStats(**timing, n_masks=0, n_detections=len(detections))

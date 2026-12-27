"""Canonical Apache-2.0 RF-DETR (MLX) detector & Tiered Detector Cascade.

Two layers in one zero-AGPL, CI-importable module (zero MLX imports at module
import time):

1. **RF-DETR MLX adapter** — loads an MLX RF-DETR checkpoint directory
   (``model.safetensors`` + ``config.json`` + ``preprocessor_config.json``,
   optional ``class_names.json``) through ``mlx_vlm.models.rfdetr`` and
   converts its 300-query output via vectorized NumPy postprocessing into
   normalized protocol items (``source == "detr"``). Includes a ``<1 ms``
   48x48 dark-frame guard (:func:`is_blank`) so covered-lens / lights-out
   frames emit zero phantom detections.
2. **TieredDetectorCascade** — pure-Python 3-tier routing over injectable
   detector callables:
   - Tier 0: blank-frame guard + 64x36 uint8 motion gate (static-scene cache
     reuse + scene-cut detection).
   - Tier 1: fast closed-vocab RF-DETR (~33 ms on Apple Silicon) for prompts
     covered by the closed vocabulary.
   - Tier 2: open-vocab SAM 3.1 / Falcon escalation on novel prompts, scene
     cuts, segmentation masks, or periodic verification cadence.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

from .detection_core import labels_compatible
from .rfdetr_compat import (
    APACHE_2_VARIANTS,
    CheckpointInspection,
    RFDETRImagePreprocessor,
    RFDETRModelConfig,
    inspect_checkpoint_dir,
    mlx_vlm_rfdetr_available,
    preprocess_rfdetr_image,
    sanitize_rfdetr_weights,
)

inspect_checkpoint = inspect_checkpoint_dir

log = logging.getLogger("visionbrain.rfdetr_inference")

# Slots a fine-tuned checkpoint may carry that are not real classes.
IGNORED_LABELS = frozenset({"", "unused", "background", "n/a"})
MAX_ITEMS = 32  # protocol cap; keep the highest-scoring boxes

BLANK_MEAN_MAX = 8.0   # 0-255 luma; a covered lens / lights-out frame is ~3
BLANK_P99_MAX = 24.0   # a real night scene has bright points well above this

# Standard 80 COCO closed-vocabulary class names (Apache-2.0 / public dataset labels).
COCO_CLASSES = frozenset({
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
})

_VOCAB_ALIASES = {
    "people": "person",
    "pedestrian": "person",
    "pedestrians": "person",
    "cars": "car",
    "trucks": "truck",
    "buses": "bus",
    "bicycles": "bicycle",
    "bike": "bicycle",
    "bikes": "bicycle",
    "boats": "boat",
    "birds": "bird",
    "cows": "cow",
    "dogs": "dog",
    "cats": "cat",
    "horses": "horse",
    "planes": "airplane",
    "plane": "airplane",
    "trains": "train",
    "motorcycles": "motorcycle",
}

_lock = threading.Lock()
_predictors: dict[str, Any] = {}


def available() -> bool:
    """True when this interpreter's mlx_vlm ships the RF-DETR live inference model."""
    return mlx_vlm_rfdetr_available()


def compat_available() -> bool:
    """True when standalone Apache-2.0 config/inspect/preprocess/sanitize compat is available."""
    return True


def backend_status() -> dict[str, Any]:
    """Report RF-DETR backend availability (live ``mlx_vlm`` vs standalone compat).

    Allows callers on ``mlx-vlm==0.6.3`` (SAM 3.1 / Gemma 4 production pin) or
    minimal CI hosts without ``mlx_vlm`` to inspect checkpoints, preprocess
    frames, and sanitize weights while cleanly detecting whether live MLX
    RF-DETR inference is available.
    """
    mlx_ok = available()
    mlx_vlm_version: Optional[str] = None
    import importlib.metadata
    import sys

    if "mlx_vlm" in sys.modules:
        mod = sys.modules["mlx_vlm"]
        if mod is not None:
            mlx_vlm_version = str(getattr(mod, "__version__", "") or "") or None
    else:
        try:
            mlx_vlm_version = importlib.metadata.version("mlx-vlm")
        except Exception:
            mlx_vlm_version = None
    return {
        "mlx_vlm_inference": mlx_ok,
        "standalone_compat": True,
        "active_backend": "mlx_vlm" if mlx_ok else "standalone_compat",
        "mlx_vlm_version": mlx_vlm_version,
        "supported_variants": sorted(APACHE_2_VARIANTS),
    }


def _clamp01(value: float) -> float:
    return max(0.0, min(float(value), 1.0))


def to_items(
    boxes: Any,
    scores: Any,
    labels: Sequence[str],
    width: int,
    height: int,
    *,
    threshold: float = 0.30,
    limit: int = MAX_ITEMS,
) -> list[dict[str, Any]]:
    """Pixel-space xyxy boxes -> normalized protocol items (pure; no GPU/mlx).

    Vectorized NumPy pre-filtering + normalization for 300-query RF-DETR arrays,
    with a clean pure-Python fallback for small sequences.
    """
    cap = max(0, int(limit))
    if cap == 0:
        return []
    w = max(1, int(width))
    h = max(1, int(height))
    inv_w = 1.0 / w
    inv_h = 1.0 / h
    thresh = float(threshold)

    if hasattr(scores, "shape") or len(labels) > 16:
        try:
            import numpy as np

            score_arr = np.asarray(scores, dtype=np.float32).reshape(-1)
            n = min(len(score_arr), len(labels))
            if n == 0:
                return []
            keep = np.flatnonzero(score_arr[:n] >= thresh)
            if keep.size == 0:
                return []
            if keep.size > 1:
                keep = keep[np.argsort(-score_arr[keep], kind="mergesort")]

            box_arr = np.asarray(boxes, dtype=np.float64)[keep, :4]
            norm_boxes = np.empty_like(box_arr)
            norm_boxes[:, 0] = np.clip(box_arr[:, 0] * inv_w, 0.0, 1.0)
            norm_boxes[:, 1] = np.clip(box_arr[:, 1] * inv_h, 0.0, 1.0)
            norm_boxes[:, 2] = np.clip(box_arr[:, 2] * inv_w, 0.0, 1.0)
            norm_boxes[:, 3] = np.clip(box_arr[:, 3] * inv_h, 0.0, 1.0)
            norm_boxes = np.round(norm_boxes, 4)

            kept_scores = np.round(score_arr[keep].astype(np.float64), 4).tolist()
            kept_boxes = norm_boxes.tolist()

            items: list[dict[str, Any]] = []
            for idx, box_norm, sc in zip(keep.tolist(), kept_boxes, kept_scores):
                name = str(labels[idx]).strip()
                if name.lower() in IGNORED_LABELS:
                    continue
                if box_norm[2] <= box_norm[0] or box_norm[3] <= box_norm[1]:
                    continue
                items.append(
                    {
                        "label": name,
                        "score": sc,
                        "box": box_norm,
                        "source": "detr",
                    }
                )
                if len(items) >= cap:
                    break
            return items
        except Exception:
            pass

    items = []
    for box, score, label in zip(boxes, scores, labels):
        s = float(score)
        if s < thresh:
            continue
        name = str(label).strip()
        if name.lower() in IGNORED_LABELS:
            continue
        x1, y1, x2, y2 = (float(v) for v in box[:4])
        norm = [
            round(_clamp01(x1 * inv_w), 4),
            round(_clamp01(y1 * inv_h), 4),
            round(_clamp01(x2 * inv_w), 4),
            round(_clamp01(y2 * inv_h), 4),
        ]
        if norm[2] <= norm[0] or norm[3] <= norm[1]:
            continue
        items.append({"label": name, "score": round(s, 4), "box": norm, "source": "detr"})
    items.sort(key=lambda it: -it["score"])
    return items[:cap]


def _read_class_names(model_dir: Path) -> Optional[list[str]]:
    path = model_dir / "class_names.json"
    if not path.exists():
        return None
    names = json.loads(path.read_text())
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError(f"{path} must be a JSON list of strings")
    return names


def load(model_dir: str):
    """Load (once per directory) and return an ``RFDETRPredictor``."""
    key = str(Path(model_dir).expanduser().resolve())
    with _lock:
        predictor = _predictors.get(key)
        if predictor is not None:
            return predictor
        path = Path(key)
        if not (path / "model.safetensors").is_file():
            raise FileNotFoundError(f"no model.safetensors in {key}")
        try:
            from mlx_vlm.models.rfdetr.generate import RFDETRPredictor
            from mlx_vlm.models.rfdetr.processing_rfdetr import RFDETRProcessor
            from mlx_vlm.utils import get_model_path, load_model
        except Exception as exc:
            raise RuntimeError(
                "RF-DETR live MLX inference requires mlx_vlm.models.rfdetr "
                "(standalone inspection, preprocessing, and weight sanitization "
                "remain available via visionbrain.rfdetr_compat)"
            ) from exc

        model = load_model(get_model_path(key))
        processor = RFDETRProcessor.from_pretrained(key)
        names = _read_class_names(path)
        kwargs: dict[str, Any] = {"class_names": names} if names else {}
        predictor = RFDETRPredictor(
            model, processor, score_threshold=0.05, nms_threshold=0.5, **kwargs
        )
        _predictors[key] = predictor
        log.info(
            "loaded RF-DETR %s (resolution %s, classes=%s)",
            path.name,
            getattr(processor, "resolution", "?"),
            names if names else "coco",
        )
        return predictor


def _to_luma_thumb(image: Any, size: tuple[int, int]) -> Any:
    """Fast uint8 grayscale thumbnail ``(H, W)`` from PIL Image or ndarray."""
    import numpy as np

    w, h = size
    if hasattr(image, "convert") and hasattr(image, "resize"):
        # PIL Image path — BOX/BILINEAR on small target is <1ms even from 4K.
        return np.asarray(image.convert("L").resize((w, h)), dtype=np.uint8)

    arr = np.asarray(image)
    if arr.ndim == 0:
        return np.zeros((h, w), dtype=np.uint8)
    try:
        import cv2

        small = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
        if small.ndim == 3 and small.shape[2] >= 3:
            small = cv2.cvtColor(small[:, :, :3], cv2.COLOR_BGR2GRAY)
        elif small.ndim == 3:
            small = small[:, :, 0]
        return np.asarray(small, dtype=np.uint8)
    except Exception:
        # Pure-NumPy strided subsample fallback
        sh, sw = arr.shape[:2]
        ys = np.linspace(0, max(0, sh - 1), num=h, dtype=int)
        xs = np.linspace(0, max(0, sw - 1), num=w, dtype=int)
        sub = arr[np.ix_(ys, xs)]
        if sub.ndim == 3:
            sub = sub[:, :, :3].mean(axis=2)
        return np.clip(sub, 0, 255).astype(np.uint8)


def is_blank(image: Any) -> bool:
    """True for a (near) black frame: nothing real to detect (<1 ms, 48x48)."""
    import numpy as np

    luma = _to_luma_thumb(image, (48, 48)).astype(np.float32)
    return bool(luma.mean() <= BLANK_MEAN_MAX and np.percentile(luma, 99) <= BLANK_P99_MAX)


def detect(image: Any, model_dir: str, threshold: float = 0.30) -> list[dict[str, Any]]:
    """Run RF-DETR on a PIL image and return normalized ``source='detr'`` items."""
    predictor = load(model_dir)
    if is_blank(image):
        return []
    width, height = image.size
    result = predictor.predict(image, score_threshold=max(0.0, float(threshold)))
    return to_items(
        result.boxes, result.scores, result.class_names, width, height, threshold=threshold
    )


def reset() -> None:
    """Drop cached RF-DETR predictors (tests / model swap)."""
    with _lock:
        _predictors.clear()


# ──────────────────────────────────────────────────────────────────────────────
# Tiered Detector Cascade (Tier 0 motion/blank -> Tier 1 RF-DETR -> Tier 2 SAM)
# ──────────────────────────────────────────────────────────────────────────────


def _normalize_vocab_label(label: str) -> str:
    low = (label or "").strip().lower()
    return _VOCAB_ALIASES.get(low, low)


@dataclass
class CascadeResult:
    """Output of a single :meth:`TieredDetectorCascade.step` call."""

    items: list[dict[str, Any]]
    tier: int                     # 0 (gate/cache), 1 (RF-DETR), 2 (SAM/Falcon)
    reason: str                   # blank | static_cache | closed_vocab | novel_prompt | scene_cut | escalate_cadence | segment_task | tier2_only
    motion_delta: float = 0.0
    latency_ms: float = 0.0
    cached: bool = False


class TieredDetectorCascade:
    """3-tier detector router: blank/motion gate -> RF-DETR -> SAM 3.1 / Falcon.

    All detector callables are injectable so the cascade is 100% pure-Python
    unit-testable without MLX hardware:

    * ``tier1_fn(image, threshold) -> list[dict]`` (fast closed-vocab detector)
    * ``tier2_fn(image, prompts, threshold, task) -> list[dict]`` (open-vocab)
    """

    def __init__(
        self,
        *,
        tier1_fn: Optional[Callable[[Any, float], list[dict[str, Any]]]] = None,
        tier2_fn: Optional[Callable[[Any, list[str], float, str], list[dict[str, Any]]]] = None,
        closed_vocab: Optional[Iterable[str]] = None,
        motion_threshold: float = 0.015,
        scene_cut_threshold: float = 0.25,
        escalate_every: int = 0,
        enable_blank_guard: bool = True,
        tier1_supports_masks: bool = False,
    ) -> None:
        self._tier1_fn = tier1_fn
        self._tier2_fn = tier2_fn
        vocab = COCO_CLASSES if closed_vocab is None else closed_vocab
        self.closed_vocab = frozenset(_normalize_vocab_label(v) for v in vocab if str(v).strip())
        self.motion_threshold = max(0.0, float(motion_threshold))
        self.scene_cut_threshold = max(self.motion_threshold, float(scene_cut_threshold))
        self.escalate_every = max(0, int(escalate_every))
        self.enable_blank_guard = bool(enable_blank_guard)
        self.tier1_supports_masks = bool(tier1_supports_masks)
        self.reset()

    def reset(self) -> None:
        """Clear cached thumbnail, static-frame cache, and step counters."""
        self._prev_thumb: Any = None
        self._last_items: Optional[list[dict[str, Any]]] = None
        self._last_key: Optional[tuple[tuple[str, ...], str]] = None
        self._step_count = 0
        self._tier1_streak = 0
        self._stats = {
            "total_steps": 0,
            "tier0_blank": 0,
            "tier0_cached": 0,
            "tier1_runs": 0,
            "tier2_runs": 0,
            "scene_cuts": 0,
        }

    def stats(self) -> dict[str, int]:
        """Return a snapshot of cascade routing counters."""
        return dict(self._stats)

    def prompts_in_closed_vocab(self, prompts: Sequence[str]) -> bool:
        """True when prompts is non-empty and every prompt maps into closed_vocab."""
        cleaned = [_normalize_vocab_label(p) for p in prompts if str(p).strip()]
        if not cleaned:
            return False
        return all(p in self.closed_vocab for p in cleaned)

    @staticmethod
    def _filter_to_prompts(
        items: list[dict[str, Any]], prompts: Sequence[str]
    ) -> list[dict[str, Any]]:
        norm_prompts = [_normalize_vocab_label(p) for p in prompts if str(p).strip()]
        if not norm_prompts:
            return items
        out: list[dict[str, Any]] = []
        for item in items:
            lbl = _normalize_vocab_label(str(item.get("label", "")))
            if any(lbl == p or labels_compatible(lbl, p) for p in norm_prompts):
                out.append(item)
        return out

    def step(
        self,
        image: Any,
        prompts: Sequence[str],
        *,
        threshold: float = 0.30,
        task: str = "detect",
    ) -> CascadeResult:
        """Route one frame through Tier 0 -> Tier 1 -> Tier 2."""
        import numpy as np

        t0 = time.perf_counter()
        self._step_count += 1
        self._stats["total_steps"] += 1

        prompt_list = [str(p).strip() for p in prompts if str(p).strip()]
        config_key = (tuple(prompt_list), str(task))
        config_changed = config_key != self._last_key
        if config_changed:
            self._last_items = None
            self._last_key = config_key

        # ── Tier 0a: dark/covered-lens guard ───────────────────────────────
        if self.enable_blank_guard and is_blank(image):
            self._stats["tier0_blank"] += 1
            self._last_items = []
            return CascadeResult(
                items=[],
                tier=0,
                reason="blank",
                motion_delta=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                cached=False,
            )

        # ── Tier 0b: 64x36 uint8 motion gate ──────────────────────────────
        thumb = _to_luma_thumb(image, (64, 36))
        motion_delta = 1.0
        scene_cut = False
        if self._prev_thumb is not None:
            diff = np.abs(thumb.astype(np.int16) - self._prev_thumb.astype(np.int16))
            motion_delta = float(diff.mean()) / 255.0
            if (
                not config_changed
                and self._last_items is not None
                and self.motion_threshold > 0.0
                and motion_delta < self.motion_threshold
            ):
                self._stats["tier0_cached"] += 1
                return CascadeResult(
                    items=[dict(it) for it in self._last_items],
                    tier=0,
                    reason="static_cache",
                    motion_delta=round(motion_delta, 4),
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    cached=True,
                )
            if motion_delta >= self.scene_cut_threshold:
                scene_cut = True
                self._stats["scene_cuts"] += 1

        # Pin motion baseline to the last frame that actually ran a detector
        # (prevents cumulative slow-drift blindness across skipped frames).
        self._prev_thumb = thumb

        # ── Routing decision: Tier 1 vs Tier 2 ────────────────────────────
        needs_masks = task == "segment" and not self.tier1_supports_masks
        in_vocab = self.prompts_in_closed_vocab(prompt_list)
        cadence_escalate = (
            self.escalate_every > 0
            and self._tier2_fn is not None
            and (self._tier1_streak + 1) >= self.escalate_every
        )

        can_use_tier1 = (
            self._tier1_fn is not None
            and in_vocab
            and not needs_masks
            and not (scene_cut and self._tier2_fn is not None)
            and not cadence_escalate
        )

        if can_use_tier1:
            raw_items = list(self._tier1_fn(image, float(threshold)))
            items = self._filter_to_prompts(raw_items, prompt_list)
            self._last_items = [dict(it) for it in items]
            self._stats["tier1_runs"] += 1
            self._tier1_streak += 1
            return CascadeResult(
                items=items,
                tier=1,
                reason="closed_vocab",
                motion_delta=round(motion_delta, 4),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                cached=False,
            )

        if self._tier2_fn is not None:
            if scene_cut:
                reason = "scene_cut"
            elif needs_masks:
                reason = "segment_task"
            elif not in_vocab:
                reason = "novel_prompt"
            elif cadence_escalate:
                reason = "escalate_cadence"
            else:
                reason = "tier2_only"
            items = list(self._tier2_fn(image, prompt_list, float(threshold), str(task)))
            self._last_items = [dict(it) for it in items]
            self._stats["tier2_runs"] += 1
            self._tier1_streak = 0
            return CascadeResult(
                items=items,
                tier=2,
                reason=reason,
                motion_delta=round(motion_delta, 4),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                cached=False,
            )

        # Fallback when only tier1_fn was configured
        if self._tier1_fn is not None:
            raw_items = list(self._tier1_fn(image, float(threshold)))
            items = self._filter_to_prompts(raw_items, prompt_list)
            self._last_items = [dict(it) for it in items]
            self._stats["tier1_runs"] += 1
            return CascadeResult(
                items=items,
                tier=1,
                reason="closed_vocab",
                motion_delta=round(motion_delta, 4),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                cached=False,
            )

        return CascadeResult(
            items=[],
            tier=0,
            reason="no_detector",
            motion_delta=round(motion_delta, 4),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            cached=False,
        )

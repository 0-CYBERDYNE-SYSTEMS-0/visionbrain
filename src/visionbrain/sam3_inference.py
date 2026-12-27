"""SAM 3.1 inference — video object tracking and multi-prompt segmentation.

Weights: mlx-community/sam3.1-bf16 (~3GB, public download).
Loads via mlx_vlm's standard MLX loader — no gated access needed.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from .loader import sam31_cache_path, _check_mlx, SAM31_HF_REPO

HF_REPO = SAM31_HF_REPO  # "mlx-community/sam3.1-bf16"

# ──────────────────────────────────────────────────────────────────────────────
# Availability check
# ──────────────────────────────────────────────────────────────────────────────

def sam31_available() -> bool:
    """True if SAM 3.1 can run on this machine."""
    if not _check_mlx():
        return False
    return sam31_cache_path() is not None


# ──────────────────────────────────────────────────────────────────────────────
# Model loading (cached per process)
# ──────────────────────────────────────────────────────────────────────────────

_sam_model_cache: dict = {}


def _ensure_sam31(
    model_path: Optional[str] = None,
    threshold: float = 0.15,
    resolution: int = 1008,
):
    """Load SAM 3.1 model + processor once."""
    if "model" not in _sam_model_cache:
        if not sam31_available():
            raise RuntimeError(
                "SAM 3.1 weights not cached. Run:\n"
                "  huggingface-cli download mlx-community/sam3.1-bf16\n"
                "Then restart this session."
            )

        from mlx_vlm.utils import get_model_path, load_model
        from mlx_vlm.models.sam3_1.processing_sam3_1 import Sam31Processor
        from mlx_vlm.models.sam3_1.generate import Sam3Predictor

        t0 = time.perf_counter()
        hf_repo = model_path or HF_REPO
        print(f"Loading SAM 3.1 from {hf_repo}...")
        mp = get_model_path(hf_repo)
        model = load_model(mp)
        processor = Sam31Processor.from_pretrained(str(mp))
        predictor = Sam3Predictor(model, processor, score_threshold=threshold)
        print(f"  Loaded in {time.perf_counter()-t0:.2f}s")

        _sam_model_cache["model"] = model
        _sam_model_cache["processor"] = processor
        _sam_model_cache["predictor"] = predictor
        _sam_model_cache["native_image_size"] = processor.image_size

    # processor/predictor are shared across calls, so pin every per-call setting
    # explicitly — otherwise a caller inherits whatever the previous call left.
    # resolution=1008 means "native": restore the value the processor loaded with
    # rather than forcing 1008, which may not be this checkpoint's native size.
    proc = _sam_model_cache["processor"]
    proc.image_size = (
        _sam_model_cache["native_image_size"] if resolution == 1008 else resolution
    )
    _sam_model_cache["predictor"].score_threshold = threshold

    return (
        _sam_model_cache["model"],
        _sam_model_cache["processor"],
        _sam_model_cache["predictor"],
    )


# ──────────────────────────────────────────────────────────────────────────────
# Single-image multi-prompt detection + segmentation
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Sam31Detection:
    label: str
    score: float
    bbox_xyxy: tuple[float, float, float, float]   # x1, y1, x2, y2 (pixels)
    mask: Optional[np.ndarray] = None                # (H, W) uint8, if segmentation

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "score": round(float(self.score), 4),
            "bbox_xyxy": [round(float(x), 4) for x in self.bbox_xyxy],
            "has_mask": self.mask is not None,
        }


def predict_multi_fast(
    predictor,
    image,
    prompts: list[str],
    score_threshold: float,
    with_masks: bool,
):
    """Match mlx_vlm's SAM 3.1 predict_multi with less mask work.

    Suppresses duplicates on boxes before any mask leaves the GPU, so only
    surviving masks are converted and resized. With ``with_masks=False`` the
    mask decoder is skipped and ``masks`` is None. Every other step, including
    thresholding, suppression order and label order, follows predict_multi.
    """
    import mlx.core as mx
    from mlx_vlm.models.sam3.generate import DetectionResult, _sigmoid, _resize_masks, nms

    inputs = predictor.processor.preprocess_image(image)
    pixel_values = mx.array(inputs["pixel_values"])
    det = predictor.model.detector_model
    det_features = det.vision_encoder(
        pixel_values, need_det=True, need_interactive=False, need_propagation=False
    )[0]
    fpn_pos = [det._pos_enc(feat) for feat in det_features]
    B, H_f, W_f, D = det_features[-1].shape
    src = det_features[-1].reshape(B, H_f * W_f, D)
    pos_flat = fpn_pos[-1].reshape(B, H_f * W_f, D)
    mx.eval(src, pos_flat)

    threshold = score_threshold or predictor.score_threshold
    W, H = image.size
    all_boxes, all_masks, all_scores, all_labels = [], [], [], []

    for prompt in prompts:
        inputs_embeds, attention_mask = predictor._get_input_embeddings(prompt)
        encoded = det.detr_encoder(src, pos_flat, inputs_embeds, attention_mask)
        mx.eval(encoded)
        hs, ref_boxes, presence_logits = det.detr_decoder(
            vision_features=encoded,
            inputs_embeds=inputs_embeds,
            vision_pos_encoding=pos_flat,
            text_mask=attention_mask,
            spatial_shape=(H_f, W_f),
        )
        cx, cy, w, h = (ref_boxes[-1][..., i] for i in range(4))
        pred_boxes = mx.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=-1)
        pred_logits = det.dot_product_scoring(hs, inputs_embeds, attention_mask)[-1].squeeze(-1)
        presence = presence_logits[-1]
        pred_masks = None
        if with_masks:
            pred_masks = det.mask_decoder(
                hs[-1],
                list(det_features),
                encoder_hidden_states=encoded,
                prompt_features=inputs_embeds,
                prompt_mask=attention_mask,
            )["pred_masks"]
            mx.eval(pred_logits, pred_boxes, pred_masks, presence)
        else:
            mx.eval(pred_logits, pred_boxes, presence)

        logits = np.array(pred_logits if pred_logits.ndim == 2 else pred_logits[None])[0]
        boxes = np.array(pred_boxes if pred_boxes.ndim == 3 else pred_boxes[None])[0]
        pres = presence if presence.ndim == 2 else presence[None]
        scores = _sigmoid(logits).squeeze() * _sigmoid(np.array(pres[0]))
        keep = scores > threshold
        if not keep.any():
            continue
        kept_index = np.flatnonzero(keep)
        boxes = boxes[keep]
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]] * W, 0, W)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] * H, 0, H)
        picked = nms(
            DetectionResult(boxes=boxes, masks=np.arange(len(boxes)), scores=scores[keep])
        )
        if with_masks:
            queries = mx.array(kept_index[picked.masks])
            masks = np.array(pred_masks[0][queries])
            masks = (_resize_masks(masks, (H, W)) > 0).astype(np.uint8)
            all_masks.append(masks)
        all_boxes.append(picked.boxes)
        all_scores.append(picked.scores)
        all_labels.extend([prompt] * len(picked.scores))

    if not all_scores:
        return DetectionResult(
            boxes=np.zeros((0, 4)),
            masks=np.zeros((0, 1, 1), dtype=np.uint8) if with_masks else None,
            scores=np.zeros((0,)),
            labels=[],
        )
    return DetectionResult(
        boxes=np.concatenate(all_boxes),
        masks=np.concatenate(all_masks) if with_masks else None,
        scores=np.concatenate(all_scores),
        labels=all_labels,
    )


def detect_with_backbone_fast(
    predictor,
    backbone_features,
    prompts: list[str],
    image_size: tuple[int, int],
    threshold: float,
    *,
    encoder_cache: Optional[dict] = None,
    with_masks: bool = True,
):
    """Run SAM 3.1 detection on pre-computed backbone features with optional masks.

    Matches ``_detect_with_backbone`` when ``with_masks=True`` while suppressing
    duplicates before mask resize; when ``with_masks=False`` skips the mask
    decoder entirely and returns ``masks=None``.
    """
    import mlx.core as mx
    from mlx_vlm.models.sam3.generate import DetectionResult, _resize_masks, _sigmoid, nms

    try:
        from mlx_vlm.models.sam3_1.generate import _get_det_features, _run_detr_encoder
    except ImportError:
        from mlx_vlm.models.sam3.generate import _get_det_features, _run_detr_encoder

    det = predictor.model.detector_model
    src, pos_flat, det_features, spatial = _get_det_features(
        predictor.model, backbone_features
    )
    H_f, W_f = spatial
    W, H = (
        (int(image_size[0]), int(image_size[1]))
        if isinstance(image_size, tuple)
        else (int(image_size[1]), int(image_size[0]))
    )
    eff_threshold = threshold or predictor.score_threshold

    all_boxes, all_masks, all_scores, all_labels = [], [], [], []
    for prompt in prompts:
        inputs_embeds, attention_mask = predictor._get_input_embeddings(prompt)
        cached = encoder_cache.get(prompt) if encoder_cache is not None else None
        if cached is not None:
            encoded = cached["encoded"]
        else:
            encoded = _run_detr_encoder(
                predictor.model, src, pos_flat, inputs_embeds, attention_mask
            )
            if encoder_cache is not None:
                encoder_cache[prompt] = {"encoded": encoded}

        hs, ref_boxes, presence_logits = det.detr_decoder(
            vision_features=encoded,
            inputs_embeds=inputs_embeds,
            vision_pos_encoding=pos_flat,
            text_mask=attention_mask,
            spatial_shape=(H_f, W_f),
        )
        cx, cy, w, h = (ref_boxes[-1][..., i] for i in range(4))
        pred_boxes = mx.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=-1)
        pred_logits = det.dot_product_scoring(hs, inputs_embeds, attention_mask)[-1].squeeze(-1)
        presence = presence_logits[-1]
        pred_masks = None
        if with_masks:
            pred_masks = det.mask_decoder(
                hs[-1],
                list(det_features),
                encoder_hidden_states=encoded,
                prompt_features=inputs_embeds,
                prompt_mask=attention_mask,
            )["pred_masks"]
            mx.eval(pred_logits, pred_boxes, pred_masks, presence)
        else:
            mx.eval(pred_logits, pred_boxes, presence)

        logits = np.array(pred_logits if pred_logits.ndim == 2 else pred_logits[None])[0]
        boxes = np.array(pred_boxes if pred_boxes.ndim == 3 else pred_boxes[None])[0]
        pres = presence if presence.ndim == 2 else presence[None]
        scores = _sigmoid(logits).squeeze() * _sigmoid(np.array(pres[0]))
        keep = scores > eff_threshold
        if not keep.any():
            continue
        kept_index = np.flatnonzero(keep)
        boxes = boxes[keep]
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]] * W, 0, W)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] * H, 0, H)
        picked = nms(
            DetectionResult(boxes=boxes, masks=np.arange(len(boxes)), scores=scores[keep])
        )
        if with_masks:
            queries = mx.array(kept_index[picked.masks])
            masks = np.array(pred_masks[0][queries])
            masks = (_resize_masks(masks, (H, W)) > 0).astype(np.uint8)
            all_masks.append(masks)
        all_boxes.append(picked.boxes)
        all_scores.append(picked.scores)
        all_labels.extend([prompt] * len(picked.scores))

    if not all_scores:
        return DetectionResult(
            boxes=np.zeros((0, 4)),
            masks=np.zeros((0, H, W), dtype=np.uint8) if with_masks else None,
            scores=np.zeros((0,)),
            labels=[],
        )
    return DetectionResult(
        boxes=np.concatenate(all_boxes),
        masks=np.concatenate(all_masks) if with_masks else None,
        scores=np.concatenate(all_scores),
        labels=all_labels,
    )


def _thumbnail_motion_delta(
    frame_bgr: np.ndarray, prev_thumb: Optional[np.ndarray]
) -> tuple[float, np.ndarray]:
    """Compute normalized motion delta via a 64x36 uint8 grayscale thumbnail."""
    small = cv2.resize(frame_bgr, (64, 36), interpolation=cv2.INTER_LINEAR)
    thumb = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    if prev_thumb is None:
        return 1.0, thumb
    delta = float(cv2.absdiff(thumb, prev_thumb).mean()) / 255.0
    return delta, thumb


def detect_multi(
    image: Image.Image,
    prompts: list[str],
    *,
    threshold: float = 0.15,
    resolution: int = 1008,
    task: str = "detect",
    fast: bool = True,
) -> list[Sam31Detection]:
    """Run SAM 3.1 multi-prompt detection/segmentation on a still image.

    Runs the vision backbone ONCE, then DETR per prompt.
    Cost = 1x ViT + Nx (text + DETR) instead of Nx full pipeline.

    Args:
        image: PIL Image
        prompts: list of text prompts, e.g. ["person", "car", "truck"]
        threshold: confidence threshold (lower = more detections)
        resolution: input resolution (1008 = native)
        task: "detect" (bboxes only) or "segment" (with masks)
        fast: use predict_multi_fast (duplicate suppression before mask
            resize; no mask decoding for "detect"); False runs the stock path

    Returns:
        list of Sam31Detection, one per found object
    """
    from mlx_vlm.models.sam3_1.generate import predict_multi

    model, processor, predictor = _ensure_sam31(threshold=threshold, resolution=resolution)

    t0 = time.perf_counter()
    if fast:
        result = predict_multi_fast(
            predictor, image, prompts, threshold, with_masks=task == "segment"
        )
    else:
        result = predict_multi(
            predictor=predictor,
            image=image,
            prompts=prompts,
            score_threshold=threshold,
        )
    print(f"  SAM 3.1 detect_multi: {len(result.scores)} detections in {time.perf_counter()-t0:.2f}s")

    detections = []
    img_w, img_h = image.size
    for i, (score, box_xyxy, label) in enumerate(zip(result.scores, result.boxes, result.labels or prompts * len(result.scores))):
        mask = None
        if task == "segment" and result.masks is not None and i < len(result.masks):
            mask = result.masks[i]

        detections.append(Sam31Detection(
            label=label or "object",
            score=float(score),
            bbox_xyxy=(float(box_xyxy[0]), float(box_xyxy[1]),
                        float(box_xyxy[2]), float(box_xyxy[3])),
            mask=mask,
        ))
    return detections


# ──────────────────────────────────────────────────────────────────────────────
# Video tracking
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class VideoTrackStats:
    total_frames: int
    processed_frames: int
    fps: float
    unique_objects: int
    output_path: str


def track_video(
    video_path: str,
    prompts: list[str],
    output_path: Optional[str] = None,
    *,
    model_path: str = "mlx-community/sam3.1-bf16",
    threshold: float = 0.15,
    every_n_frames: int = 2,
    backbone_every: int = 1,
    show_boxes: bool = True,
    resolution: int = 1008,
    opacity: float = 0.6,
    contour_thickness: int = 2,
) -> VideoTrackStats:
    """Track objects in a video file using SAM 3.1.

    Args:
        video_path: path to video file
        prompts: text prompts to track, e.g. ["person", "car"]
        output_path: output video path (auto-generated if None)
        model_path: HuggingFace repo ID for SAM 3.1 weights
        threshold: detection confidence
        every_n_frames: run DETR detection every N frames (1 = every frame)
        backbone_every: re-run ViT backbone every N detections
        show_boxes: draw bounding boxes on output
        resolution: input resolution (1008 = native, lower = faster)
        opacity: mask overlay opacity (0-1)
        contour_thickness: contour line thickness

    Returns:
        VideoTrackStats with timing and counts
    """
    from mlx_vlm.models.sam3_1.generate import track_video as _track_video

    if output_path is None:
        p = Path(video_path)
        output_path = str(p.parent / f"{p.stem}_tracked{p.suffix}")

    t0 = time.perf_counter()
    _track_video(
        video_path=video_path,
        prompts=prompts,
        output=output_path,
        model_path=model_path,
        threshold=threshold,
        every=every_n_frames,
        show_boxes=show_boxes,
        resolution=resolution,
        backbone_every=backbone_every,
        opacity=opacity,
        contour_thickness=contour_thickness,
    )

    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    elapsed = time.perf_counter() - t0
    processed = total // every_n_frames

    print(f"  Video tracking complete: {processed}/{total} frames in {elapsed:.1f}s ({fps:.1f} fps display)")

    return VideoTrackStats(
        total_frames=total,
        processed_frames=processed,
        fps=round(fps, 1),
        unique_objects=len(prompts),
        output_path=output_path,
    )


# ──────────────────────────────────────────────────────────────────────────────
# track_video_with_json — tracking + detection export + annotated video
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class FrameDetection:
    """One object detection in one frame."""
    label: str
    score: float
    bbox_xyxy: tuple[float, float, float, float]
    track_id: int
    centroid_norm: tuple[float, float]  # (x_norm, y_norm) relative to image
    area_fraction: float                 # fraction of image area

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "score": round(float(self.score), 4),
            "track_id": int(self.track_id),
            "bbox_xyxy": [round(float(x), 2) for x in self.bbox_xyxy],
            "centroid_norm": {"x": round(float(self.centroid_norm[0]), 4),
                              "y": round(float(self.centroid_norm[1]), 4)},
            "area_fraction": round(float(self.area_fraction), 5),
        }


def _display_result_for_frame(*, should_process: bool, latest_result, propagated_result):
    """Choose which detection result is allowed to be drawn on this video frame."""
    if should_process:
        return latest_result
    return propagated_result


def _draw_review_frame(frame_bgr: np.ndarray, frame_data: dict, prompt_text: str = "") -> np.ndarray:
    """Draw recorded JSON detections and frame identity on an exact source frame."""
    out = frame_bgr.copy()
    timestamp = float(frame_data.get("timestamp", 0.0))
    frame_index = int(frame_data.get("frame_index", 0))
    header = f"Frame {frame_index}  t={timestamp:.2f}s"
    if prompt_text:
        header = f"{header}  {prompt_text}"

    cv2.rectangle(out, (8, 8), (min(out.shape[1] - 1, 8 + len(header) * 9), 36), (0, 0, 0), -1)
    cv2.putText(out, header, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

    for det in frame_data.get("detections", []):
        box = det.get("bbox_xyxy")
        if not box or len(box) != 4:
            continue
        x1, y1, x2, y2 = [int(round(float(v))) for v in box]
        x1 = max(0, min(out.shape[1] - 1, x1))
        x2 = max(0, min(out.shape[1] - 1, x2))
        y1 = max(0, min(out.shape[0] - 1, y1))
        y2 = max(0, min(out.shape[0] - 1, y2))
        label = str(det.get("label", "object"))
        score = det.get("score")
        track_id = det.get("track_id")
        suffix = f" {float(score):.2f}" if score is not None else ""
        prefix = f"id{track_id} " if track_id is not None else ""
        text = f"{prefix}{label}{suffix}"

        cv2.rectangle(out, (x1, y1), (x2, y2), (40, 220, 90), 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(0, y1 - th - 8)
        cv2.rectangle(out, (x1, ty), (min(out.shape[1] - 1, x1 + tw + 8), y1), (0, 0, 0), -1)
        cv2.putText(out, text, (x1 + 4, max(th + 2, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    return out


def render_review_outputs(
    video_path: str,
    frame_data: list[dict],
    *,
    review_reel_path: str | None = None,
    hold_seconds: float = 2.0,
    still_dir: str | None = None,
    prompts: list[str] | None = None,
) -> dict:
    """Render exact analyzed frames as stills and/or a held-frame review reel.

    The recorded per-frame JSON remains the source of truth. Only frames present
    in `frame_data` are rendered, so the review reel cannot drift between sample
    points.
    """
    if not review_reel_path and not still_dir:
        return {}
    if hold_seconds <= 0:
        raise ValueError("hold_seconds must be > 0")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    repeat_count = max(1, int(round(hold_seconds * fps)))
    prompt_text = " + ".join(prompts or [])

    writer = None
    if review_reel_path:
        reel_path = Path(review_reel_path)
        reel_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(reel_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Cannot create review reel: {review_reel_path}")

    still_path = Path(still_dir) if still_dir else None
    if still_path:
        still_path.mkdir(parents=True, exist_ok=True)

    frames_written = 0
    stills_written = 0
    try:
        for fd in sorted(frame_data, key=lambda f: int(f.get("frame_index", 0))):
            frame_index = int(fd.get("frame_index", 0))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ret, frame_bgr = cap.read()
            if not ret:
                continue

            annotated = _draw_review_frame(frame_bgr, fd, prompt_text)
            if still_path:
                timestamp = float(fd.get("timestamp", frame_index / fps))
                out_name = f"frame_{frame_index:06d}_t{timestamp:06.2f}.jpg"
                cv2.imwrite(str(still_path / out_name), annotated)
                stills_written += 1
            if writer is not None:
                for _ in range(repeat_count):
                    writer.write(annotated)
                    frames_written += 1
    finally:
        if writer is not None:
            writer.release()
        cap.release()

    return {
        "review_reel": review_reel_path,
        "still_dir": still_dir,
        "analyzed_frames": stills_written if still_dir else len(frame_data),
        "video_frames_written": frames_written,
        "hold_seconds": hold_seconds,
    }


def track_video_with_json(
    video_path: str,
    prompts: list[str],
    output_path: Optional[str] = None,
    json_path: Optional[str] = None,
    *,
    model_path: str = "mlx-community/sam3.1-bf16",
    threshold: float = 0.15,
    every_n_frames: int = 2,
    backbone_every: int = 1,
    resolution: int = 1008,
    opacity: float = 0.6,
    contour_thickness: int = 2,
    write_video: bool = True,
    # ── Adaptive parameters ──────────────────────────────────────
    adaptive_motion: bool = False,
    motion_threshold: float = 0.03,
    scene_cut_threshold: float = 0.25,
    propagate_frames: int = 0,
    relevance_scores: dict[int, float] | None = None,
    relevance_threshold: float = 0.2,
    # ── Supervision integration ──────────────────────────────────
    use_supervision: bool = False,
    track_persistent_ids: bool = False,
    supervision_color_palette: Optional[list[tuple[int, int, int]]] = None,
) -> tuple[VideoTrackStats, list[dict]]:
    """Track objects in a video + export per-frame detections as JSON.

    This is the pipeline-grade version of track_video(). It captures every
    detection with bounding boxes, track IDs, normalized centroids, and area
    fractions — all the structured data Gemma 4 needs to reason intelligently.

    Adaptive modes (all disabled by default):
    - adaptive_motion: skip processing on frames with low motion delta
    - propagate_frames: reuse last detection masks for N frames after a detect
    - relevance_scores: skip frames where Falcon scored relevance below threshold

    Supervision integration (all disabled by default):
    - use_supervision: render with sv.MaskAnnotator/BoxAnnotator instead of native draw_frame
    - track_persistent_ids: run ByteTrack for persistent tracker IDs across frames
    - supervision_color_palette: custom RGB colors for annotators

    Args:
        video_path: input video path
        prompts: text prompts to track, e.g. ["person", "car", "truck"]
        output_path: annotated video output (auto-generated if None)
        json_path: JSON detections output (auto-generated if None)
        model_path: HuggingFace repo ID for SAM 3.1 weights
        threshold: detection confidence
        every_n_frames: run DETR detection every N frames
        backbone_every: re-run ViT backbone every N detections
        resolution: SAM input resolution (1008 = native)
        opacity: mask overlay opacity
        contour_thickness: contour line thickness
        write_video: if False, skip annotated-video rendering/encoding entirely
            and only produce the JSON detections (default True preserves prior
            behavior of always writing the annotated video)
        adaptive_motion: enable motion-guided frame skipping
        motion_threshold: frame delta threshold for motion skip (lower = more sensitive)
        propagate_frames: reuse masks for this many frames after each detect frame
        relevance_scores: {frame_index: relevance} dict from Falcon fast-scan
        relevance_threshold: minimum relevance to process a frame
        use_supervision: use Supervision annotators for rendering
        track_persistent_ids: enable ByteTrack persistent object tracking
        supervision_color_palette: list of (R,G,B) tuples for annotator colors

    Returns:
        (VideoTrackStats, list of per-frame detection dicts ready for Gemma 4)
    """
    import json as _json
    import mlx.core as mx
    from mlx_vlm.generate import wired_limit
    from PIL import Image

    from mlx_vlm.models.sam3_1.generate import (
        SimpleTracker,
        _get_backbone_features,
        draw_frame,
    )

    p = Path(video_path)
    if output_path is None:
        output_path = str(p.parent / f"{p.stem}_tracked{p.suffix}")
    if json_path is None:
        json_path = str(p.parent / f"{p.stem}_detections.json")

    # Reuse the cached predictor rather than rebuilding: it carries a per-prompt
    # text-embedding cache that a fresh instance would discard.
    model, processor, predictor = _ensure_sam31(model_path, threshold, resolution)
    tracker = SimpleTracker(iou_threshold=0.3, max_lost=10)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video: {total_frames} frames, {fps:.1f} fps, {W}x{H}", flush=True)
    print(f"Tracking: {prompts}, every {every_n_frames} frames, threshold {threshold}", flush=True)
    if use_supervision:
        print("  Supervision rendering enabled", flush=True)
    if track_persistent_ids:
        print("  ByteTrack persistent ID tracking enabled", flush=True)

    writer = None
    if write_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

    # ── Supervision annotator setup ──────────────────────────────
    sv_tracker = None
    sv_mask_annotator = None
    sv_box_annotator = None
    sv_label_annotator = None
    sv_trace_annotator = None
    if use_supervision:
        from .supervision_bridge import ByteTrack
        import supervision as sv

        if track_persistent_ids:
            sv_tracker = ByteTrack(
                track_activation_threshold=threshold,
                lost_track_buffer=30,
                minimum_matching_threshold=0.8,
                frame_rate=int(fps),
            )
        if supervision_color_palette:
            palette = sv.ColorPalette([
                sv.Color(r=c[0], g=c[1], b=c[2]) for c in supervision_color_palette
            ])
        else:
            palette = sv.ColorPalette.DEFAULT
        sv_mask_annotator = sv.MaskAnnotator(color=palette, opacity=opacity)
        sv_box_annotator = sv.BoxAnnotator(color=palette, thickness=contour_thickness)
        sv_label_annotator = sv.LabelAnnotator(color=palette)
        if track_persistent_ids:
            sv_trace_annotator = sv.TraceAnnotator(color=palette, trace_length=30)

    backbone_cache = None
    encoder_cache = {}
    latest_result = None
    propagated_result = None  # for mask propagation
    propagate_remaining = 0   # frames remaining in current propagation window

    # Motion delta state (64x36 uint8 grayscale thumbnail)
    prev_thumb: Optional[np.ndarray] = None

    # Pre-build relevance score lookup
    relevance_lookup: dict[int, float] = relevance_scores or {}

    all_frames: list[dict] = []
    skipped_frames = 0
    detect_count = 0
    t_start = time.perf_counter()

    with wired_limit(model):
        for fi in range(total_frames):
            ret, frame_bgr = cap.read()
            if not ret:
                break

            is_detect_frame = (fi % every_n_frames == 0)

            # ── Relevance filter ───────────────────────────────────────
            relevance_skip = False
            if is_detect_frame and relevance_lookup:
                rel_score = relevance_lookup.get(fi, 1.0)
                if rel_score < relevance_threshold:
                    relevance_skip = True
                    skipped_frames += 1

            # ── Motion delta (64x36 uint8 thumbnail on detect frames) ──
            motion_skip = False
            scene_cut = False
            cur_thumb: Optional[np.ndarray] = None
            if adaptive_motion and is_detect_frame and not relevance_skip:
                delta, cur_thumb = _thumbnail_motion_delta(frame_bgr, prev_thumb)
                if prev_thumb is not None:
                    if latest_result is not None and delta < motion_threshold:
                        motion_skip = True
                        skipped_frames += 1
                    elif delta >= scene_cut_threshold:
                        scene_cut = True

            # ── Propagated result from previous detect frame ───────────
            # If we're in a propagation window, reuse last detection
            if propagate_remaining > 0 and not is_detect_frame:
                propagated_result = latest_result
                propagate_remaining -= 1
            else:
                propagated_result = None

            should_process = is_detect_frame and not relevance_skip and not motion_skip

            if should_process:
                if cur_thumb is not None:
                    prev_thumb = cur_thumb

                if detect_count % backbone_every == 0 or backbone_cache is None or scene_cut:
                    frame_pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                    inputs = processor.preprocess_image(frame_pil)
                    pixel_values = mx.array(inputs["pixel_values"])
                    backbone_cache = _get_backbone_features(model, pixel_values)
                    encoder_cache.clear()

                result = detect_with_backbone_fast(
                    predictor,
                    backbone_cache,
                    prompts,
                    (W, H),
                    threshold,
                    encoder_cache=encoder_cache,
                    with_masks=write_video,
                )
                latest_result = tracker.update(result)
                detect_count += 1

                # Start propagation window after this detect frame
                if propagate_frames > 0:
                    propagate_remaining = propagate_frames

            # Annotate only frames with fresh detections, unless explicit
            # propagation is active for this frame. Skipped entirely when
            # write_video=False since rendering dominates the pipeline cost.
            display_result = None
            if writer is not None:
                display_result = _display_result_for_frame(
                    should_process=should_process,
                    latest_result=latest_result,
                    propagated_result=propagated_result,
                )

                if use_supervision and display_result is not None and len(display_result.scores) > 0:
                    # ── Supervision rendering path ───────────────────────────
                    from .supervision_bridge import detections_from_sam31
                    import supervision as sv

                    # Convert SAM result to sv.Detections
                    sam_dets = []
                    for i, (score, box, label) in enumerate(zip(
                        display_result.scores, display_result.boxes,
                        display_result.labels or (prompts * len(display_result.scores))
                    )):
                        mask = display_result.masks[i] if display_result.masks is not None and i < len(display_result.masks) else None
                        sam_dets.append(Sam31Detection(
                            label=label or "object",
                            score=float(score),
                            bbox_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                            mask=mask,
                        ))
                    sv_dets = detections_from_sam31(sam_dets, (H, W))

                    # Apply ByteTrack for persistent IDs
                    if sv_tracker is not None:
                        sv_dets = sv_tracker.update_with_detections(sv_dets)

                    # Build labels for annotator
                    labels_text = []
                    for i in range(len(sv_dets)):
                        lbl = sam_dets[i].label if i < len(sam_dets) else "object"
                        tid = sv_dets.tracker_id[i] if sv_dets.tracker_id is not None else None
                        if tid is not None:
                            labels_text.append(f"{lbl} #{tid}")
                        else:
                            labels_text.append(f"{lbl} {sv_dets.confidence[i]:.2f}")

                    # Render with Supervision annotators
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    if sv_mask_annotator is not None and sv_dets.mask is not None:
                        frame_rgb = sv_mask_annotator.annotate(scene=frame_rgb, detections=sv_dets)
                    if sv_box_annotator is not None:
                        frame_rgb = sv_box_annotator.annotate(scene=frame_rgb, detections=sv_dets)
                    if sv_label_annotator is not None and labels_text:
                        sv_dets_with_labels = sv.Detections(
                            xyxy=sv_dets.xyxy,
                            confidence=sv_dets.confidence,
                            class_id=sv_dets.class_id,
                            tracker_id=sv_dets.tracker_id,
                            mask=sv_dets.mask,
                            data={"labels": labels_text},
                        )
                        frame_rgb = sv_label_annotator.annotate(scene=frame_rgb, detections=sv_dets_with_labels, labels=labels_text)
                    if sv_trace_annotator is not None and sv_dets.tracker_id is not None:
                        frame_rgb = sv_trace_annotator.annotate(scene=frame_rgb, detections=sv_dets)
                    out = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

                elif display_result is not None and len(display_result.scores) > 0:
                    # ── Native rendering path ──────────────────────────────────
                    out = draw_frame(
                        frame_bgr,
                        display_result.masks,
                        display_result.scores,
                        display_result.boxes,
                        " + ".join(prompts),
                        H, W,
                        show_boxes=True,
                        labels=display_result.labels,
                    )
                else:
                    out = frame_bgr

                writer.write(out)

            # Collect frame detection data
            if should_process and latest_result is not None:
                frame_data = {
                    "frame_index": fi,
                    "timestamp": round(fi / fps, 3),
                    "n_detections": len(latest_result.scores),
                    "detections": [],
                }
                img_area = W * H

                scores = latest_result.scores
                boxes = latest_result.boxes
                labels = latest_result.labels or (prompts * len(scores))
                track_ids = getattr(latest_result, "track_ids", None)

                # If ByteTrack is active, override with persistent IDs
                if use_supervision and sv_tracker is not None:
                    try:
                        track_ids = sv_dets.tracker_id if sv_dets.tracker_id is not None else None
                    except NameError:
                        pass  # sv_dets not defined in this scope (shouldn't happen but safe)

                for i, (score, box, label) in enumerate(zip(scores, boxes, labels)):
                    bx1, by1, bx2, by2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                    cx_norm = ((bx1 + bx2) / 2) / W
                    cy_norm = ((by1 + by2) / 2) / H
                    box_area = (bx2 - bx1) * (by2 - by1)
                    area_frac = box_area / img_area
                    tid = int(track_ids[i]) if track_ids is not None and i < len(track_ids) else i

                    det = FrameDetection(
                        label=label or "object",
                        score=float(score),
                        bbox_xyxy=(bx1, by1, bx2, by2),
                        track_id=tid,
                        centroid_norm=(cx_norm, cy_norm),
                        area_fraction=area_frac,
                    )
                    frame_data["detections"].append(det.to_dict())

                all_frames.append(frame_data)

            if fi % 40 == 0:
                elapsed = time.perf_counter() - t_start
                fps_actual = (fi + 1) / elapsed if elapsed > 0 else 0
                active_res = display_result if display_result is not None else (
                    latest_result if should_process else None
                )
                n_dets = len(active_res.scores) if active_res is not None else 0
                skip_str = f" | {skipped_frames} skipped" if skipped_frames else ""
                print(f"  Frame {fi}/{total_frames}: {n_dets} det, {fps_actual:.1f} fps{skip_str}", flush=True)

    if writer is not None:
        writer.release()
    cap.release()
    elapsed = time.perf_counter() - t_start

    # Write JSON
    with open(json_path, "w") as f:
        _json.dump({
            "video_path": str(video_path),
            "total_frames": total_frames,
            "fps": round(fps, 2),
            "resolution": f"{W}x{H}",
            "prompts": prompts,
            "threshold": threshold,
            "processed_frames": len(all_frames),
            "skipped_frames": skipped_frames,
            "elapsed_seconds": round(elapsed, 1),
            "adaptive": {
                "adaptive_motion": adaptive_motion,
                "motion_threshold": motion_threshold,
                "propagate_frames": propagate_frames,
                "relevance_filter": bool(relevance_lookup),
                "relevance_threshold": relevance_threshold,
            },
            "frames": all_frames,
        }, f, indent=2)

    # Compute unique track IDs
    all_track_ids = set()
    for frame in all_frames:
        for det in frame["detections"]:
            all_track_ids.add(det["track_id"])

    if write_video:
        print(f"\nSaved: {output_path}")
    print(f"Saved: {json_path}  ({len(all_frames)} frames, {len(all_track_ids)} unique objects)")

    stats = VideoTrackStats(
        total_frames=total_frames,
        processed_frames=len(all_frames),
        fps=round(fps, 1),
        unique_objects=len(all_track_ids),
        # Empty when no video was written — never advertise a path that has no file.
        output_path=output_path if write_video else "",
    )
    return stats, all_frames


# ──────────────────────────────────────────────────────────────────────────────
# Chunked video processing — splits large videos into segments to avoid OOM
# ──────────────────────────────────────────────────────────────────────────────


def _extract_segment(
    video_path: str,
    start_sec: float,
    duration_sec: float,
    output_path: str,
    max_width: int = 0,
) -> str:
    """Extract a time segment from a video using ffmpeg.

    If max_width > 0, downsamples the video to at most that width
    (preserving aspect ratio). This dramatically speeds up SAM processing
    on 4K source footage.

    Returns the output path on success.
    Raises RuntimeError if ffmpeg is not available or extraction fails.
    """
    import subprocess
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start_sec:.3f}",
        "-i", str(video_path),
        "-t", f"{duration_sec:.3f}",
    ]
    if max_width > 0:
        # Scale to max_width, preserving aspect ratio, using fast bilinear
        cmd += ["-vf", f"scale='min({max_width},iw)':-2:flags=fast_bilinear"]
    else:
        cmd += ["-c", "copy", "-avoid_negative_ts", "make_zero"]
    cmd.append(str(output_path))
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg segment extraction failed: {result.stderr[-500:]}")
    return output_path


def _concat_segments(
    segment_paths: list[str],
    output_path: str,
) -> str:
    """Concatenate video segments using ffmpeg concat demuxer (stream copy).

    Returns the output path on success.
    """
    import subprocess
    import tempfile

    concat_dir = Path(output_path).parent
    list_file = concat_dir / "_chunk_concat_list.txt"
    with open(list_file, "w") as f:
        for seg in segment_paths:
            f.write(f"file '{seg}'\n")

    cmd = [
        "ffmpeg", "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", str(list_file),
        "-c", "copy",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    list_file.unlink(missing_ok=True)

    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg concat failed: {result.stderr[-500:]}")
    return output_path


def track_video_chunked(
    video_path: str,
    prompts: list[str],
    output_path: Optional[str] = None,
    json_path: Optional[str] = None,
    *,
    model_path: str = "mlx-community/sam3.1-bf16",
    threshold: float = 0.15,
    every_n_frames: int = 2,
    backbone_every: int = 1,
    resolution: int = 1008,
    opacity: float = 0.6,
    contour_thickness: int = 2,
    write_video: bool = True,
    # Adaptive parameters (forwarded to track_video_with_json)
    adaptive_motion: bool = False,
    motion_threshold: float = 0.03,
    scene_cut_threshold: float = 0.25,
    propagate_frames: int = 0,
    relevance_scores: dict[int, float] | None = None,
    relevance_threshold: float = 0.2,
    # Chunking parameters
    chunk_duration: int = 30,
    overlap_duration: int = 3,
    # Optional relevance regions for targeted extraction
    relevance_regions: list | None = None,
    # Supervision integration
    use_supervision: bool = False,
    track_persistent_ids: bool = False,
    use_compact_mask: bool = False,
) -> tuple[VideoTrackStats, list[dict]]:
    """Track objects in a large video by processing it in temporal chunks.

    Splits the video into segments of `chunk_duration` seconds (with
    `overlap_duration` seconds of overlap for tracker ID stitching),
    processes each chunk through track_video_with_json(), then merges
    the results with continuous track IDs.

    If `relevance_regions` is provided (from FastScan), only those time
    ranges are processed — skipping irrelevant portions entirely.

    Supervision integration (all disabled by default):
    - use_supervision: use Supervision annotators for rendering each chunk
    - track_persistent_ids: enable ByteTrack persistent IDs per chunk
    - use_compact_mask: store masks as CompactMask to reduce memory usage

    Args:
        video_path: input video path
        prompts: text prompts to track
        output_path: annotated video output (auto-generated if None)
        json_path: JSON detections output (auto-generated if None)
        model_path: SAM 3.1 HuggingFace repo
        threshold: detection confidence
        every_n_frames: run detection every N frames
        backbone_every: re-run ViT backbone every N detections
        resolution: SAM input resolution
        opacity: mask overlay opacity
        contour_thickness: contour line thickness
        adaptive_motion: enable motion-guided frame skipping
        motion_threshold: greyscale delta threshold
        propagate_frames: reuse masks for N frames after detect
        relevance_scores: {frame_index: relevance} from Falcon fast-scan
        relevance_threshold: minimum relevance to process a frame
        chunk_duration: seconds per processing chunk (0 = no chunking)
        overlap_duration: seconds of overlap between chunks for ID stitching
        relevance_regions: list of TemporalRegion objects from FastScan
        use_supervision: use Supervision annotators for rendering
        track_persistent_ids: enable ByteTrack persistent object tracking
        use_compact_mask: use CompactMask for memory-efficient mask storage

    Returns:
        (VideoTrackStats, list of per-frame detection dicts) — same
        format as track_video_with_json(), but with `chunked: True` in the
        JSON metadata.
    """
    import json as _json
    import shutil
    import tempfile

    p = Path(video_path)
    if output_path is None:
        output_path = str(p.parent / f"{p.stem}_tracked{p.suffix}")
    if json_path is None:
        json_path = str(p.parent / f"{p.stem}_detections.json")

    # Determine which time ranges to process
    # Also detect source video resolution for pre-downsampling
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()
    duration = total_frames / fps

    # Pre-downsample chunks if source is significantly larger than SAM resolution
    # SAM processes internally at `resolution`, so feeding 4K is wasteful:
    # each frame gets scaled 3840→512 by the model anyway. Pre-scaling to ~2x
    # the SAM resolution (e.g. 1024) keeps enough detail while cutting I/O and
    # per-frame decode time dramatically.
    ds_max_width = 0
    if src_width > resolution * 2:
        ds_max_width = resolution * 2  # e.g. 1024 for SAM res=512
        print(f"  Source: {src_width}px wide — downsample chunks to {ds_max_width}px")
    else:
        print(f"  Source: {src_width}px wide — no downsample needed")

    if relevance_regions:
        # Use FastScan regions — only process relevant time ranges
        time_ranges = [
            (r.start_time, r.end_time, r.label)
            for r in relevance_regions
        ]
        print(f"  Chunked mode: processing {len(time_ranges)} relevance regions")
    else:
        # Process the entire video in fixed-size chunks

        time_ranges = []
        start = 0
        while start < duration:
            end = min(start + chunk_duration, duration)
            time_ranges.append((start, end, f"chunk_{len(time_ranges)}"))
            start += chunk_duration  # no gap between chunks; overlap handled separately
        print(f"  Chunked mode: {len(time_ranges)} chunks of {chunk_duration}s "
              f"(overlap: {overlap_duration}s)")
        if use_compact_mask:
            print("  CompactMask enabled — masks stored as RLE crops")
        if use_supervision:
            print("  Supervision rendering enabled for chunks")
        if track_persistent_ids:
            print("  ByteTrack persistent IDs enabled for chunks")

    if not time_ranges:
        raise RuntimeError("No time ranges to process — video may be too short or no regions found")

    # Create temp directory for chunk segments
    # Use /tmp to avoid disk pressure on the volume holding the source video
    tmpdir = tempfile.mkdtemp(prefix="vb_chunk_", dir="/tmp")
    all_frame_data: list[dict] = []
    all_video_segments: list[str] = []
    seen_frame_indices: set[int] = set()
    max_track_id_seen = -1

    try:
        for chunk_idx, (chunk_start, chunk_end, chunk_label) in enumerate(time_ranges):
            chunk_dur = chunk_end - chunk_start
            is_last_chunk = chunk_idx >= len(time_ranges) - 1
            effective_dur = chunk_dur if is_last_chunk else chunk_dur + overlap_duration

            print(f"\n  ── Chunk {chunk_idx + 1}/{len(time_ranges)}: "
                  f"{chunk_start:.1f}s – {chunk_end:.1f}s ({chunk_label}, "
                  f"+{overlap_duration}s overlap)" if not is_last_chunk else
                  f"  ── Chunk {chunk_idx + 1}/{len(time_ranges)}: "
                  f"{chunk_start:.1f}s – {chunk_end:.1f}s ({chunk_label})")

            # Extract segment to temp file
            seg_path = str(Path(tmpdir) / f"chunk_{chunk_idx:03d}.mp4")
            seg_out = str(Path(tmpdir) / f"chunk_{chunk_idx:03d}_tracked.mp4")
            seg_json = str(Path(tmpdir) / f"chunk_{chunk_idx:03d}_detections.json")

            _extract_segment(video_path, chunk_start, effective_dur, seg_path,
                               max_width=ds_max_width)

            # Process this chunk through the standard pipeline
            try:
                chunk_stats, chunk_frames = track_video_with_json(
                    seg_path,
                    prompts,
                    output_path=seg_out if write_video else None,
                    json_path=seg_json,
                    model_path=model_path,
                    threshold=threshold,
                    every_n_frames=every_n_frames,
                    backbone_every=backbone_every,
                    resolution=resolution,
                    opacity=opacity,
                    contour_thickness=contour_thickness,
                    write_video=write_video,
                    adaptive_motion=adaptive_motion,
                    motion_threshold=motion_threshold,
                    scene_cut_threshold=scene_cut_threshold,
                    propagate_frames=propagate_frames,
                    relevance_scores=None,  # Per-chunk, we skip relevance filtering
                    relevance_threshold=relevance_threshold,
                    use_supervision=use_supervision,
                    track_persistent_ids=track_persistent_ids,
                )
            except Exception as e:
                print(f"  ⚠ Chunk {chunk_idx + 1} failed: {e}")
                # Continue with next chunk rather than failing the whole job
                continue

            if write_video:
                all_video_segments.append(seg_out)

            # ── Merge detections (dedup overlap + linear global track IDs) ─
            chunk_start_frame = int(round(chunk_start * fps))
            chunk_end_frame = int(round(chunk_end * fps))
            chunk_offset = max_track_id_seen + 1
            chunk_max_global = max_track_id_seen

            for fd in chunk_frames:
                global_fi = int(fd["frame_index"]) + chunk_start_frame
                global_ts = round(float(fd["timestamp"]) + chunk_start, 3)

                # Trim trailing overlap frames owned by the next chunk.
                if not is_last_chunk and (global_fi >= chunk_end_frame or global_ts >= chunk_end):
                    continue
                if global_fi in seen_frame_indices:
                    continue
                seen_frame_indices.add(global_fi)

                fd["frame_index"] = global_fi
                fd["timestamp"] = global_ts
                for det in fd["detections"]:
                    new_id = int(det["track_id"]) + chunk_offset
                    det["track_id"] = new_id
                    if new_id > chunk_max_global:
                        chunk_max_global = new_id

                all_frame_data.append(fd)

            max_track_id_seen = chunk_max_global

        # ── Concatenate annotated video segments ───────────────────────────
        if write_video:
            if len(all_video_segments) > 1:
                print(f"\n  Concatenating {len(all_video_segments)} video segments...")
                _concat_segments(all_video_segments, output_path)
                print(f"  → Merged video: {output_path}")
            elif len(all_video_segments) == 1:
                shutil.copy2(all_video_segments[0], output_path)
                print(f"  → Single-chunk video: {output_path}")

        # ── Compute aggregate stats ─────────────────────────────────────────
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()

        unique_track_ids = set()
        for fd in all_frame_data:
            for det in fd["detections"]:
                unique_track_ids.add(det["track_id"])

        # Write final merged JSON
        with open(json_path, "w") as f:
            _json.dump({
                "video_path": str(video_path),
                "total_frames": total_frames,
                "fps": round(fps, 2),
                "resolution": "",
                "prompts": prompts,
                "threshold": threshold,
                "processed_frames": len(all_frame_data),
                "skipped_frames": 0,
                "elapsed_seconds": 0,  # filled by caller if needed
                "chunked": True,
                "chunk_duration": chunk_duration,
                "overlap_duration": overlap_duration,
                "num_chunks": len(time_ranges),
                "supervision": {
                    "use_supervision": use_supervision,
                    "track_persistent_ids": track_persistent_ids,
                    "use_compact_mask": use_compact_mask,
                },
                "adaptive": {
                    "adaptive_motion": adaptive_motion,
                    "motion_threshold": motion_threshold,
                    "propagate_frames": propagate_frames,
                    "relevance_filter": bool(relevance_scores),
                    "relevance_threshold": relevance_threshold,
                },
                "frames": all_frame_data,
            }, f, indent=2)

        print(f"  Saved: {json_path}  ({len(all_frame_data)} frames, "
              f"{len(unique_track_ids)} unique objects)")

    finally:
        # Clean up temp directory
        shutil.rmtree(tmpdir, ignore_errors=True)

    stats = VideoTrackStats(
        total_frames=total_frames,
        processed_frames=len(all_frame_data),
        fps=round(fps, 1),
        unique_objects=len(unique_track_ids),
        output_path=output_path if write_video else "",
    )
    return stats, all_frame_data

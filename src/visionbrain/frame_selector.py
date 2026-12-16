"""Fast frame scorer — Falcon-based relevance filter for large videos.

Extracts a small number of frames, runs Falcon Perception at low resolution
to score relevance to the query, and returns a quick answer + temporal
regions of interest before the full SAM pipeline runs.

Used by the --fast flag on analyze and by the fastscan CLI command.
"""

from __future__ import annotations

import cv2
import inspect
import numpy as np
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from PIL import Image


# ──────────────────────────────────────────────────────────────────────────────
# Result types
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class FrameScore:
    frame_index: int
    timestamp: float
    relevance_score: float  # 0-1
    detection_count: int
    top_label: str
    has_query_match: bool
    failed: bool = False  # True when Falcon inference raised for this frame


@dataclass
class TemporalRegion:
    start_time: float
    end_time: float
    avg_relevance: float
    label: str


@dataclass
class FrameScores:
    """Output of score_frames()."""

    video_path: str
    total_frames: int
    fps: float
    duration_s: float
    frames_scored: int
    is_relevant: bool
    quick_answer: str
    regions: list[TemporalRegion] = field(default_factory=list)
    frame_scores: list[FrameScore] = field(default_factory=list)
    frames_failed: int = 0
    sampled_span_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "video_path": self.video_path,
            "total_frames": self.total_frames,
            "fps": self.fps,
            "duration_s": round(self.duration_s, 2),
            "frames_scored": self.frames_scored,
            "frames_failed": self.frames_failed,
            "sampled_span_s": round(self.sampled_span_s, 2),
            "is_relevant": self.is_relevant,
            "quick_answer": self.quick_answer,
            "regions": [
                {
                    "start": round(r.start_time, 2),
                    "end": round(r.end_time, 2),
                    "avg_relevance": round(r.avg_relevance, 3),
                    "label": r.label,
                }
                for r in self.regions
            ],
            "frame_scores": [
                {
                    "frame": f.frame_index,
                    "t": round(f.timestamp, 2),
                    "score": round(f.relevance_score, 3),
                    "dets": f.detection_count,
                    "label": f.top_label,
                    "failed": f.failed,
                }
                for f in self.frame_scores
            ],
        }


# ──────────────────────────────────────────────────────────────────────────────
# Core scoring function
# ──────────────────────────────────────────────────────────────────────────────


def _select_sample_indices(
    total_frames: int,
    fps: float,
    sample_every_n_seconds: float,
    max_frames: int,
) -> list[int]:
    """Select deterministic frame indices to sample, spanning the whole video.

    Candidates are drawn every ``sample_every_n_seconds`` seconds starting at
    frame 0. When there are more candidates than ``max_frames``, an evenly
    spaced subset covering the full video duration is returned instead of the
    earliest ``max_frames`` (so a "not relevant" answer is honest about the
    whole video, not just its opening minutes).

    Args:
        total_frames: Total number of frames in the video.
        fps: Video frames per second.
        sample_every_n_seconds: Draw one candidate frame every N seconds.
        max_frames: Maximum number of frames to return.

    Returns:
        Sorted list of unique frame indices (length <= max_frames).
    """
    if total_frames <= 0 or max_frames <= 0:
        return []
    sample_interval = max(1, int(sample_every_n_seconds * fps))
    candidates = list(range(0, total_frames, sample_interval))
    if len(candidates) <= max_frames:
        return candidates
    # Evenly spaced subset over the candidate list, spanning the full duration.
    positions = np.linspace(0, len(candidates) - 1, num=max_frames)
    picked = sorted({candidates[int(round(float(p)))] for p in positions})
    return picked


def score_frames(
    video_path: str,
    query: str,
    *,
    sample_every_n_seconds: float = 5.0,
    max_frames: int = 60,
    resolution: int = 360,
    min_relevance: float = 0.2,
    dedup_threshold: float = 0.0,
    detect_fn: Optional[Callable[..., Any]] = None,
) -> FrameScores:
    """Score video frames by relevance to a query using Falcon Perception or an injected detector.

    Extracts frames at uniform intervals (default: every 5s, max 60 frames).
    When the candidate count exceeds ``max_frames``, an evenly spaced subset
    spanning the full video duration is scored. Downscales BGR frames with
    ``cv2.resize(..., INTER_AREA)`` before color conversion, optionally skips
    near-duplicate static frames when ``dedup_threshold > 0``, and scores each
    frame using ``detect_fn`` (defaulting to Falcon Perception).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    duration_s = total_frames / fps if fps > 0 else 0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if detect_fn is None:
        from .loader import falcon_perception_record
        from .fp_inference import detect as _falcon_detect

        rec = falcon_perception_record()
        if not rec.can_load:
            cap.release()
            raise RuntimeError(
                f"Falcon Perception not ready ({rec.note}). "
                "Cannot run fast-path scan."
            )
        active_detect = _falcon_detect
        accepts_max_tokens = True
    else:
        active_detect = detect_fn
        try:
            params = inspect.signature(active_detect).parameters
            accepts_max_tokens = "max_new_tokens" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            accepts_max_tokens = False

    # Determine which frame indices to sample (evenly spread over the video)
    candidate_indices = _select_sample_indices(
        total_frames, fps, sample_every_n_seconds, max_frames
    )
    sampled_start_s = (
        candidate_indices[0] / fps if candidate_indices and fps > 0 else 0.0
    )
    sampled_end_s = (
        candidate_indices[-1] / fps if candidate_indices and fps > 0 else 0.0
    )
    sampled_span_s = sampled_end_s - sampled_start_s

    t_start = time.perf_counter()
    scored_frames: list[FrameScore] = []
    query_terms = set(query.lower().split())
    prev_thumb: Optional[np.ndarray] = None
    last_good: Optional[FrameScore] = None
    dedup_thresh = max(0.0, float(dedup_threshold))

    for frame_idx in candidate_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame_bgr = cap.read()
        if not ret:
            continue

        fh, fw = frame_bgr.shape[:2]
        src_w = W if W > 0 else fw
        src_h = H if H > 0 else fh
        scale = resolution / max(src_w, src_h, 1)
        new_w = max(1, int(src_w * scale))
        new_h = max(1, int(src_h * scale))

        # Downscale BGR first (eliminates full-res 4K BGR->RGB + PIL LANCZOS).
        small_bgr = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        timestamp = frame_idx / fps if fps > 0 else 0

        cur_thumb: Optional[np.ndarray] = None
        if dedup_thresh > 0.0:
            thumb_bgr = cv2.resize(small_bgr, (64, 36), interpolation=cv2.INTER_LINEAR)
            cur_thumb = cv2.cvtColor(thumb_bgr, cv2.COLOR_BGR2GRAY)
            if prev_thumb is not None and last_good is not None:
                delta = float(cv2.absdiff(cur_thumb, prev_thumb).mean()) / 255.0
                if delta < dedup_thresh:
                    scored_frames.append(
                        FrameScore(
                            frame_index=frame_idx,
                            timestamp=timestamp,
                            relevance_score=last_good.relevance_score,
                            detection_count=last_good.detection_count,
                            top_label=last_good.top_label,
                            has_query_match=last_good.has_query_match,
                            failed=False,
                        )
                    )
                    continue

        pil_small = Image.fromarray(cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB))

        # Run detector
        try:
            raw_out = (
                active_detect(pil_small, query, max_new_tokens=100)
                if accepts_max_tokens
                else active_detect(pil_small, query)
            )
            results = raw_out[0] if isinstance(raw_out, tuple) else raw_out
        except Exception:
            # If inference fails on a frame, record it as failed so failures are
            # never silently indistinguishable from "nothing there"
            scored_frames.append(
                FrameScore(
                    frame_index=frame_idx,
                    timestamp=timestamp,
                    relevance_score=0.0,
                    detection_count=0,
                    top_label="",
                    has_query_match=False,
                    failed=True,
                )
            )
            continue

        if cur_thumb is not None:
            prev_thumb = cur_thumb

        # Score the frame
        detection_count = len(results)
        first = results[0] if results else None
        if first is None:
            top_label = ""
        elif isinstance(first, dict):
            top_label = str(first.get("label", ""))
        else:
            top_label = str(getattr(first, "label", ""))

        # Compute relevance: weighted combination of detection count and label match
        norm_dets = min(detection_count / 5.0, 1.0)  # normalize to 5 det = max

        label_match = 0.0
        if top_label:
            label_terms = set(top_label.lower().split())
            overlap = query_terms & label_terms
            label_match = len(overlap) / max(len(query_terms), 1)

        relevance = min(norm_dets * 0.7 + label_match * 0.3, 1.0)

        fs = FrameScore(
            frame_index=frame_idx,
            timestamp=timestamp,
            relevance_score=relevance,
            detection_count=detection_count,
            top_label=top_label,
            has_query_match=relevance >= min_relevance,
        )
        scored_frames.append(fs)
        last_good = fs

    cap.release()

    elapsed = time.perf_counter() - t_start
    frames_failed = sum(1 for f in scored_frames if f.failed)

    # Determine if video is relevant at all
    is_relevant = any(f.relevance_score >= min_relevance for f in scored_frames)

    # Cluster high-scoring frames into temporal regions
    regions = _cluster_regions(scored_frames, min_relevance=min_relevance)

    # Build quick answer
    quick_answer = _build_quick_answer(
        scored_frames,
        regions,
        query,
        is_relevant,
        duration_s,
        fps,
        min_relevance=min_relevance,
        frames_failed=frames_failed,
        sampled_start_s=sampled_start_s,
        sampled_end_s=sampled_end_s,
    )

    print(
        f"  Fast scan: scored {len(scored_frames)} frames "
        f"({frames_failed} failed) in {elapsed:.1f}s — "
        f"{'RELEVANT' if is_relevant else 'not relevant'}"
    )

    return FrameScores(
        video_path=video_path,
        total_frames=total_frames,
        fps=fps,
        duration_s=duration_s,
        frames_scored=len(scored_frames),
        is_relevant=is_relevant,
        quick_answer=quick_answer,
        regions=regions,
        frame_scores=scored_frames,
        frames_failed=frames_failed,
        sampled_span_s=sampled_span_s,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Region clustering
# ──────────────────────────────────────────────────────────────────────────────


def _cluster_regions(
    frames: list[FrameScore],
    min_relevance: float = 0.2,
    gap_threshold_s: float = 10.0,
    fps: float = 30.0,
) -> list[TemporalRegion]:
    """Cluster consecutive high-scoring frames into temporal regions.

    Frames with relevance >= min_relevance are grouped into regions.
    A gap of more than gap_threshold_s seconds between high-scoring frames
    starts a new region.
    """
    if not frames:
        return []

    # Sort by timestamp
    sorted_frames = sorted(frames, key=lambda f: f.timestamp)

    regions: list[TemporalRegion] = []
    current_region_frames: list[FrameScore] = []

    for frame in sorted_frames:
        if frame.relevance_score < min_relevance:
            if current_region_frames:
                # Close current region
                regions.append(_make_region(current_region_frames))
                current_region_frames = []
            continue

        if not current_region_frames:
            current_region_frames.append(frame)
            continue

        # Check if this frame is contiguous with current region
        last = current_region_frames[-1]
        gap = frame.timestamp - last.timestamp
        if gap <= gap_threshold_s:
            current_region_frames.append(frame)
        else:
            regions.append(_make_region(current_region_frames))
            current_region_frames = [frame]

    # Close last region
    if current_region_frames:
        regions.append(_make_region(current_region_frames))

    return regions


def _make_region(frames: list[FrameScore]) -> TemporalRegion:
    assert frames  # never empty
    avg_rel = sum(f.relevance_score for f in frames) / len(frames)
    # Pick most common label across region
    label_counts: dict[str, int] = {}
    for f in frames:
        if f.top_label:
            label_counts[f.top_label] = label_counts.get(f.top_label, 0) + 1
    top_label = max(label_counts, key=lambda k: label_counts[k]) if label_counts else "object"
    return TemporalRegion(
        start_time=frames[0].timestamp,
        end_time=frames[-1].timestamp,
        avg_relevance=avg_rel,
        label=top_label,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Quick answer generation
# ──────────────────────────────────────────────────────────────────────────────


def _format_timestamp(seconds: float, fps: float = 30.0) -> str:
    """Format seconds as MM:SS."""
    total_secs = int(round(seconds))
    mins = total_secs // 60
    secs = total_secs % 60
    return f"{mins}:{secs:02d}"


def _build_quick_answer(
    frames: list[FrameScore],
    regions: list[TemporalRegion],
    query: str,
    is_relevant: bool,
    duration_s: float,
    fps: float,
    min_relevance: float = 0.2,
    frames_failed: int = 0,
    sampled_start_s: float = 0.0,
    sampled_end_s: float = 0.0,
) -> str:
    """Build a concise natural-language answer from scored frames.

    Args:
        frames: Per-frame scores (includes frames that failed to score).
        regions: Clustered temporal regions of high relevance.
        query: The original natural-language query.
        is_relevant: Whether any frame met ``min_relevance``.
        duration_s: Total video duration in seconds.
        fps: Video frames per second.
        min_relevance: Threshold used to count detections (default 0.2).
        frames_failed: Number of sampled frames whose inference failed.
        sampled_start_s: Timestamp of the first sampled frame.
        sampled_end_s: Timestamp of the last sampled frame.

    Returns:
        Concise answer string. Negative answers always qualify that they
        describe only the sampled coverage, never the whole video.
    """
    if not frames:
        return "Could not read any frames from the video."

    if not is_relevant:
        failed_note = (
            f" ({frames_failed} frames failed to score)" if frames_failed else ""
        )
        return (
            f"No {query!r} detected in {len(frames)} sampled frames covering "
            f"{_format_timestamp(sampled_start_s, fps)}–"
            f"{_format_timestamp(sampled_end_s, fps)} of "
            f"{_format_timestamp(duration_s, fps)} total{failed_note}."
        )

    total_dets = sum(
        f.detection_count for f in frames if f.relevance_score >= min_relevance
    )

    if not regions:
        return f"{query!r} possibly present throughout the video."

    region_strs = []
    for r in regions:
        start_str = _format_timestamp(r.start_time, fps)
        end_str = _format_timestamp(r.end_time, fps)
        region_strs.append(f"{r.label} at {start_str}–{end_str}")

    if len(region_strs) == 1:
        return (
            f"{query!r} DETECTED — {region_strs[0]}. "
            f"({total_dets} total detections across video)"
        )

    return (
        f"{query!r} DETECTED in {len(regions)} regions: "
        f"{'; '.join(region_strs)}. "
        f"(~{total_dets} total detections)"
    )


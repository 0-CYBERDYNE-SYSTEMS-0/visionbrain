"""Agent tools — ground_expression, compute_relations, masks_to_vlm_json.

This module provides the SAME public API as Falcon-Perception/demo/agent/fp_tools.py
but uses the MLX batch_inference path (no torch). Shared RLE and mask-metadata
primitives live in :mod:`visionbrain.fp_inference`.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from .fp_inference import (
    DEFAULT_MAX_NEW_TOKENS,
    _compute_mask_metadata,
    _image_region as _image_region_label,
    _resize_rle,
    _to_bytes_rle,
)

__all__ = [
    "_to_bytes_rle",
    "_resize_rle",
    "_image_region_label",
    "_compute_mask_metadata",
    "run_ground_expression",
    "compute_relations",
    "masks_to_vlm_json",
]


def run_ground_expression(
    image: Image.Image,
    expression: str,
    *,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    min_dimension: int = 256,
    max_dimension: int = 1024,
) -> dict[int, dict]:
    """Run Falcon Perception segmentation and return per-mask metadata.

    Returns dict mapping 1-indexed mask IDs to metadata dicts:
      {id, area_fraction, centroid_norm, bbox_norm, image_region, rle}
    """
    from .fp_inference import segment

    pil_image = image.convert("RGB")
    orig_w, orig_h = pil_image.size

    masks, _ = segment(
        pil_image,
        expression,
        max_new_tokens=max_new_tokens,
        min_dimension=min_dimension,
        max_dimension=max_dimension,
    )

    result: dict[int, dict] = {}
    assigned_id = 1
    for m in masks:
        # segment() already resized m.rle to (orig_h, orig_w) and computed metadata;
        # avoid decoding the RLE a second time unless dimensions differ.
        if isinstance(m.rle, dict) and list(m.rle.get("size", [])) == [orig_h, orig_w]:
            meta = m.to_dict()
            meta["id"] = assigned_id
            meta["rle"] = m.rle
        else:
            meta = _compute_mask_metadata(m.rle, orig_w, orig_h, mask_id=assigned_id)
        if meta is not None:
            result[assigned_id] = meta
            assigned_id += 1

    return result


def compute_relations(
    masks: dict[int, dict],
    mask_ids: list[int],
) -> dict:
    """Compute pairwise spatial relationships between the given mask IDs.

    Returns:
        {"pairs": {"1_vs_2": {"iou": 0.02, "1_left_of_2": true, ...}, ...}}
    """
    valid_ids = [mid for mid in mask_ids if mid in masks]
    if len(valid_ids) < 2:
        return {
            "note": (
                f"Need at least 2 valid mask IDs. "
                f"Requested: {mask_ids}, available: {sorted(masks.keys())}"
            )
        }

    prepped = {mid: _to_bytes_rle(masks[mid]["rle"]) for mid in valid_ids}
    pairs: dict[str, dict] = {}
    for i in range(len(valid_ids)):
        for j in range(i + 1, len(valid_ids)):
            a_id, b_id = valid_ids[i], valid_ids[j]
            iou_mat = np.asarray(
                mask_utils.iou([prepped[a_id]], [prepped[b_id]], [False])
            )
            iou = round(float(iou_mat[0][0]), 4)

            a, b = masks[a_id], masks[b_id]
            cx_a, cy_a = a["centroid_norm"]["x"], a["centroid_norm"]["y"]
            cx_b, cy_b = b["centroid_norm"]["x"], b["centroid_norm"]["y"]
            dist = round(((cx_a - cx_b) ** 2 + (cy_a - cy_b) ** 2) ** 0.5, 4)

            area_a, area_b = a["area_fraction"], b["area_fraction"]
            size_ratio = round(area_a / area_b, 3) if area_b > 0 else None

            pairs[f"{a_id}_vs_{b_id}"] = {
                "iou": iou,
                f"{a_id}_left_of_{b_id}": cx_a < cx_b,
                f"{a_id}_above_{b_id}": cy_a < cy_b,
                f"{a_id}_larger_than_{b_id}": area_a > area_b,
                f"size_ratio_{a_id}_over_{b_id}": size_ratio,
                "centroid_distance_norm": dist,
            }

    return {"pairs": pairs}


def masks_to_vlm_json(masks: dict[int, dict]) -> list[dict]:
    """Return a JSON-serialisable list of mask metadata, omitting the RLE field."""
    return [
        {
            "id": masks[mask_id]["id"],
            "area_fraction": masks[mask_id]["area_fraction"],
            "centroid_norm": masks[mask_id]["centroid_norm"],
            "bbox_norm": masks[mask_id]["bbox_norm"],
            "image_region": masks[mask_id]["image_region"],
        }
        for mask_id in sorted(masks.keys())
    ]

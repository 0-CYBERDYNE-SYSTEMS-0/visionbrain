"""Visualization helpers — Set-of-Marks rendering, crop extraction, annotations."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .agent_tools import compute_relations as _compute_relations_dict
from .fp_inference import DetectionResult, MaskResult, _to_bytes_rle

_font_cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _get_font(size: int = 14) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Lazily load and cache font by size."""
    if size not in _font_cache:
        try:
            _font_cache[size] = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
        except Exception:
            _font_cache[size] = ImageFont.load_default()
    return _font_cache[size]


MASK_COLORS = [
    (255, 80, 80),   # red
    (80, 200, 120),  # green
    (80, 120, 255),  # blue
    (255, 200, 80),  # yellow
    (200, 80, 255),  # purple
    (80, 220, 220),  # cyan
    (255, 140, 80),  # orange
    (200, 200, 80),  # lime
]


def render_som(
    image: Image.Image,
    masks: list[MaskResult],
    max_size: int = 1200,
    show_labels: bool = True,
) -> Image.Image:
    """Render Set-of-Marks overlay on the image.

    Overlays colored masks with numbered labels for each mask.
    """
    img = image.convert("RGB")
    w, h = img.size

    # Downscale for display if very large
    if max(w, h) > max_size:
        ratio = max_size / max(w, h)
        img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)

    arr = np.array(img)
    overlay = arr.copy()

    for i, mask in enumerate(masks):
        r, g, b = MASK_COLORS[i % len(MASK_COLORS)]
        binary = _rle_to_binary(mask.rle, img.height, img.width)
        active = binary > 0
        if active.any():
            for c_idx, c_val in enumerate((r, g, b)):
                channel = overlay[:, :, c_idx]
                channel[active] = (c_val * 0.4 + channel[active] * 0.6).astype(np.uint8)

    blended = Image.fromarray((overlay * 0.7 + arr * 0.3).astype(np.uint8))
    if not show_labels:
        return blended

    draw = ImageDraw.Draw(blended)
    fnt = _get_font(14)
    for i, mask in enumerate(masks):
        color = MASK_COLORS[i % len(MASK_COLORS)]
        # bbox_* are normalized 0-1; multiply directly by the resized img dims.
        cx = int((mask.bbox_x1 + mask.bbox_x2) / 2.0 * img.width)
        cy = int((mask.bbox_y1 + mask.bbox_y2) / 2.0 * img.height)

        rad = 14
        draw.ellipse(
            [cx - rad, cy - rad, cx + rad, cy + rad],
            fill=color,
            outline=(255, 255, 255),
            width=2,
        )
        label = str(mask.mask_id)
        bbox = draw.textbbox((cx, cy), label, font=fnt)
        bw = bbox[2] - bbox[0]
        bh = bbox[3] - bbox[1]
        draw.rectangle(
            [cx - bw // 2 - 2, cy - bh // 2 - 2, cx + bw // 2 + 2, cy + bh // 2 + 2],
            fill=(0, 0, 0),
        )
        draw.text((cx - bw // 2, cy - bh // 2), label, fill=(255, 255, 255), font=fnt)

    return blended


def render_detections(
    image: Image.Image,
    detections: list[DetectionResult],
    max_size: int = 1200,
    show_scores: bool = True,
) -> Image.Image:
    """Render bounding boxes on the image."""
    img = image.convert("RGB")
    w, h = img.size
    if max(w, h) > max_size:
        ratio = max_size / max(w, h)
        img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)

    draw = ImageDraw.Draw(img)
    fnt = _get_font(14)

    for i, det in enumerate(detections):
        color = MASK_COLORS[i % len(MASK_COLORS)]
        cx, cy, bh, bw = det.cx, det.cy, det.h, det.w
        x1 = int((cx - bw / 2) * img.width)
        y1 = int((cy - bh / 2) * img.height)
        x2 = int((cx + bw / 2) * img.width)
        y2 = int((cy + bh / 2) * img.height)

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = f"{det.label} {det.score:.2f}" if show_scores else det.label
        draw.text((x1 + 4, y1 + 4), label, fill=color, font=fnt)

    return img


def get_crop(image: Image.Image, mask: MaskResult, pad: float = 0.05) -> Image.Image:
    """Extract a tight crop of the image around a mask's bounding box."""
    w, h = image.size
    x1 = max(0, int(mask.bbox_x1 * w - pad * w))
    y1 = max(0, int(mask.bbox_y1 * h - pad * h))
    x2 = min(w, int(mask.bbox_x2 * w + pad * w))
    y2 = min(h, int(mask.bbox_y2 * h + pad * h))
    return image.crop((x1, y1, x2, y2))


def compute_relations(masks: list[MaskResult]) -> dict:
    """Compute pairwise spatial relations between masks (delegates to agent_tools)."""
    if len(masks) < 2:
        return {"note": "Need at least 2 masks for pairwise relations"}
    mask_map = {m.mask_id: (m.to_dict() | {"rle": m.rle}) for m in masks}
    return _compute_relations_dict(mask_map, [m.mask_id for m in masks])


def _rle_to_binary(rle: dict, h: int, w: int) -> np.ndarray:
    from pycocotools import mask as mask_utils

    try:
        decoded = mask_utils.decode(_to_bytes_rle(rle))
    except Exception:
        return np.zeros((h, w), dtype=np.uint8)

    if decoded.shape != (h, w):
        pil = Image.fromarray(decoded.astype(np.uint8), mode="L").resize(
            (w, h), Image.NEAREST
        )
        return np.array(pil)
    return decoded.astype(np.uint8)

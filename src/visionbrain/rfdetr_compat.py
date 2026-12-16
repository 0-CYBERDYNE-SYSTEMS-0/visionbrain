"""Standalone zero-conflict Apache-2.0 RF-DETR compatibility layer.

Pure Python + NumPy + PIL — zero ``mlx``, zero ``mlx_vlm``, and zero AGPL
dependencies at import or call time.

Why this module exists
----------------------
VisionBrain's production M2 host pins ``mlx-vlm==0.6.3`` (required for SAM 3.1
and Gemma 4), whereas ``mlx_vlm.models.rfdetr`` shipped in ``mlx-vlm==0.4.4``.
Relying exclusively on ``mlx_vlm.models.rfdetr`` breaks RF-DETR checkpoint
inspection, preprocessing, config parsing, and PyTorch-to-MLX weight
sanitization whenever ``mlx_vlm`` changes or is absent in minimal CI.

This module provides:
1. :class:`RFDETRModelConfig` covering all 5 Apache-2.0 RF-DETR variants
   (``rfdetr-small``, ``rfdetr-base``, ``rfdetr-large``, ``rfdetr-seg-small``,
   ``rfdetr-seg-large``) with strict zero-AGPL / zero-PML validation.
2. :func:`sanitize_rfdetr_weights` matching ``mlx_vlm.models.rfdetr.rfdetr.Model.sanitize()``
   key-mapping, fused-QKV splitting, and Conv2d ``(O,I,H,W) -> (O,H,W,I)``
   transposition identically while guarding against double-transposing.
3. :class:`RFDETRImagePreprocessor` and :func:`preprocess_rfdetr_image`
   emitting ImageNet-normalized float32 NHWC (MLX) or NCHW (ONNX) tensors.
4. :func:`inspect_checkpoint_dir` performing header-only safetensors integrity
   verification, config/preprocessor/class-names validation, and Apache-2.0
   readiness reporting independent of ``mlx_vlm``.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import struct
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple, Union

import numpy as np
from PIL import Image

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

VALID_MODEL_TYPES: frozenset[str] = frozenset({"rf-detr", "rfdetr"})

APACHE_2_VARIANTS: frozenset[str] = frozenset(
    {
        "rfdetr-small",
        "rfdetr-base",
        "rfdetr-large",
        "rfdetr-seg-small",
        "rfdetr-seg-large",
    }
)

_DINOV2_SIZES: dict[str, dict[str, int]] = {
    "dinov2_windowed_small": {
        "hidden_size": 384,
        "num_attention_heads": 6,
        "intermediate_size": 1536,
    },
    "dinov2_windowed_base": {
        "hidden_size": 768,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
    },
    "dinov2_windowed_large": {
        "hidden_size": 1024,
        "num_attention_heads": 16,
        "intermediate_size": 4096,
    },
}

_COMMON_VARIANT_PARAMS: dict[str, Any] = {
    "model_type": "rf-detr",
    "hidden_dim": 256,
    "num_classes": 90,
    "group_detr": 13,
    "sa_nheads": 8,
    "ca_nheads": 16,
    "dec_n_points": 2,
    "two_stage": True,
    "bbox_reparam": True,
    "lite_refpoint_refine": True,
    "layer_norm": True,
    "projector_scale": ["P4"],
    "license": "Apache-2.0",
}

# Exact hyperparameters for all 5 Apache-2.0 RF-DETR checkpoints, matching
# mlx_vlm.models.rfdetr.convert.MODEL_VARIANTS and colab_distill_rfdetr.
VARIANT_CONFIGS: dict[str, dict[str, Any]] = {
    "rfdetr-small": {
        **_COMMON_VARIANT_PARAMS,
        "architecture": "rfdetr-small",
        "encoder": "dinov2_windowed_small",
        "resolution": 512,
        "dec_layers": 3,
        "num_queries": 300,
        "patch_size": 14,
        "num_windows": 4,
        "out_feature_indexes": [2, 5, 8, 11],
        "segmentation": False,
    },
    "rfdetr-base": {
        **_COMMON_VARIANT_PARAMS,
        "architecture": "rfdetr-base",
        "encoder": "dinov2_windowed_small",
        "resolution": 560,
        "dec_layers": 3,
        "num_queries": 300,
        "patch_size": 14,
        "num_windows": 4,
        "out_feature_indexes": [2, 5, 8, 11],
        "segmentation": False,
    },
    "rfdetr-large": {
        **_COMMON_VARIANT_PARAMS,
        "architecture": "rfdetr-large",
        "encoder": "dinov2_windowed_base",
        "resolution": 704,
        "dec_layers": 6,
        "num_queries": 300,
        "patch_size": 14,
        "num_windows": 4,
        "out_feature_indexes": [2, 5, 8, 11],
        "segmentation": False,
    },
    "rfdetr-seg-small": {
        **_COMMON_VARIANT_PARAMS,
        "architecture": "rfdetr-seg-small",
        "encoder": "dinov2_windowed_small",
        "resolution": 384,
        "dec_layers": 4,
        "num_queries": 100,
        "patch_size": 12,
        "num_windows": 2,
        "out_feature_indexes": [3, 6, 9, 12],
        "segmentation": True,
        "positional_encoding_size": 32,
        "seg_num_blocks": 4,
    },
    "rfdetr-seg-large": {
        **_COMMON_VARIANT_PARAMS,
        "architecture": "rfdetr-seg-large",
        "encoder": "dinov2_windowed_small",
        "resolution": 504,
        "dec_layers": 5,
        "num_queries": 300,
        "patch_size": 12,
        "num_windows": 2,
        "out_feature_indexes": [3, 6, 9, 12],
        "segmentation": True,
        "positional_encoding_size": 42,
        "seg_num_blocks": 5,
    },
}

_AGPL_RE = re.compile(r"(yolo|ultralytics|agpl|gpl)", re.IGNORECASE)
_PML_RE = re.compile(r"(?:^|[-_])(plus|xl|xlarge|2xl|2xlarge|xxl|pml)(?:$|[-_])", re.IGNORECASE)
_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024  # 100 MiB sanity cap
_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}


def validate_apache2_variant(name: str) -> str:
    """Normalize and enforce that ``name`` is one of the 5 Apache-2.0 RF-DETR variants."""
    raw = str(name or "").strip()
    if not raw:
        raise ValueError("RF-DETR variant name must not be empty")
    normalized = re.sub(r"[\s_]+", "-", raw.lower())
    if _AGPL_RE.search(normalized):
        raise ValueError(
            f"AGPL-licensed model rejected ({raw!r}): VisionBrain enforces zero-AGPL; "
            f"use one of {sorted(APACHE_2_VARIANTS)}"
        )
    if _PML_RE.search(normalized):
        raise ValueError(
            f"PML / non-Apache-2.0 RF-DETR variant rejected ({raw!r}): Plus/XL/2XL "
            f"checkpoints are NOT Apache-2.0; use one of {sorted(APACHE_2_VARIANTS)}"
        )
    if normalized not in APACHE_2_VARIANTS:
        raise ValueError(
            f"unsupported RF-DETR variant {raw!r}; expected one of {sorted(APACHE_2_VARIANTS)}"
        )
    return normalized


def is_apache2_variant(name: str) -> bool:
    """True when ``name`` maps to an allowlisted Apache-2.0 RF-DETR checkpoint."""
    try:
        validate_apache2_variant(name)
        return True
    except ValueError:
        return False


@dataclass
class RFDETRSegmentationConfig:
    """Segmentation head geometry matching ``mlx_vlm.models.rfdetr.config.SegmentationConfig``."""

    in_dim: int = 256
    num_blocks: int = 4
    bottleneck_ratio: int = 1
    downsample_ratio: int = 4

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RFDETRSegmentationConfig:
        valid_keys = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid_keys})


@dataclass
class RFDETRModelConfig:
    """Standalone RF-DETR model config compatible with ``mlx_vlm.models.rfdetr.config.ModelConfig``."""

    model_type: str = "rf-detr"
    resolution: int = 560
    hidden_dim: int = 256
    num_classes: int = 90
    num_queries: int = 300
    dec_layers: int = 3
    sa_nheads: int = 8
    ca_nheads: int = 16
    dec_n_points: int = 2
    group_detr: int = 13
    two_stage: bool = True
    bbox_reparam: bool = True
    lite_refpoint_refine: bool = True
    layer_norm: bool = True
    encoder: str = "dinov2_windowed_small"
    patch_size: int = 14
    num_windows: int = 4
    projector_scale: list[str] = field(default_factory=lambda: ["P4"])
    out_feature_indexes: list[int] = field(default_factory=lambda: [2, 5, 8, 11])
    positional_encoding_size: Optional[int] = None
    segmentation: bool = False
    seg_num_blocks: int = 4
    segmentation_config: Optional[RFDETRSegmentationConfig] = None
    window_block_indexes: Optional[list[int]] = None
    architecture: Optional[str] = None
    license: Optional[str] = None

    # Derived geometry populated in __post_init__ (mirrors mlx_vlm ModelConfig)
    backbone_hidden_size: int = field(init=False, default=384)
    backbone_num_heads: int = field(init=False, default=6)
    backbone_intermediate_size: int = field(init=False, default=1536)
    projector_in_channels: int = field(init=False, default=1536)
    transformer_num_classes: int = field(init=False, default=91)

    def __post_init__(self) -> None:
        encoder_params = _DINOV2_SIZES.get(
            self.encoder, _DINOV2_SIZES["dinov2_windowed_small"]
        )
        self.backbone_hidden_size = encoder_params["hidden_size"]
        self.backbone_num_heads = encoder_params["num_attention_heads"]
        self.backbone_intermediate_size = encoder_params["intermediate_size"]

        # Match mlx_vlm ModelConfig: HF 1-indexed feature layers (e.g. [3,6,9,12]
        # on segmentation checkpoints) convert to 0-indexed [2,5,8,11].
        num_layers = 12
        raw_indexes = [int(i) for i in self.out_feature_indexes]
        is_hf_indexed = any(idx >= num_layers for idx in raw_indexes)
        if self.window_block_indexes is None:
            global_layers = {idx for idx in raw_indexes if 0 <= idx < num_layers}
            self.window_block_indexes = [i for i in range(num_layers) if i not in global_layers]
        else:
            self.window_block_indexes = [int(i) for i in self.window_block_indexes]
        if is_hf_indexed:
            self.out_feature_indexes = [idx - 1 for idx in raw_indexes]
        else:
            self.out_feature_indexes = raw_indexes

        self.projector_in_channels = self.backbone_hidden_size * len(self.out_feature_indexes)
        self.transformer_num_classes = int(self.num_classes) + 1  # +1 for background slot

        if self.segmentation:
            if isinstance(self.segmentation_config, dict):
                self.segmentation_config = RFDETRSegmentationConfig.from_dict(
                    self.segmentation_config
                )
            elif self.segmentation_config is None:
                self.segmentation_config = RFDETRSegmentationConfig(
                    in_dim=self.hidden_dim,
                    num_blocks=self.seg_num_blocks,
                )
        elif isinstance(self.segmentation_config, dict):
            self.segmentation_config = RFDETRSegmentationConfig.from_dict(
                self.segmentation_config
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RFDETRModelConfig:
        """Construct from a ``config.json`` dict, ignoring unknown keys cleanly."""
        init_keys = {f.name for f in fields(cls) if f.init}
        filtered = {k: v for k, v in data.items() if k in init_keys}
        if "projector_scale" in filtered and isinstance(filtered["projector_scale"], tuple):
            filtered["projector_scale"] = list(filtered["projector_scale"])
        if "out_feature_indexes" in filtered and isinstance(filtered["out_feature_indexes"], tuple):
            filtered["out_feature_indexes"] = list(filtered["out_feature_indexes"])
        if "window_block_indexes" in filtered and isinstance(
            filtered["window_block_indexes"], tuple
        ):
            filtered["window_block_indexes"] = list(filtered["window_block_indexes"])
        return cls(**filtered)

    @classmethod
    def from_dir(cls, model_dir: Union[str, Path]) -> RFDETRModelConfig:
        """Load ``config.json`` from an RF-DETR checkpoint directory."""
        cfg_path = Path(model_dir).expanduser().resolve() / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"no config.json in {cfg_path.parent}")
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{cfg_path} must contain a JSON object")
        return cls.from_dict(data)

    @classmethod
    def for_variant(cls, variant: str, **overrides: Any) -> RFDETRModelConfig:
        """Build a config for one of the 5 allowlisted Apache-2.0 RF-DETR variants."""
        key = validate_apache2_variant(variant)
        merged = dict(VARIANT_CONFIGS[key])
        merged.update(overrides)
        return cls.from_dict(merged)

    def infer_variant(self) -> Optional[str]:
        """Return explicit architecture or infer the Apache-2.0 variant from geometry."""
        if self.architecture:
            raw = str(self.architecture).strip()
            if raw:
                return re.sub(r"[\s_]+", "-", raw.lower())
        sig = (bool(self.segmentation), self.encoder, int(self.resolution), int(self.dec_layers))
        for variant_name, params in VARIANT_CONFIGS.items():
            v_sig = (
                bool(params["segmentation"]),
                params["encoder"],
                int(params["resolution"]),
                int(params["dec_layers"]),
            )
            if sig == v_sig:
                return variant_name
        return None

    def to_dict(self) -> dict[str, Any]:
        """Serialize core config fields to a plain JSON-safe dictionary."""
        out: dict[str, Any] = {
            "model_type": self.model_type,
            "architecture": self.infer_variant(),
            "license": self.license,
            "resolution": self.resolution,
            "hidden_dim": self.hidden_dim,
            "num_classes": self.num_classes,
            "num_queries": self.num_queries,
            "dec_layers": self.dec_layers,
            "sa_nheads": self.sa_nheads,
            "ca_nheads": self.ca_nheads,
            "dec_n_points": self.dec_n_points,
            "group_detr": self.group_detr,
            "two_stage": self.two_stage,
            "bbox_reparam": self.bbox_reparam,
            "lite_refpoint_refine": self.lite_refpoint_refine,
            "layer_norm": self.layer_norm,
            "encoder": self.encoder,
            "patch_size": self.patch_size,
            "num_windows": self.num_windows,
            "projector_scale": list(self.projector_scale),
            "out_feature_indexes": list(self.out_feature_indexes),
            "window_block_indexes": list(self.window_block_indexes or []),
            "positional_encoding_size": self.positional_encoding_size,
            "segmentation": self.segmentation,
            "seg_num_blocks": self.seg_num_blocks,
        }
        if self.segmentation_config is not None:
            out["segmentation_config"] = {
                "in_dim": self.segmentation_config.in_dim,
                "num_blocks": self.segmentation_config.num_blocks,
                "bottleneck_ratio": self.segmentation_config.bottleneck_ratio,
                "downsample_ratio": self.segmentation_config.downsample_ratio,
            }
        return out


def _is_conv2d_key(key: str) -> bool:
    low = key.lower()
    return (
        "conv" in low
        or "spatial_features_proj" in key
        or "patch_embeddings.projection" in key
    )


def _is_already_mlx_ohwi(shape: Tuple[int, ...]) -> bool:
    """True when a 4D RF-DETR Conv2d tensor is already in MLX ``(O, kH, kW, I)`` layout.

    Every RF-DETR Conv2d layer uses square kernels (``kH == kW``) with
    ``in_channels != kH`` (patch embed ``I=3, k=12|14``; projector 1x1/3x3
    ``I>=128``; seg depthwise ``I=1, k=3``; seg 1x1 ``I=256``). Thus PyTorch
    ``(O, I, kH, kW)`` satisfies ``shape[2] == shape[3] != shape[1]``, while
    MLX ``(O, kH, kW, I)`` satisfies ``shape[1] == shape[2] != shape[3]``.
    """
    if len(shape) != 4:
        return False
    _, d1, d2, d3 = shape
    return d1 == d2 and d2 != d3


def _is_pytorch_unremapped_key(key: str) -> bool:
    return (
        key.startswith("model.")
        or "backbone.0." in key
        or ".attention.attention." in key
        or ".attention.output.dense." in key
        or ".layer_scale1.lambda1" in key
        or ".layer_scale2.lambda1" in key
        or "mask_token" in key
        or "self_attn.in_proj_weight" in key
        or "self_attn.in_proj_bias" in key
    )


def _infer_checkpoint_conv_layout(weights: Mapping[str, Any]) -> tuple[str, bool]:
    """Infer checkpoint-wide Conv2d layout across all tensors to handle ambiguous
    ``(O, k, k, k)`` shapes (e.g. ``(256, 3, 3, 3)``) without double-transposing."""
    saw_oihw = False
    saw_ohwi = False
    has_pytorch_keys = False

    for raw_k, v in weights.items():
        k = str(raw_k)
        if _is_pytorch_unremapped_key(k):
            has_pytorch_keys = True
        if getattr(v, "ndim", 0) != 4 or not _is_conv2d_key(k):
            continue
        shape = tuple(int(dim) for dim in v.shape)
        _, d1, d2, d3 = shape
        if d1 == d2 == d3:
            continue
        if _is_already_mlx_ohwi(shape):
            saw_ohwi = True
        elif d2 == d3 and d1 != d2:
            saw_oihw = True

    if saw_ohwi and not saw_oihw:
        return "mlx_ohwi", has_pytorch_keys
    if saw_oihw and not saw_ohwi:
        return "pytorch_oihw", has_pytorch_keys
    if saw_oihw and saw_ohwi:
        return "mixed", has_pytorch_keys
    # No unambiguous 4D conv tensors: use key convention to decide once-only transpose.
    return ("pytorch_oihw" if has_pytorch_keys else "mlx_ohwi"), has_pytorch_keys


def sanitize_rfdetr_weights(
    weights: Mapping[str, Any],
    *,
    source_layout: str = "auto",
) -> dict[str, Any]:
    """Convert HuggingFace/PyTorch RF-DETR weights to MLX format (idempotent).

    Matches ``mlx_vlm.models.rfdetr.rfdetr.Model.sanitize()`` across all 8
    transformation rules (prefix stripping, DINOv2/projector/attention/LayerScale
    remapping, ``mask_token`` removal, fused QKV splitting, and single
    ``(O, I, H, W) -> (O, H, W, I)`` Conv2d transposition).

    ``source_layout`` controls Conv2d transposition:
      * ``"auto"`` (default): infers checkpoint-wide layout from all 4D Conv2d
        tensors and key prefixes so already-MLX checkpoints (including ambiguous
        ``(O, k, k, k)`` shapes like ``(256, 3, 3, 3)``) are never double-transposed.
      * ``"pytorch_oihw"``: always transpose every 4D Conv2d tensor once.
      * ``"mlx_ohwi"``: never transpose 4D Conv2d tensors (key remapping only).

    Works on both ``numpy.ndarray`` and ``mlx.core.array`` mappings without
    importing ``mlx``.
    """
    if source_layout not in ("auto", "pytorch_oihw", "mlx_ohwi"):
        raise ValueError(
            f"unsupported source_layout {source_layout!r}; "
            "expected 'auto', 'pytorch_oihw', or 'mlx_ohwi'"
        )

    if source_layout == "auto":
        resolved_layout, has_pytorch_keys = _infer_checkpoint_conv_layout(weights)
    else:
        resolved_layout, has_pytorch_keys = source_layout, (source_layout == "pytorch_oihw")

    sanitized: dict[str, Any] = {}

    for k, v in weights.items():
        new_k = str(k)

        # 1. Strip model. prefix
        if new_k.startswith("model."):
            new_k = new_k[len("model.") :]

        # 2. Backbone key remapping
        new_k = new_k.replace(
            "backbone.0.encoder.encoder.embeddings.",
            "backbone.embeddings.",
        )
        new_k = new_k.replace(
            "backbone.0.encoder.encoder.encoder.layer.",
            "backbone.encoder.layers.",
        )
        new_k = new_k.replace(
            "backbone.0.encoder.encoder.layernorm.",
            "backbone.layernorm.",
        )

        # 3. Projector key remapping
        new_k = new_k.replace("backbone.0.projector.", "projector.")

        # 4. DINOv2 attention key remapping
        new_k = new_k.replace(".attention.attention.query.", ".attention.q_proj.")
        new_k = new_k.replace(".attention.attention.key.", ".attention.k_proj.")
        new_k = new_k.replace(".attention.attention.value.", ".attention.v_proj.")
        new_k = new_k.replace(".attention.output.dense.", ".attention.o_proj.")

        # 5. LayerScale: .layer_scale1.lambda1 -> .layer_scale1
        new_k = new_k.replace(".layer_scale1.lambda1", ".layer_scale1")
        new_k = new_k.replace(".layer_scale2.lambda1", ".layer_scale2")

        # 6. Skip mask_token (not needed for inference)
        if "mask_token" in new_k:
            continue

        # 7. Fused QKV split for decoder self-attention
        if "self_attn.in_proj_weight" in new_k:
            d = v.shape[1]
            base = new_k.replace("in_proj_weight", "")
            sanitized[base + "q_proj.weight"] = v[:d]
            sanitized[base + "k_proj.weight"] = v[d : 2 * d]
            sanitized[base + "v_proj.weight"] = v[2 * d :]
            continue
        if "self_attn.in_proj_bias" in new_k:
            d = v.shape[0] // 3
            base = new_k.replace("in_proj_bias", "")
            sanitized[base + "q_proj.bias"] = v[:d]
            sanitized[base + "k_proj.bias"] = v[d : 2 * d]
            sanitized[base + "v_proj.bias"] = v[2 * d :]
            continue

        # 8. Conv2d weight transposition: PyTorch (O, I, kH, kW) -> MLX (O, kH, kW, I)
        if getattr(v, "ndim", 0) == 4 and _is_conv2d_key(new_k):
            if resolved_layout == "pytorch_oihw":
                v = v.transpose(0, 2, 3, 1)
            elif resolved_layout == "mixed":
                shape = tuple(int(dim) for dim in v.shape)
                _, d1, d2, d3 = shape
                if d1 == d2 == d3:
                    if has_pytorch_keys:
                        v = v.transpose(0, 2, 3, 1)
                elif not _is_already_mlx_ohwi(shape):
                    v = v.transpose(0, 2, 3, 1)

        sanitized[new_k] = v

    return sanitized


class RFDETRImagePreprocessor:
    """Standalone image preprocessor matching ``mlx_vlm.models.rfdetr.RFDETRProcessor``."""

    def __init__(
        self,
        resolution: int = 560,
        image_mean: Tuple[float, ...] = IMAGENET_MEAN,
        image_std: Tuple[float, ...] = IMAGENET_STD,
        num_select: int = 300,
    ) -> None:
        if int(resolution) <= 0:
            raise ValueError(f"resolution must be positive, got {resolution}")
        if len(image_mean) != 3 or not all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
            for x in image_mean
        ):
            raise ValueError(f"image_mean must be 3 finite numbers, got {image_mean!r}")
        if len(image_std) != 3 or not all(
            isinstance(x, (int, float))
            and not isinstance(x, bool)
            and math.isfinite(float(x))
            and float(x) > 0.0
            for x in image_std
        ):
            raise ValueError(f"image_std must be 3 finite positive numbers, got {image_std!r}")
        self.resolution = int(resolution)
        self.image_mean = np.array(image_mean, dtype=np.float32)
        self.image_std = np.array(image_std, dtype=np.float32)
        self.num_select = int(num_select)

    @classmethod
    def from_dir(cls, model_dir: Union[str, Path]) -> RFDETRImagePreprocessor:
        """Load preprocessor settings from ``config.json`` + ``preprocessor_config.json``."""
        path = Path(model_dir).expanduser().resolve()

        resolution = 560
        model_config_path = path / "config.json"
        if model_config_path.is_file():
            mconfig = json.loads(model_config_path.read_text(encoding="utf-8"))
            if isinstance(mconfig, dict) and "resolution" in mconfig:
                resolution = int(mconfig["resolution"])

        preproc_path = path / "preprocessor_config.json"
        if preproc_path.is_file():
            pconfig = json.loads(preproc_path.read_text(encoding="utf-8"))
            if isinstance(pconfig, dict):
                img_cfg = pconfig.get("config") if isinstance(pconfig.get("config"), dict) else {}
                mean = img_cfg.get("image_mean", pconfig.get("image_mean", IMAGENET_MEAN))
                std = img_cfg.get("image_std", pconfig.get("image_std", IMAGENET_STD))
                post_cfg = pconfig.get("post_process_config")
                num_select = (
                    post_cfg.get("num_select", 300) if isinstance(post_cfg, dict) else 300
                )
                return cls(
                    resolution=resolution,
                    image_mean=tuple(float(x) for x in mean),
                    image_std=tuple(float(x) for x in std),
                    num_select=int(num_select),
                )

        return cls(resolution=resolution)

    @classmethod
    def from_pretrained(cls, path: Union[str, Path], **kwargs: Any) -> RFDETRImagePreprocessor:
        """Alias for :meth:`from_dir` matching ``mlx_vlm``'s processor API."""
        return cls.from_dir(path)

    def preprocess_image(
        self, image: Union[Image.Image, np.ndarray]
    ) -> dict[str, Any]:
        """Preprocess a PIL Image or RGB ndarray to NHWC float32 ``(1, H, W, 3)``."""
        if isinstance(image, np.ndarray):
            pil = Image.fromarray(image)
        else:
            pil = image

        orig_w, orig_h = pil.size
        rgb = pil.convert("RGB").resize((self.resolution, self.resolution), Image.BILINEAR)
        pixel_values = np.array(rgb, dtype=np.float32) / 255.0
        pixel_values = (pixel_values - self.image_mean) / self.image_std
        pixel_values = pixel_values[np.newaxis, ...]
        return {
            "pixel_values": pixel_values,
            "original_size": (orig_h, orig_w),
        }

    def preprocess_bgr(self, bgr: np.ndarray) -> dict[str, Any]:
        """Preprocess an OpenCV BGR uint8 frame to NHWC float32 ``(1, H, W, 3)``."""
        orig_h, orig_w = bgr.shape[:2]
        rgb = Image.fromarray(bgr[..., ::-1]).resize(
            (self.resolution, self.resolution), Image.BILINEAR
        )
        pixel_values = np.array(rgb, dtype=np.float32) / 255.0
        pixel_values = (pixel_values - self.image_mean) / self.image_std
        pixel_values = pixel_values[np.newaxis, ...]
        return {
            "pixel_values": pixel_values,
            "original_size": (orig_h, orig_w),
        }


def preprocess_rfdetr_image(
    image: Union[Image.Image, np.ndarray],
    resolution: int = 512,
    *,
    image_mean: Tuple[float, ...] = IMAGENET_MEAN,
    image_std: Tuple[float, ...] = IMAGENET_STD,
    layout: str = "NHWC",
) -> np.ndarray:
    """Preprocess an image into an ImageNet-normalized float32 array for MLX or ONNX.

    Returns ``(1, resolution, resolution, 3)`` float32 when ``layout="NHWC"``
    (MLX default), or ``(1, 3, resolution, resolution)`` float32 when
    ``layout="NCHW"`` (ONNX / PyTorch).
    """
    norm_layout = str(layout).upper()
    if norm_layout not in ("NHWC", "NCHW"):
        raise ValueError(f"unsupported layout {layout!r}; expected 'NHWC' or 'NCHW'")
    proc = RFDETRImagePreprocessor(
        resolution=resolution,
        image_mean=image_mean,
        image_std=image_std,
    )
    arr = proc.preprocess_image(image)["pixel_values"]
    if norm_layout == "NCHW":
        arr = np.ascontiguousarray(arr.transpose(0, 3, 1, 2))
    return arr


def read_safetensors_header(
    weights_path: Union[str, Path],
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Parse and integrity-check a ``.safetensors`` file header without loading tensor bytes."""
    path = Path(weights_path)
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"{path.name} is truncated ({file_size} bytes < 8-byte header)")

    with path.open("rb") as fh:
        len_bytes = fh.read(8)
        if len(len_bytes) != 8:
            raise ValueError(f"{path.name} truncated length prefix ({len(len_bytes)} B < 8 B)")
        header_len = struct.unpack("<Q", len_bytes)[0]
        if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(f"{path.name} has invalid safetensors header size: {header_len}")
        if 8 + header_len > file_size:
            raise ValueError(
                f"{path.name} header ({header_len} B) exceeds file size ({file_size} B)"
            )
        raw_header = fh.read(header_len)
        if len(raw_header) != header_len:
            raise ValueError(
                f"{path.name} truncated header ({len(raw_header)} B < {header_len} B)"
            )

    header = json.loads(raw_header.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"{path.name} safetensors header must be a JSON object")

    metadata_raw = header.get("__metadata__", {})
    metadata = (
        {str(k): str(v) for k, v in metadata_raw.items()}
        if isinstance(metadata_raw, dict)
        else {}
    )

    payload_bytes = file_size - 8 - header_len
    tensors: dict[str, dict[str, Any]] = {}
    intervals: list[tuple[int, int, str]] = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ValueError(f"{path.name} tensor entry {name!r} is malformed")
        dtype = info.get("dtype")
        if not isinstance(dtype, str) or dtype not in _SAFETENSORS_DTYPE_BYTES:
            raise ValueError(f"{path.name} tensor {name!r} has unsupported dtype {dtype!r}")
        offsets = info.get("data_offsets")
        shape = info.get("shape")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(x, int) and not isinstance(x, bool) for x in offsets)
        ):
            raise ValueError(f"{path.name} tensor {name!r} has invalid data_offsets")
        start, end = offsets
        if start < 0 or end < start or end > payload_bytes:
            raise ValueError(
                f"{path.name} tensor {name!r} offsets [{start}, {end}] out of bounds "
                f"(payload={payload_bytes} B)"
            )
        if not isinstance(shape, list) or not all(
            isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape
        ):
            raise ValueError(f"{path.name} tensor {name!r} has invalid shape {shape!r}")
        itemsize = _SAFETENSORS_DTYPE_BYTES[dtype]
        if (end - start) != math.prod(shape) * itemsize:
            raise ValueError(
                f"{path.name} tensor {name!r} byte length {end - start} != shape {shape} * {itemsize}"
            )
        intervals.append((start, end, name))
        tensors[name] = info

    if not tensors:
        raise ValueError(f"{path.name} contains zero tensors")

    intervals.sort(key=lambda item: (item[0], item[1]))
    prev_end = 0
    prev_name = ""
    for start, end, name in intervals:
        if prev_end > start:
            raise ValueError(
                f"{path.name} overlapping tensor offsets between {prev_name!r} "
                f"(end={prev_end}) and {name!r} (start={start})"
            )
        prev_end = end
        prev_name = name

    return tensors, metadata


def mlx_vlm_rfdetr_available() -> bool:
    """True when the installed ``mlx_vlm`` ships ``models/rfdetr/generate.py``.

    Uses ``sys.modules`` + ``importlib.util.find_spec("mlx_vlm")`` so checking
    availability NEVER imports ``mlx`` or ``mlx_vlm`` at runtime.
    """
    for mod_name in (
        "mlx_vlm",
        "mlx_vlm.models",
        "mlx_vlm.models.rfdetr",
        "mlx_vlm.models.rfdetr.generate",
    ):
        if mod_name in sys.modules and sys.modules[mod_name] is None:
            return False
    if "mlx_vlm.models.rfdetr.generate" in sys.modules:
        return True
    try:
        spec = importlib.util.find_spec("mlx_vlm")
    except (ImportError, ValueError):
        return False
    if spec is None or not spec.submodule_search_locations:
        return False
    return any(
        (Path(loc) / "models" / "rfdetr" / "generate.py").is_file()
        for loc in spec.submodule_search_locations
    )


def _detect_weight_layout(tensors: Mapping[str, dict[str, Any]]) -> str:
    saw_oihw = False
    saw_ohwi = False
    for key, info in tensors.items():
        shape = tuple(int(d) for d in info.get("shape", ()))
        if len(shape) != 4 or not _is_conv2d_key(key):
            continue
        _, d1, d2, d3 = shape
        if d1 == d2 == d3:
            continue
        if _is_already_mlx_ohwi(shape):
            saw_ohwi = True
        elif d2 == d3 and d1 != d2:
            saw_oihw = True
    if saw_oihw and saw_ohwi:
        return "mixed"
    if saw_oihw:
        return "pytorch_oihw"
    if saw_ohwi:
        return "mlx_ohwi"
    return "unknown"


@dataclass
class CheckpointInspection:
    """Structured inspection result for an RF-DETR MLX checkpoint directory."""

    model_dir: str
    valid: bool
    apache2_ready: bool
    variant: Optional[str] = None
    config: Optional[RFDETRModelConfig] = None
    class_names: Optional[list[str]] = None
    num_classes: int = 0
    resolution: int = 0
    segmentation: bool = False
    tensor_count: int = 0
    weight_layout: str = "unknown"
    mlx_vlm_available: bool = False
    backend: str = "standalone_compat"
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_dir": self.model_dir,
            "valid": self.valid,
            "apache2_ready": self.apache2_ready,
            "variant": self.variant,
            "config": self.config.to_dict() if self.config is not None else None,
            "class_names": list(self.class_names) if self.class_names is not None else None,
            "num_classes": self.num_classes,
            "resolution": self.resolution,
            "segmentation": self.segmentation,
            "tensor_count": self.tensor_count,
            "weight_layout": self.weight_layout,
            "mlx_vlm_available": self.mlx_vlm_available,
            "backend": self.backend,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def inspect_checkpoint_dir(model_dir: Union[str, Path]) -> CheckpointInspection:
    """Validate an RF-DETR checkpoint directory without requiring ``mlx_vlm``.

    Checks ``model.safetensors`` (header & byte-bound integrity), ``config.json``,
    ``preprocessor_config.json``, optional flat-list ``class_names.json``, and
    Apache-2.0 variant / license compliance.
    """
    path = Path(model_dir).expanduser().resolve()
    mlx_ok = mlx_vlm_rfdetr_available()
    backend = "mlx_vlm" if mlx_ok else "standalone_compat"

    errors: list[str] = []
    warnings: list[str] = []
    config: Optional[RFDETRModelConfig] = None
    variant: Optional[str] = None
    class_names: Optional[list[str]] = None
    tensor_count = 0
    weight_layout = "unknown"
    has_seg_weights = False
    license_ok = True

    if not path.is_dir():
        return CheckpointInspection(
            model_dir=str(path),
            valid=False,
            apache2_ready=False,
            mlx_vlm_available=mlx_ok,
            backend=backend,
            errors=[f"checkpoint directory does not exist: {path}"],
        )

    # 1. model.safetensors (required + header integrity check)
    weights_path = path / "model.safetensors"
    if not weights_path.is_file():
        errors.append("missing required file: model.safetensors")
    else:
        try:
            tensors, metadata = read_safetensors_header(weights_path)
            tensor_count = len(tensors)
            weight_layout = _detect_weight_layout(tensors)
            has_seg_weights = any("segmentation_head." in k for k in tensors)
            if weight_layout == "mixed":
                errors.append(
                    "model.safetensors mixes PyTorch OIHW and MLX OHWI Conv2d layouts"
                )
            if metadata.get("format") == "mlx" and weight_layout == "pytorch_oihw":
                warnings.append(
                    "safetensors metadata declares format='mlx' while Conv2d weights are PyTorch OIHW"
                )
            elif metadata.get("format") != "mlx" and weight_layout == "mlx_ohwi":
                warnings.append(
                    "Conv2d weights are already MLX OHWI without metadata format='mlx'; "
                    "mlx_vlm.utils.load_model() would double-transpose unless loaded via sanitize_rfdetr_weights()"
                )
        except Exception as exc:
            errors.append(f"invalid model.safetensors: {exc}")

    # 2. config.json (required)
    config_path = path / "config.json"
    if not config_path.is_file():
        errors.append("missing required file: config.json")
    else:
        try:
            raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
            if not isinstance(raw_cfg, dict):
                errors.append("config.json must be a JSON object")
            else:
                model_type = str(raw_cfg.get("model_type", "")).strip().lower()
                if model_type not in VALID_MODEL_TYPES:
                    errors.append(
                        f"config.json model_type {model_type!r} is not RF-DETR "
                        f"(expected one of {sorted(VALID_MODEL_TYPES)})"
                    )
                config = RFDETRModelConfig.from_dict(raw_cfg)
                variant = config.infer_variant()

                # License & variant compliance check (zero-AGPL / zero-PML)
                declared_license = str(raw_cfg.get("license") or "").strip()
                if declared_license and _AGPL_RE.search(declared_license):
                    license_ok = False
                    errors.append(f"non-Apache-2.0 license rejected: {declared_license!r}")
                elif declared_license and _PML_RE.search(declared_license):
                    license_ok = False
                    errors.append(f"PML license rejected: {declared_license!r}")
                elif declared_license and "apache" not in declared_license.lower():
                    license_ok = False
                    errors.append(
                        f"license {declared_license!r} is not Apache-2.0"
                    )

                if variant is not None:
                    try:
                        variant = validate_apache2_variant(variant)
                    except ValueError as exc:
                        license_ok = False
                        errors.append(str(exc))
                else:
                    license_ok = False
                    warnings.append(
                        "could not match config geometry to one of the 5 Apache-2.0 RF-DETR variants"
                    )
        except Exception as exc:
            errors.append(f"invalid config.json: {exc}")

    # 3. preprocessor_config.json (required)
    preproc_path = path / "preprocessor_config.json"
    if not preproc_path.is_file():
        errors.append("missing required file: preprocessor_config.json")
    else:
        try:
            raw_preproc = json.loads(preproc_path.read_text(encoding="utf-8"))
            if not isinstance(raw_preproc, dict):
                errors.append("preprocessor_config.json must be a JSON object")
            else:
                img_cfg = (
                    raw_preproc.get("config")
                    if isinstance(raw_preproc.get("config"), dict)
                    else {}
                )
                mean = img_cfg.get("image_mean", raw_preproc.get("image_mean"))
                std = img_cfg.get("image_std", raw_preproc.get("image_std"))
                if mean is not None and (
                    not isinstance(mean, list)
                    or len(mean) != 3
                    or not all(
                        isinstance(x, (int, float))
                        and not isinstance(x, bool)
                        and math.isfinite(float(x))
                        for x in mean
                    )
                ):
                    errors.append(
                        "preprocessor_config.json image_mean must be a 3-element list of finite numbers"
                    )
                if std is not None and (
                    not isinstance(std, list)
                    or len(std) != 3
                    or not all(
                        isinstance(x, (int, float))
                        and not isinstance(x, bool)
                        and math.isfinite(float(x))
                        and float(x) > 0.0
                        for x in std
                    )
                ):
                    errors.append(
                        "preprocessor_config.json image_std must be a 3-element list of finite numbers > 0"
                    )
        except Exception as exc:
            errors.append(f"invalid preprocessor_config.json: {exc}")

    # 4. Optional class_names.json (must be flat JSON list[str] when present)
    names_path = path / "class_names.json"
    if names_path.is_file():
        try:
            parsed_names = json.loads(names_path.read_text(encoding="utf-8"))
            if not isinstance(parsed_names, list) or not all(
                isinstance(n, str) for n in parsed_names
            ):
                errors.append("class_names.json must be a flat JSON list of strings")
            elif not parsed_names:
                errors.append("class_names.json must not be empty")
            else:
                class_names = parsed_names
        except Exception as exc:
            errors.append(f"invalid class_names.json: {exc}")

    # Cross-check segmentation config vs weight presence
    if config is not None and tensor_count > 0:
        if config.segmentation and not has_seg_weights:
            warnings.append(
                "config.json enables segmentation=True but model.safetensors has no segmentation_head weights"
            )
        elif not config.segmentation and has_seg_weights:
            warnings.append(
                "model.safetensors contains segmentation_head weights while config.json has segmentation=False"
            )

    valid = len(errors) == 0
    apache2_ready = valid and license_ok and (variant in APACHE_2_VARIANTS)
    num_classes = (
        len(class_names)
        if class_names is not None
        else (config.num_classes if config is not None else 0)
    )
    resolution = config.resolution if config is not None else 0
    segmentation = config.segmentation if config is not None else False

    return CheckpointInspection(
        model_dir=str(path),
        valid=valid,
        apache2_ready=apache2_ready,
        variant=variant,
        config=config,
        class_names=class_names,
        num_classes=num_classes,
        resolution=resolution,
        segmentation=segmentation,
        tensor_count=tensor_count,
        weight_layout=weight_layout,
        mlx_vlm_available=mlx_ok,
        backend=backend,
        errors=errors,
        warnings=warnings,
    )


__all__ = [
    "APACHE_2_VARIANTS",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "VALID_MODEL_TYPES",
    "VARIANT_CONFIGS",
    "CheckpointInspection",
    "RFDETRImagePreprocessor",
    "RFDETRModelConfig",
    "RFDETRSegmentationConfig",
    "inspect_checkpoint_dir",
    "is_apache2_variant",
    "mlx_vlm_rfdetr_available",
    "preprocess_rfdetr_image",
    "read_safetensors_header",
    "sanitize_rfdetr_weights",
    "validate_apache2_variant",
]

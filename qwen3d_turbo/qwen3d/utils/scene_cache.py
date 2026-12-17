"""Explicit, caller-owned frozen-vision state for a resident inference scene."""

from dataclasses import dataclass
import weakref

import torch


def _signature(value):
    if isinstance(value, torch.Tensor):
        try:
            version = value._version
        except RuntimeError:  # Inference tensors have no mutation counter.
            version = None
        # A dead weak reference distinguishes a recycled Python id without keeping
        # replaced inputs or old model parameters alive in the prepared scene.
        return (id(value), version, tuple(value.shape), value.dtype, value.device, weakref.ref(value))
    if isinstance(value, (list, tuple)):
        return tuple(_signature(item) for item in value)
    return value


def visual_signature(sample):
    return tuple(_signature(sample.get(key)) for key in (
        "images", "qwen_pixel_values", "qwen_grid_thw", "qwen_fcs", "new_h", "new_w",
    ))


def visual_weight_signature(model):
    return tuple(_signature(tensor) for tensor in (
        *model.visual.parameters(), *model.visual.buffers(),
    ))


def visual_execution_signature(model):
    """Settings that can change frozen visual features without changing weights."""
    device_type = model.device.type
    return (
        model.visual.training,
        getattr(getattr(model.visual, "config", None), "_attn_implementation", None),
        model.cfg.CACHE_QWEN_FEATURES,
        torch.is_autocast_enabled(device_type),
        torch.get_autocast_dtype(device_type),
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cuda.flash_sdp_enabled(),
        torch.backends.cuda.mem_efficient_sdp_enabled(),
        torch.backends.cuda.math_sdp_enabled(),
        torch.backends.cuda.cudnn_sdp_enabled(),
        torch.are_deterministic_algorithms_enabled(),
    )


@dataclass(frozen=True)
class PreparedVisualScene:
    owner: weakref.ReferenceType
    revision: object
    signature: tuple
    weight_signature: tuple
    execution_signature: tuple
    features: torch.Tensor
    image_grid_thw: object

    def validate(self, model, sample):
        if self.owner() is not model or self.revision is not model._prepared_scene_revision:
            raise ValueError("Prepared scene belongs to another model or stale weights; call prepare_scene again")
        if self.signature != visual_signature(sample):
            raise ValueError("Scene images/preprocessing changed; call prepare_scene again")
        if self.weight_signature != visual_weight_signature(model):
            raise ValueError("Visual weights changed or buffers changed; call prepare_scene again")
        if self.execution_signature != visual_execution_signature(model):
            raise ValueError("Visual execution settings changed; call prepare_scene again")
        if self.features.device != model.device or self.features.dtype != model.qwen_model.dtype:
            raise ValueError("Prepared scene device/dtype changed; call prepare_scene again")

"""Explicit inference-only accuracy/runtime tradeoffs; reference defaults are inert."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class InferenceOptions:
    fast_decoder_attention: bool = False
    scene_voxel_size: float = 0.0
    ghost_voxel_size: float = 0.02
    max_scene_tokens: int = 0
    grounding_topk: int = 0

    def __post_init__(self):
        if not math.isfinite(self.scene_voxel_size) or self.scene_voxel_size < 0:
            raise ValueError('INFERENCE.SCENE_VOXEL_SIZE must be finite and nonnegative')
        if not math.isfinite(self.ghost_voxel_size) or self.ghost_voxel_size <= 0:
            raise ValueError('INFERENCE.GHOST_VOXEL_SIZE must be finite and positive')
        if type(self.max_scene_tokens) is not int or self.max_scene_tokens < 0:
            raise ValueError('INFERENCE.MAX_SCENE_TOKENS must be a nonnegative integer')
        if type(self.grounding_topk) is not int or self.grounding_topk < 0:
            raise ValueError('INFERENCE.GROUNDING_TOPK must be a nonnegative integer')

    @property
    def reduces_scene(self):
        return self.scene_voxel_size > 0 or self.max_scene_tokens > 0


def get_inference_options(cfg, training=False):
    if training:
        return InferenceOptions()
    options = cfg.INFERENCE
    return InferenceOptions(options.FAST_DECODER_ATTENTION, options.SCENE_VOXEL_SIZE,
                            options.GHOST_VOXEL_SIZE, options.MAX_SCENE_TOKENS,
                            getattr(options, 'GROUNDING_TOPK', 0))


def uniform_token_indices(count, cap, device):
    """Uniform thinning in the existing sorted voxel order; no change when disabled."""
    if cap <= 0 or count <= cap:
        return None
    import torch
    return torch.linspace(0, count - 1, cap, device=device).round().long()

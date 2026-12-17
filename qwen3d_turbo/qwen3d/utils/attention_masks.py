"""Exact compact attention biases for inference prompts without answer tokens."""
import torch


def unpadded_prompt_bias(padding_mask, answer_start, dtype):
    """Return a broadcast zero bias only when every attention pair is allowed.

    A complete, unpadded prompt with no answer tokens has identical mask rows.
    Keep a non-None additive bias so the existing SDPA path remains noncausal.
    Return None for padding or answer tokens; the caller retains its full mask.
    """
    length = padding_mask.shape[-1]
    if not bool((answer_start >= length).all()) or not bool(padding_mask.bool().all()):
        return None
    return torch.zeros((1, 1, 1, length), dtype=dtype, device=padding_mask.device)

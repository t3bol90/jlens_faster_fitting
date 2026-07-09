# Copyright 2026 Toan Doan
# SPDX-License-Identifier: Apache-2.0
"""The whole promise of this package: same numbers, fewer launches.

These run on CPU, which exercises the eager path and the fallback. Graph
capture needs CUDA and is covered by ``test_cuda_graph.py``.
"""

import pytest
import torch
from jlens.fitting import jacobian_for_prompt as reference

from jlens_faster_fitting import jacobian_for_prompt as fast

from .tiny import TinyDecoder

PROMPT = "The quick brown fox jumps over the lazy dog. " * 4


def build_model(n_layers=6, d_model=16):
    torch.manual_seed(0)
    model = TinyDecoder(n_layers=n_layers, d_model=d_model)

    # The recorder's start_graph_at must root the autograd graph by itself.
    for param in model.parameters():
        param.requires_grad_(False)

    return model


@pytest.mark.parametrize("dim_batch", [3, 4, 16])
def test_bitwise_identity(dim_batch):
    """dim_batch 4 and 16 divide d_model; 3 leaves a ragged final pass."""
    model = build_model()
    source_layers = list(range(model.n_layers - 1))

    kwargs = dict(dim_batch=dim_batch, max_seq_len=64, skip_first=4)
    ref_jacobians, ref_seq_len, ref_valid = reference(
        model, PROMPT, source_layers, **kwargs
    )
    fast_jacobians, fast_seq_len, fast_valid = fast(
        model, PROMPT, source_layers, **kwargs
    )

    assert (ref_seq_len, ref_valid) == (fast_seq_len, fast_valid)
    assert list(ref_jacobians) == list(fast_jacobians)

    for layer, ref_jacobian in ref_jacobians.items():
        fast_jacobian = fast_jacobians[layer]
        assert fast_jacobian.dtype == torch.float32
        assert fast_jacobian.device.type == "cpu"
        assert torch.equal(ref_jacobian, fast_jacobian), f"layer {layer} differs"


def test_cuda_graph_flag_is_inert_without_cuda():
    """cuda_graph=True must degrade to the eager loop, not raise."""
    model = build_model()

    graphed, _, _ = fast(model, PROMPT, [0, 1], dim_batch=4, max_seq_len=64)
    eager, _, _ = fast(
        model, PROMPT, [0, 1], dim_batch=4, max_seq_len=64, cuda_graph=False
    )

    for layer in graphed:
        assert torch.equal(graphed[layer], eager[layer])


def test_target_layer_and_negative_indices_match_reference():
    model = build_model()
    kwargs = dict(target_layer=-2, dim_batch=4, max_seq_len=64)

    ref_jacobians, _, _ = reference(model, PROMPT, [-6, -5], **kwargs)
    fast_jacobians, _, _ = fast(model, PROMPT, [-6, -5], **kwargs)

    assert list(ref_jacobians) == list(fast_jacobians) == [0, 1]

    for layer in ref_jacobians:
        assert torch.equal(ref_jacobians[layer], fast_jacobians[layer])


def test_validation_errors_match_reference():
    """Upstream's validators are reused, so rejections stay identical."""
    model = build_model()

    with pytest.raises(ValueError, match="too short"):
        fast(model, "x", [0], dim_batch=4, max_seq_len=64)

    with pytest.raises(ValueError, match="out of range"):
        fast(model, PROMPT, [0, 99], dim_batch=4, max_seq_len=64)

    with pytest.raises(ValueError, match="must all be < target_layer"):
        fast(model, PROMPT, [5], target_layer=5, dim_batch=4, max_seq_len=64)

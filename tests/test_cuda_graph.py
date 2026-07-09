# Copyright 2026 Toan Doan
# SPDX-License-Identifier: Apache-2.0
"""Capture path. Skipped without CUDA, so CI on CPU proves nothing here."""

import logging

import pytest
import torch
from jlens.fitting import jacobian_for_prompt as reference

from jlens_faster_fitting import jacobian_for_prompt as fast

from .tiny import TinyDecoder

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="cuda graph capture requires cuda"
)

PROMPT = "The quick brown fox jumps over the lazy dog. " * 4


def build_model(n_layers=6, d_model=16):
    torch.manual_seed(0)
    model = TinyDecoder(n_layers=n_layers, d_model=d_model).to("cuda")

    for param in model.parameters():
        param.requires_grad_(False)

    return model


def test_replay_is_bitwise_identical(caplog):
    """d_model 16 / dim_batch 4 gives 4 passes: one captured, three replayed."""
    model = build_model()
    source_layers = list(range(model.n_layers - 1))
    kwargs = dict(dim_batch=4, max_seq_len=64, skip_first=4)

    ref_jacobians, _, _ = reference(model, PROMPT, source_layers, **kwargs)

    with caplog.at_level(logging.WARNING, logger="jlens_faster_fitting.fitting"):
        fast_jacobians, _, _ = fast(model, PROMPT, source_layers, **kwargs)

    # Equality alone would also pass if capture silently fell back to eager.
    assert "falling back" not in caplog.text

    for layer, ref_jacobian in ref_jacobians.items():
        assert torch.equal(ref_jacobian, fast_jacobians[layer]), f"layer {layer}"


def test_ragged_dim_batch_skips_capture(caplog):
    """dim_batch must divide d_model to capture; 3 does not, so run eager."""
    model = build_model()
    kwargs = dict(dim_batch=3, max_seq_len=64, skip_first=4)

    ref_jacobians, _, _ = reference(model, PROMPT, [0, 1], **kwargs)

    with caplog.at_level(logging.WARNING, logger="jlens_faster_fitting.fitting"):
        fast_jacobians, _, _ = fast(model, PROMPT, [0, 1], **kwargs)

    # Declined before capture, so nothing failed and nothing warned.
    assert "falling back" not in caplog.text

    for layer, ref_jacobian in ref_jacobians.items():
        assert torch.equal(ref_jacobian, fast_jacobians[layer]), f"layer {layer}"


def test_cuda_graph_disabled_matches_captured():
    model = build_model()
    kwargs = dict(dim_batch=4, max_seq_len=64, skip_first=4)

    captured, _, _ = fast(model, PROMPT, [0, 1], **kwargs)
    eager, _, _ = fast(model, PROMPT, [0, 1], cuda_graph=False, **kwargs)

    for layer in captured:
        assert torch.equal(captured[layer], eager[layer])

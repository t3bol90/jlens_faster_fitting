# Copyright 2026 Toan Doan
# SPDX-License-Identifier: Apache-2.0
# Portions derived from jlens.fitting, Copyright 2026 Anthropic PBC.
"""Numerics-identical, faster ``jacobian_for_prompt``."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from contextlib import nullcontext
from math import ceil

import torch

# Upstream's validators are reused rather than reimplemented, so layer
# resolution, bounds checks and error messages stay identical to the reference.
from jlens.fitting import (
    SKIP_FIRST_N_POSITIONS,
    _check_layer_indices,
    valid_position_mask,
)
from jlens.hooks import ActivationRecorder

__all__ = ["jacobian_for_prompt"]

logger = logging.getLogger(__name__)

# torch.AcceleratorError arrives in torch 2.9 and subclasses RuntimeError, but
# name it explicitly so the intent survives a future reparenting.
CAPTURE_ERRORS: tuple[type[BaseException], ...] = (
    RuntimeError,
    *((torch.AcceleratorError,) if hasattr(torch, "AcceleratorError") else ()),
)


def jacobian_for_prompt(
    model,
    prompt: str,
    source_layers: Sequence[int],
    *,
    target_layer: int | None = None,
    dim_batch: int = 8,
    max_seq_len: int = 128,
    skip_first: int = SKIP_FIRST_N_POSITIONS,
    cuda_graph: bool = True,
) -> tuple[dict[int, torch.Tensor], int, int]:
    """Compute the per-layer Jacobian estimator ``J_l`` for one prompt.

    Signature and return convention match :func:`jlens.fitting.jacobian_for_prompt`,
    with one addition: ``cuda_graph`` (default ``True``) captures the pass loop
    as a CUDA graph and replays it. Capture requires CUDA, a single device
    holding every recorded activation, and ``dim_batch`` dividing ``d_model``;
    otherwise the eager loop runs. Either way the result is bitwise identical to
    the reference.

    Returns:
        ``(jacobians, seq_len, n_valid_positions)``. ``jacobians`` maps each
        source layer to a ``[d_model, d_model]`` fp32 CPU tensor.
    """
    n_layers, d_model = model.n_layers, model.d_model
    source_layers, target_layer = _check_layer_indices(
        source_layers, target_layer, n_layers
    )

    input_ids = model.encode(prompt, max_length=max_seq_len)
    seq_len = input_ids.shape[1]
    position_mask = valid_position_mask(seq_len, skip_first=skip_first)
    n_valid_positions = int(position_mask.sum())

    n_passes = ceil(d_model / dim_batch)

    # Autograd replays each backward node on the stream its forward op ran on,
    # and capture may not depend on the legacy default stream. So when graphing,
    # the whole prompt — forward included — runs on the stream we capture on.
    # Below three passes, two warmups plus a capture cost more than they save.
    want_graph = cuda_graph and torch.cuda.is_available() and n_passes > 2

    fit_stream = torch.cuda.Stream() if want_graph else None

    if fit_stream is not None:
        fit_stream.wait_stream(torch.cuda.current_stream())
        stream_context = torch.cuda.stream(fit_stream)
    else:
        stream_context = nullcontext()

    recorder = ActivationRecorder(
        model.layers,
        at=[*source_layers, target_layer],
        start_graph_at=min(source_layers),
    )

    with recorder, torch.enable_grad(), stream_context:
        # One forward on the prompt replicated dim_batch times. The retained
        # graph is reused for every backward pass below.
        model.forward(input_ids.expand(dim_batch, -1))

        target_act = recorder.activations[target_layer]
        source_acts = [recorder.activations[layer] for layer in source_layers]

        device = target_act.device
        valid_positions = position_mask.nonzero(as_tuple=True)[0].to(device)
        batch_indices = torch.arange(dim_batch, device=device)
        cotangent = torch.zeros_like(target_act)

        # fp32 accumulator per layer, on that layer's own device: one D2H copy
        # per layer at the end instead of one per (layer, pass). Position
        # indices are hoisted out of the loop for the same reason.
        jacobians = {
            layer: torch.zeros(d_model, d_model, dtype=torch.float32, device=act.device)
            for layer, act in zip(source_layers, source_acts, strict=True)
        }
        positions = {
            layer: valid_positions.to(act.device)
            for layer, act in zip(source_layers, source_acts, strict=True)
        }

        def run_pass(dim_start: int, *, retain_graph: bool) -> None:
            n_dims = min(dim_batch, d_model - dim_start)

            # One-hot cotangent at dim (dim_start + b) for batch element b, at
            # every valid target position. Yields rows dim_start..+n of J_l.
            cotangent.zero_()
            cotangent[
                batch_indices[:n_dims, None],
                valid_positions[None, :],
                dim_start + batch_indices[:n_dims, None],
            ] = 1.0

            grads = torch.autograd.grad(
                outputs=target_act,
                inputs=source_acts,
                grad_outputs=cotangent,
                retain_graph=retain_graph,
            )

            for layer, grad in zip(source_layers, grads, strict=True):
                rows = grad[:n_dims, positions[layer], :].float().mean(dim=1)
                jacobians[layer][dim_start : dim_start + n_dims, :] = rows

        def run_graphed() -> None:
            # Pass 0 runs twice before capture: the first selects cublas/cudnn
            # algorithms, the second rewrites bitwise-identical rows. Capture
            # must observe steady state, and its own rows are pass 0's.
            run_pass(0, retain_graph=True)
            run_pass(0, retain_graph=True)

            dim_start = torch.zeros((), dtype=torch.long, device=device)
            one = torch.ones((), dtype=cotangent.dtype, device=device)

            graph = torch.cuda.CUDAGraph()

            with torch.cuda.graph(graph, stream=fit_stream):
                cotangent.zero_()

                # The only thing a replay varies. Kept on device: a scalar fill
                # inside a captured region cannot come from a host value.
                dims = dim_start + batch_indices

                cotangent[
                    batch_indices[:, None], valid_positions[None, :], dims[:, None]
                ] = one

                grads = torch.autograd.grad(
                    outputs=target_act,
                    inputs=source_acts,
                    grad_outputs=cotangent,
                    retain_graph=True,
                )

                for layer, grad in zip(source_layers, grads, strict=True):
                    rows = grad[:, positions[layer], :].float().mean(dim=1)
                    jacobians[layer].index_copy_(0, dims, rows)

            for start in range(dim_batch, d_model, dim_batch):
                dim_start.fill_(start)
                graph.replay()

            torch.cuda.synchronize(device)

        # The captured region writes all dim_batch rows unconditionally, so a
        # ragged final pass would run off the end of the accumulator.
        devices = {act.device for act in source_acts} | {device}
        graphable = (
            want_graph
            and target_act.is_cuda
            and len(devices) == 1
            and d_model % dim_batch == 0
        )

        if graphable:
            try:
                run_graphed()
            except CAPTURE_ERRORS as err:
                logger.warning(
                    "cuda graph capture failed (%s), falling back to eager", err
                )
                graphable = False

        # Also the recovery path: the eager loop rewrites every row, so a
        # partially populated accumulator from a failed capture is overwritten.
        if not graphable:
            for pass_idx, dim_start in enumerate(range(0, d_model, dim_batch)):
                run_pass(dim_start, retain_graph=pass_idx < n_passes - 1)

    if fit_stream is not None:
        torch.cuda.current_stream().wait_stream(fit_stream)

    jacobians = {layer: jacobian.cpu() for layer, jacobian in jacobians.items()}
    return jacobians, seq_len, n_valid_positions

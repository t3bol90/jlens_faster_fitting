# Copyright 2026 Toan Doan
# SPDX-License-Identifier: Apache-2.0
"""Redirect ``jlens`` at the fast implementation.

``jlens.fit`` resolves ``jacobian_for_prompt`` as a module global at call time,
so rebinding that global redirects the entire fitting loop — checkpointing,
resume and merge included — with no other changes.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import partial

import jlens
import jlens.fitting

from jlens_faster_fitting.fitting import jacobian_for_prompt

__all__ = ["enable", "disable", "patched"]

_original = None


def _install(fn) -> None:
    # jlens/__init__.py re-exports jacobian_for_prompt by value, so the two
    # bindings are independent; leaving the top-level one stale would make
    # `jlens.jacobian_for_prompt` and `jlens.fit` disagree on the implementation.
    jlens.fitting.jacobian_for_prompt = fn
    jlens.jacobian_for_prompt = fn


def _implementation(*, cuda_graph: bool):
    return (
        jacobian_for_prompt
        if cuda_graph
        else partial(jacobian_for_prompt, cuda_graph=False)
    )


def enable(*, cuda_graph: bool = True) -> None:
    """Point ``jlens.fit`` at the fast ``jacobian_for_prompt``.

    ``cuda_graph = False`` keeps the device-side accumulation but skips graph
    capture, which is the useful setting when a model's backward refuses to
    capture and the fallback warning is noise.
    """
    global _original

    # Re-entrant enable() must not record an already-patched global as the
    # original, or disable() would restore the fast implementation.
    if _original is None:
        _original = jlens.fitting.jacobian_for_prompt

    _install(_implementation(cuda_graph=cuda_graph))


def disable() -> None:
    """Restore the reference implementation. A no-op if not enabled."""
    global _original

    if _original is None:
        return

    _install(_original)
    _original = None


@contextmanager
def patched(*, cuda_graph: bool = True):
    """Scope the patch to a block, restoring the previous binding on exit."""
    previous_fitting = jlens.fitting.jacobian_for_prompt
    previous_top_level = jlens.jacobian_for_prompt
    _install(_implementation(cuda_graph=cuda_graph))

    try:
        yield
    finally:
        jlens.fitting.jacobian_for_prompt = previous_fitting
        jlens.jacobian_for_prompt = previous_top_level

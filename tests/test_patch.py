# Copyright 2026 Toan Doan
# SPDX-License-Identifier: Apache-2.0
"""enable() has to redirect jlens.fit without disturbing anything else."""

from functools import partial

import jlens
import jlens.fitting
import pytest
import torch

import jlens_faster_fitting
from jlens_faster_fitting import disable, enable, jacobian_for_prompt, patched

from .tiny import TinyDecoder

PROMPTS = ["abcdefghij " * 5, "klmnopqrst " * 5]


@pytest.fixture(autouse=True)
def restore():
    """A leaked patch would silently rewrite every later test's expectations."""
    reference = jlens.fitting.jacobian_for_prompt

    yield

    disable()
    assert jlens.fitting.jacobian_for_prompt is reference


def test_enable_rebinds_both_names():
    reference = jlens.fitting.jacobian_for_prompt

    enable()

    # jlens/__init__.py re-exports by value, so both bindings must move.
    assert jlens.fitting.jacobian_for_prompt is jacobian_for_prompt
    assert jlens.jacobian_for_prompt is jacobian_for_prompt

    disable()

    assert jlens.fitting.jacobian_for_prompt is reference
    assert jlens.jacobian_for_prompt is reference


def test_enable_is_reentrant():
    """A second enable() must not record the patch as the original."""
    reference = jlens.fitting.jacobian_for_prompt

    enable()
    enable(cuda_graph=False)
    disable()

    assert jlens.fitting.jacobian_for_prompt is reference


def test_disable_without_enable_is_noop():
    reference = jlens.fitting.jacobian_for_prompt

    disable()

    assert jlens.fitting.jacobian_for_prompt is reference


def test_enable_without_cuda_graph_binds_the_flag():
    enable(cuda_graph=False)

    patched_fn = jlens.fitting.jacobian_for_prompt

    assert isinstance(patched_fn, partial)
    assert patched_fn.func is jacobian_for_prompt
    assert patched_fn.keywords == {"cuda_graph": False}


def test_patched_context_manager_restores_on_error():
    reference = jlens.fitting.jacobian_for_prompt

    with pytest.raises(ZeroDivisionError):
        with patched():
            assert jlens.fitting.jacobian_for_prompt is jacobian_for_prompt
            raise ZeroDivisionError

    assert jlens.fitting.jacobian_for_prompt is reference


def test_patched_context_manager_nests():
    reference = jlens.fitting.jacobian_for_prompt

    with patched():
        assert jlens.fitting.jacobian_for_prompt is jacobian_for_prompt
        assert jlens.jacobian_for_prompt is jacobian_for_prompt

        with patched(cuda_graph=False):
            patched_fn = jlens.fitting.jacobian_for_prompt
            assert isinstance(patched_fn, partial)
            assert patched_fn.func is jacobian_for_prompt
            assert jlens.jacobian_for_prompt is patched_fn

        assert jlens.fitting.jacobian_for_prompt is not reference
        assert jlens.jacobian_for_prompt is not reference

    assert jlens.fitting.jacobian_for_prompt is reference
    assert jlens.jacobian_for_prompt is reference


def test_patched_context_manager_preserves_manual_enable():
    enable()

    with patched(cuda_graph=False):
        patched_fn = jlens.fitting.jacobian_for_prompt
        assert isinstance(patched_fn, partial)
        assert patched_fn.func is jacobian_for_prompt
        assert jlens.jacobian_for_prompt is patched_fn

    assert jlens.fitting.jacobian_for_prompt is jacobian_for_prompt
    assert jlens.jacobian_for_prompt is jacobian_for_prompt


def test_fit_under_patch_matches_reference_fit():
    """The whole point: jlens.fit's output must not move."""
    torch.manual_seed(0)
    model = TinyDecoder(n_layers=4, d_model=8)
    kwargs = dict(source_layers=[0, 1, 2], dim_batch=4, max_seq_len=64)

    expected = jlens.fit(model, PROMPTS, **kwargs)

    with patched():
        actual = jlens.fit(model, PROMPTS, **kwargs)

    assert actual.n_prompts == expected.n_prompts
    assert actual.source_layers == expected.source_layers

    for layer in expected.source_layers:
        assert torch.equal(actual.jacobians[layer], expected.jacobians[layer])


def test_public_surface():
    assert set(jlens_faster_fitting.__all__) == {
        "disable",
        "enable",
        "jacobian_for_prompt",
        "patched",
    }

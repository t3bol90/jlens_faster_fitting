# Copyright 2026 Toan Doan
# SPDX-License-Identifier: Apache-2.0
"""A faster, numerics-identical drop-in for ``jlens.fitting.jacobian_for_prompt``."""

from jlens_faster_fitting.fitting import jacobian_for_prompt
from jlens_faster_fitting.patch import disable, enable, patched

__all__ = ["disable", "enable", "jacobian_for_prompt", "patched"]

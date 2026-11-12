"""Compatibility shims for PyTorch backend configuration.

mjlab's ``configure_torch_backends`` sets TF32 via the **new**
``fp32_precision`` API on PyTorch 2.9+. However, ``torch.compile``'s inductor
``pad_mm`` pass still **reads** the legacy ``allow_tf32`` property, and reading
it after the new API was touched raises::

    RuntimeError: ... you have used mix of the legacy and new APIs to set the
    TF32 status for cublas matmul.

Writing the legacy flag to the same value clears the inconsistent internal
state, so later legacy reads (and ``torch.compile``) succeed. This module is the
single place that normalizes that state; every entry point must call
``configure_torch_backends_compat`` instead of mjlab's function directly.
"""

from __future__ import annotations

import torch
from mjlab.utils.torch import configure_torch_backends


def configure_torch_backends_compat(
  allow_tf32: bool = True, deterministic: bool = False
) -> None:
  """Configure torch backends and normalize the TF32 legacy/new API state.

  Call this in place of ``mjlab.utils.torch.configure_torch_backends`` so that
  ``torch.compile`` (inductor) does not fail under PyTorch 2.9+.
  """
  configure_torch_backends(allow_tf32=allow_tf32, deterministic=deterministic)
  # mjlab used the new fp32_precision API (torch >= 2.9). Re-assert the legacy
  # flag to the same value to clear the "new API touched" internal marker; this
  # makes subsequent legacy reads (inductor pad_mm) succeed. No-op on < 2.9.
  torch.backends.cuda.matmul.allow_tf32 = allow_tf32
  torch.backends.cudnn.allow_tf32 = allow_tf32

"""Pluggable soft-termination for world-model actor rollouts.

Layout mirrors :mod:`supermimic.base.semantics.reward`:

* :mod:`.kernels` — per-term WM kernels registered by task-config term name
  (the dual-state term's WM twin), plus :class:`TerminationInput`.
* :mod:`.assemble` — :func:`build_termination_fn`, which reads the task's
  termination config off the real env and binds each error term to its kernel.
  Thresholds are declared only in the task config; nothing here re-declares
  them.

A custom termination is injected into
:class:`supermimic.base.envs.world_model_env.WorldModelEnv`; the env stays untouched.
"""

from supermimic.base.semantics.termination.assemble import build_termination_fn
from supermimic.base.semantics.termination.kernels import (
  TerminationInput,
  register_termination_kernel,
)

__all__ = [
  "TerminationInput",
  "build_termination_fn",
  "register_termination_kernel",
]

"""Assemble the world-model soft-termination from the task's termination config.

The task declares every termination term (name + ``threshold`` + ``params``)
once in ``mjlabext.tasks.tracking.config.base.mdps``. This module reads that
declaration off the real env (``env.cfg.terminations``), looks up each error
term's world-model kernel by name in :mod:`.kernels`, and binds the cfg's
threshold into a single callable.

Assembly happens once when
:class:`~supermimic.base.envs.world_model_env.WorldModelEnv` is constructed; the
per-step path just calls the already-bound callable.

``time_out=True`` terms are skipped (the WM env handles them via the episode
length / clip end). A non-time-out term without a registered kernel raises — the
dual-state contract requires every error term to have a WM twin.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import torch

from supermimic.base.semantics.termination.kernels import (
  TerminationInput,
  get_termination_kernel,
  has_termination_kernel,
  registered_termination_kernels,
)

if TYPE_CHECKING:
  from supermimic.base.semantics.task_source import ReferenceTargets


class _AssembledTermination:
  """Soft termination probability built from the task's error terms.

  Each bound kernel returns a threshold-normalized error; the probability is
  ``sigmoid((max_k err_k - 1) / softness)``, so any term exceeding its
  threshold drives the probability up. Matches the previous hard-coded
  ``max(height/thr_pos, tilt/thr_ori)`` logic exactly.
  """

  def __init__(
    self,
    terms: list[tuple[str, Any]],
    anchor_index: int,
    softness: float,
  ) -> None:
    self._terms = terms
    self._anchor_index = anchor_index
    self._softness = softness

  def __call__(
    self,
    aux_state: torch.Tensor,
    ref: ReferenceTargets | None,
  ) -> torch.Tensor:
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    if not self._terms:
      return torch.zeros_like(root_pos[..., 0])

    if ref is None:
      ref_anchor_pos = ref_anchor_quat = None
    else:
      ref_anchor_pos = ref.body_pos_w[:, self._anchor_index]
      ref_anchor_quat = ref.body_quat_w[:, self._anchor_index]
    inp = TerminationInput(
      ref_anchor_pos=ref_anchor_pos,
      ref_anchor_quat=ref_anchor_quat,
      root_pos=root_pos,
      root_quat=root_quat,
    )
    it = iter(self._terms)
    _, fn = next(it)
    normalized = fn(inp)
    for _, fn in it:
      normalized = torch.maximum(normalized, fn(inp))
    return torch.sigmoid((normalized - 1.0) / self._softness)


def build_termination_fn(
  env: Any,
  anchor_index: int,
  softness: float,
) -> _AssembledTermination:
  """Build the WM soft-termination by assembling the task's termination config."""
  term_cfgs = getattr(env.cfg, "terminations", None)
  if not term_cfgs:
    raise RuntimeError(
      "env.cfg.terminations is empty; cannot assemble a world-model termination. "
      "Declare termination terms in the task config first."
    )

  def _is_time_out(term_cfg) -> bool:
    return bool(getattr(term_cfg, "time_out", False))

  error_names = [n for n, c in term_cfgs.items() if not _is_time_out(c)]
  missing = [n for n in error_names if not has_termination_kernel(n)]
  if missing:
    raise RuntimeError(
      "No world-model termination kernel registered for task termination term(s): "
      f"{missing}. Registered kernels: {registered_termination_kernels()}. "
      "Register one via @register_termination_kernel "
      "(in supermimic.base.semantics.termination.kernels) or drop the term from "
      "cfg.terminations."
    )

  terms: list[tuple[str, Any]] = []
  for name in error_names:
    term_cfg = term_cfgs[name]
    params = dict(term_cfg.params) if term_cfg.params else {}
    terms.append((name, functools.partial(get_termination_kernel(name), **params)))

  return _AssembledTermination(terms, anchor_index, softness)

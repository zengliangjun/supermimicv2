"""World-model termination kernels — the WM-side twin of each task term.

A *kernel* is the dual-state term's math: it maps the world-model-predicted
state to a **threshold-normalized** error (``> 1`` means the term fires), with
no knowledge of the term's ``threshold``. The threshold lives only in the task
config (``mjlabext.tasks.tracking.config.base.mdps``); the assembler binds it by
looking each kernel up by the cfg term's name.

``time_out``-style terms (``time_out=True``) are not error terms — the WM env
handles them via the episode length / clip end — so they are skipped at
assembly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

_KERNELS: dict[str, Callable] = {}


def register_termination_kernel(name: str):
  """Register a WM termination kernel under the task-config term ``name``."""

  def deco(fn):
    _KERNELS[name] = fn
    return fn

  return deco


def get_termination_kernel(name: str):
  return _KERNELS[name]


def has_termination_kernel(name: str) -> bool:
  return name in _KERNELS


def registered_termination_kernels() -> list[str]:
  return sorted(_KERNELS)


@dataclass
class TerminationInput:
  """Anchor state a WM termination kernel compares against."""

  ref_anchor_pos: torch.Tensor
  ref_anchor_quat: torch.Tensor
  root_pos: torch.Tensor
  root_quat: torch.Tensor


@register_termination_kernel("anchor_pos")
def _anchor_pos(inp: TerminationInput, *, threshold: float, **_):
  # Mirrors tracking_mdp.bad_anchor_pos_z_only: |Δz| > threshold.
  return (inp.ref_anchor_pos[..., 2] - inp.root_pos[..., 2]).abs() / threshold


@register_termination_kernel("anchor_ori")
def _anchor_ori(inp: TerminationInput, *, threshold: float, **_):
  # Mirrors tracking_mdp.bad_anchor_ori: |Δ(projected-gravity z)| > threshold.
  # Gravity's z in a body frame is 2(x^2 + y^2) - 1 for a unit quaternion.
  ref_gravity_z = 2 * (inp.ref_anchor_quat[..., 1:3] ** 2).sum(-1) - 1.0
  root_gravity_z = 2 * (inp.root_quat[..., 1:3] ** 2).sum(-1) - 1.0
  return (ref_gravity_z - root_gravity_z).abs() / threshold

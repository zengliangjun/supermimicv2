"""Registry, shared input and task-independent termination kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from mjlabext.mdp.terminations import tilt_normalized_error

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
  """Predicted root and optional reference anchor for termination terms."""

  ref_anchor_pos: torch.Tensor | None
  ref_anchor_quat: torch.Tensor | None
  root_pos: torch.Tensor
  root_quat: torch.Tensor


@register_termination_kernel("fell_over")
def _fell_over(inp: TerminationInput, *, limit_angle: float, **_):
  return tilt_normalized_error(inp.root_quat, limit_angle)

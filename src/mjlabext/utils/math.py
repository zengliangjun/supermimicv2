"""Small tensor math helpers shared by environment and algorithm code."""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import matrix_from_quat


def quat_to_rot6d(quat: torch.Tensor) -> torch.Tensor:
  """Convert quaternions to the first two rotation-matrix columns."""
  mat = matrix_from_quat(quat)
  return mat[..., :2].flatten(-2, -1)

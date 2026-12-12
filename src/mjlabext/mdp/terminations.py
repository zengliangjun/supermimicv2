"""Task-independent termination errors shared by env and imagined rollouts."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def tilt_normalized_error(root_quat: torch.Tensor, limit_angle: float) -> torch.Tensor:
  """Return tilt normalized by the termination angle without differentiating acos."""
  cos_tilt = 1.0 - 2.0 * (root_quat[..., 1:3] ** 2).sum(-1)
  return (1.0 - cos_tilt) / (1.0 - math.cos(limit_angle))


def bad_orientation(
  env: ManagerBasedRlEnv,
  limit_angle: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """mjlab adapter for the shared tilt termination."""
  asset: Entity = env.scene[asset_cfg.name]
  return tilt_normalized_error(asset.data.root_link_quat_w, limit_angle) > 1.0

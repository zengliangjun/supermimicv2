"""Task-independent reward math shared by env and imagined-state adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def squared_l2(actual: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  """Squared L2 distance over the component dimension."""
  return torch.sum(torch.square(actual - target), dim=-1)


def mean_squared_l2(actual: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  """Squared L2 distance averaged over bodies or other leading entries."""
  return squared_l2(actual, target).mean(-1)


def exp_squared_error(error: torch.Tensor, std: float) -> torch.Tensor:
  """Exponentiate a squared error using the reward term's scale."""
  return torch.exp(-error / std**2)


def action_rate_l2_from_state(
  action: torch.Tensor, last_action: torch.Tensor
) -> torch.Tensor:
  return squared_l2(action, last_action)


def action_rate_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  """mjlab adapter for the shared action-rate term."""
  return action_rate_l2_from_state(
    env.action_manager.action, env.action_manager.prev_action
  )


def joint_pos_limits_from_state(
  joint_pos: torch.Tensor, soft_joint_pos_limits: torch.Tensor
) -> torch.Tensor:
  lo, hi = soft_joint_pos_limits.unbind(-1)
  return ((lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0)).sum(-1)


def joint_pos_limits(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """mjlab adapter for the shared soft joint-limit term."""
  asset: Entity = env.scene[asset_cfg.name]
  limits = asset.data.soft_joint_pos_limits
  assert limits is not None
  return joint_pos_limits_from_state(
    asset.data.joint_pos[:, asset_cfg.joint_ids], limits[:, asset_cfg.joint_ids]
  )


def body_orientation_l2_from_state(projected_gravity_b: torch.Tensor) -> torch.Tensor:
  """Uprightness penalty from one body's projected gravity."""
  return torch.sum(torch.square(projected_gravity_b[..., :2]), dim=-1)


def body_ang_vel_from_state(ang_vel: torch.Tensor) -> torch.Tensor:
  """Angular-velocity penalty for one body, excluding yaw."""
  return torch.sum(torch.square(ang_vel[..., :2]), dim=-1)

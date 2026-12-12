"""Registry, shared input and task-independent world-model reward kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_inv, quat_mul, yaw_quat

from mjlabext.mdp.rewards import (
  action_rate_l2_from_state,
  body_ang_vel_from_state,
  body_orientation_l2_from_state,
  joint_pos_limits_from_state,
)
from supermimic.base.utils.helpers import small_matmul

_KERNELS: dict[str, Callable | type] = {}


def register_reward_kernel(name: str):
  """Register a WM reward kernel under the task-config term ``name``."""

  def deco(obj):
    _KERNELS[name] = obj
    return obj

  return deco


def get_reward_kernel(name: str):
  return _KERNELS[name]


def has_reward_kernel(name: str) -> bool:
  return name in _KERNELS


def registered_reward_kernels() -> list[str]:
  return sorted(_KERNELS)


def _reanchor_targets(
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  pred_root_pos: torch.Tensor,
  pred_root_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Re-anchor target body poses to predicted root xy + yaw."""
  anchor_pos = target_pos[..., 0:1, :]
  delta_pos = torch.cat([pred_root_pos[..., :2], target_pos[..., 0, 2:3]], dim=-1)
  delta_mat = matrix_from_quat(
    yaw_quat(quat_mul(pred_root_quat, quat_inv(target_quat[..., 0, :])))
  ).unsqueeze(-3)
  rel_pos = target_pos - anchor_pos
  tgt_pos = (
    delta_pos.unsqueeze(-2) + small_matmul(delta_mat, rel_pos.unsqueeze(-1))[..., 0]
  )
  tgt_mat = small_matmul(delta_mat, matrix_from_quat(target_quat))
  return tgt_pos, tgt_mat


@dataclass
class RewardInput:
  """Predicted state, optional reference state and task source for one step."""

  pred_pos: torch.Tensor
  pred_rot_mat: torch.Tensor
  pred_lin_vel: torch.Tensor
  pred_ang_vel: torch.Tensor
  ref_pos: torch.Tensor | None
  ref_quat: torch.Tensor | None
  ref_lin_vel: torch.Tensor | None
  ref_ang_vel: torch.Tensor | None
  tgt_pos: torch.Tensor | None
  tgt_mat: torch.Tensor | None
  joint_pos: torch.Tensor
  action: torch.Tensor
  last_action: torch.Tensor
  soft_joint_pos_limits: torch.Tensor
  dt: float
  source: Any = None


@register_reward_kernel("action_rate_l2")
def _action_rate_l2(inp: RewardInput, **_):
  return action_rate_l2_from_state(inp.action, inp.last_action)


@register_reward_kernel("joint_limit")
def _joint_limit(inp: RewardInput, **_):
  return joint_pos_limits_from_state(inp.joint_pos, inp.soft_joint_pos_limits)


register_reward_kernel("joint_pos_limits")(_joint_limit)


def _tracked_body_index(inp: RewardInput, asset_cfg: Any) -> int:
  """Entity slot of ``asset_cfg``'s body in the task source's tracked order."""
  names = getattr(asset_cfg, "body_names", None) or ()
  if isinstance(names, str):
    names = (names,)
  if not names:
    return 0
  return inp.source.body_names.index(names[0])


@register_reward_kernel("body_orientation_l2")
def _body_orientation_l2(inp: RewardInput, *, asset_cfg: Any = None, **_):
  idx = _tracked_body_index(inp, asset_cfg)
  gravity_b = -inp.pred_rot_mat[:, idx][..., 2, :]
  return body_orientation_l2_from_state(gravity_b)


@register_reward_kernel("body_ang_vel")
def _body_ang_vel(inp: RewardInput, *, asset_cfg: Any = None, **_):
  idx = _tracked_body_index(inp, asset_cfg)
  return body_ang_vel_from_state(inp.pred_ang_vel[:, idx])

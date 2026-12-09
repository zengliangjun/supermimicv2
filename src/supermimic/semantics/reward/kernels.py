"""World-model reward kernels — the WM-side twin of each task reward term.

A *kernel* is the dual-state term's pure math: it maps the world-model-predicted
state (bundled in :class:`RewardInput`) to a per-env scalar, with no knowledge of
the term's ``weight``. Weights and ``params`` (e.g. ``std``) live only in the
task config (``mjlabext.tasks.tracking.config.base.rewards``); the assembler in
:mod:`.assemble` binds them by looking each kernel up by the cfg term's name.

This mirrors mjlab's term contract (``weight * func(env, **params)``) and the
MIXMIMIC dual-state pattern (§5 of ``docs/00_architecture.md``): the same term
name is declared once in the task config, and the WM assembles its own callable
from that declaration instead of re-declaring the weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import torch
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_inv,
  quat_mul,
  yaw_quat,
)

from supermimic.utils.helpers import rotation_error_magnitude, small_matmul

if TYPE_CHECKING:
  from supermimic.semantics.reward.assemble import RewardInput  # noqa: F401

# Kernel registry: term name (== key in cfg.rewards) -> function or class.
# A function takes (inp, **params) -> Tensor; a class is instantiated with
# **params at assembly time and its instance called with (inp).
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
  """Re-anchor target body poses to predicted root xy + yaw.

  Target bodies are expressed in a frame whose xy + yaw come from the
  predicted root and whose z + roll/pitch come from the target root.
  """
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
  """Everything a WM reward kernel reads for one step."""

  pred_pos: torch.Tensor
  pred_rot_mat: torch.Tensor
  pred_lin_vel: torch.Tensor
  pred_ang_vel: torch.Tensor
  ref_pos: torch.Tensor
  ref_quat: torch.Tensor
  ref_lin_vel: torch.Tensor
  ref_ang_vel: torch.Tensor
  tgt_pos: torch.Tensor  # reanchored target body positions
  tgt_mat: torch.Tensor  # reanchored target body rotation matrices
  joint_pos: torch.Tensor
  action: torch.Tensor
  last_action: torch.Tensor
  soft_joint_pos_limits: torch.Tensor
  dt: float


# ---------------------------------------------------------------------------
# Tracking kernels — each returns weight * x would be applied by the assembler;
# these return the raw exp(-err / std**2) (or penalty) value, matching mjlab's
# tracking_mdp term functions and the previous tracking_reward math exactly.
# ---------------------------------------------------------------------------


@register_reward_kernel("motion_global_root_pos")
def _motion_global_root_pos(inp: "RewardInput", *, std: float, **_):
  err = torch.sum((inp.pred_pos[..., 0, :] - inp.ref_pos[..., 0, :]) ** 2, dim=-1)
  return torch.exp(-err / std**2)


@register_reward_kernel("motion_global_root_ori")
def _motion_global_root_ori(inp: "RewardInput", *, std: float, **_):
  err = (
    rotation_error_magnitude(
      inp.pred_rot_mat[..., 0, :, :], matrix_from_quat(inp.ref_quat[..., 0, :])
    )
    ** 2
  )
  return torch.exp(-err / std**2)


@register_reward_kernel("motion_body_pos")
def _motion_body_pos(inp: "RewardInput", *, std: float, **_):
  err = torch.sum((inp.pred_pos - inp.tgt_pos) ** 2, dim=-1).mean(-1)
  return torch.exp(-err / std**2)


@register_reward_kernel("motion_body_ori")
def _motion_body_ori(inp: "RewardInput", *, std: float, **_):
  err = (rotation_error_magnitude(inp.pred_rot_mat, inp.tgt_mat) ** 2).mean(-1)
  return torch.exp(-err / std**2)


@register_reward_kernel("motion_body_lin_vel")
def _motion_body_lin_vel(inp: "RewardInput", *, std: float, **_):
  err = torch.sum((inp.pred_lin_vel - inp.ref_lin_vel) ** 2, dim=-1).mean(-1)
  return torch.exp(-err / std**2)


@register_reward_kernel("motion_body_ang_vel")
def _motion_body_ang_vel(inp: "RewardInput", *, std: float, **_):
  err = torch.sum((inp.pred_ang_vel - inp.ref_ang_vel) ** 2, dim=-1).mean(-1)
  return torch.exp(-err / std**2)


@register_reward_kernel("action_rate_l2")
def _action_rate_l2(inp: "RewardInput", **_):
  return torch.sum((inp.action - inp.last_action) ** 2, dim=-1)


@register_reward_kernel("joint_limit")
def _joint_limit(inp: "RewardInput", **_):
  lo, hi = inp.soft_joint_pos_limits.unbind(-1)
  return ((lo - inp.joint_pos).clamp(min=0) + (inp.joint_pos - hi).clamp(min=0)).sum(
    -1
  )

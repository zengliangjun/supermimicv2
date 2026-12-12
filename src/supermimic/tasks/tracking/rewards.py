"""Imagined-state adapters for the shared reference-motion reward terms."""

from __future__ import annotations

from mjlab.utils.lab_api.math import matrix_from_quat

from mjlabext.tasks.tracking.mdp import rewards as shared
from supermimic.base.semantics.reward.kernels import RewardInput, register_reward_kernel


@register_reward_kernel("motion_global_root_pos")
def _motion_global_root_pos(inp: RewardInput, *, std: float, **_):
  return shared.motion_global_root_pos_from_state(
    inp.pred_pos[..., 0, :], inp.ref_pos[..., 0, :], std=std
  )


@register_reward_kernel("motion_global_root_ori")
def _motion_global_root_ori(inp: RewardInput, *, std: float, **_):
  return shared.motion_global_root_ori_from_state(
    inp.pred_rot_mat[..., 0, :, :],
    matrix_from_quat(inp.ref_quat[..., 0, :]),
    std=std,
  )


@register_reward_kernel("motion_body_pos")
def _motion_body_pos(inp: RewardInput, *, std: float, **_):
  return shared.motion_body_pos_from_state(inp.pred_pos, inp.tgt_pos, std=std)


@register_reward_kernel("motion_body_ori")
def _motion_body_ori(inp: RewardInput, *, std: float, **_):
  return shared.motion_body_ori_from_state(inp.pred_rot_mat, inp.tgt_mat, std=std)


@register_reward_kernel("motion_body_lin_vel")
def _motion_body_lin_vel(inp: RewardInput, *, std: float, **_):
  return shared.motion_body_lin_vel_from_state(
    inp.pred_lin_vel, inp.ref_lin_vel, std=std
  )


@register_reward_kernel("motion_body_ang_vel")
def _motion_body_ang_vel(inp: RewardInput, *, std: float, **_):
  return shared.motion_body_ang_vel_from_state(
    inp.pred_ang_vel, inp.ref_ang_vel, std=std
  )

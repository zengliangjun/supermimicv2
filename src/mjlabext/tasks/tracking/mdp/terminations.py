"""Shared reference-anchor errors and mjlab termination adapters."""

from __future__ import annotations

from typing import cast

import torch
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from mjlabext.tasks.tracking.mdp import commands


def anchor_pos_normalized_error(
  ref_anchor_pos: torch.Tensor, root_pos: torch.Tensor, threshold: float
) -> torch.Tensor:
  return (ref_anchor_pos[..., 2] - root_pos[..., 2]).abs() / threshold


def anchor_ori_normalized_error(
  ref_anchor_quat: torch.Tensor,
  root_quat: torch.Tensor,
  gravity_w: torch.Tensor,
  threshold: float,
) -> torch.Tensor:
  ref_gravity_b = quat_apply_inverse(ref_anchor_quat, gravity_w)
  root_gravity_b = quat_apply_inverse(root_quat, gravity_w)
  return (ref_gravity_b[..., 2] - root_gravity_b[..., 2]).abs() / threshold


def bad_anchor_pos_z_only(
  env: ManagerBasedRlEnv, command_name: str, threshold: float
) -> torch.Tensor:
  command = cast(commands.MotionCommand, env.command_manager.get_term(command_name))
  error = anchor_pos_normalized_error(
    command.anchor_pos_w, command.robot_anchor_pos_w, threshold
  )
  return error > 1.0


def bad_anchor_ori(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  command_name: str,
  threshold: float,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  command = cast(commands.MotionCommand, env.command_manager.get_term(command_name))
  error = anchor_ori_normalized_error(
    command.anchor_quat_w,
    command.robot_anchor_quat_w,
    asset.data.gravity_vec_w,
    threshold,
  )
  return error > 1.0


def motion_end(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  command = cast(commands.MotionCommand, env.command_manager.get_term(command_name))
  next_time_steps = command.time_steps + 1
  return torch.isin(next_time_steps, command.motion.motion_ends)

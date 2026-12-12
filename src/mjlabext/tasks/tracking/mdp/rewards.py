"""Dual-state motion-tracking rewards and their mjlab env adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from mjlabext.mdp.rewards import exp_squared_error, mean_squared_l2, squared_l2
from mjlabext.tasks.tracking.mdp.commands import MotionCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _rotation_error_magnitude(
  actual: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
  """Angular distance between rotation matrices, with bounded acos input."""
  trace = torch.sum(actual * target, dim=(-2, -1))
  cosine = torch.clamp((trace - 1.0) / 2.0, -1.0 + 1e-7, 1.0 - 1e-7)
  return torch.acos(cosine)


def motion_global_root_pos_from_state(
  pred_pos: torch.Tensor, ref_pos: torch.Tensor, *, std: float
) -> torch.Tensor:
  return exp_squared_error(squared_l2(pred_pos, ref_pos), std)


def motion_global_root_ori_from_state(
  pred_rot_mat: torch.Tensor, ref_rot_mat: torch.Tensor, *, std: float
) -> torch.Tensor:
  error = _rotation_error_magnitude(pred_rot_mat, ref_rot_mat) ** 2
  return exp_squared_error(error, std)


def motion_body_pos_from_state(
  pred_pos: torch.Tensor, target_pos: torch.Tensor, *, std: float
) -> torch.Tensor:
  return exp_squared_error(mean_squared_l2(pred_pos, target_pos), std)


def motion_body_ori_from_state(
  pred_rot_mat: torch.Tensor, target_rot_mat: torch.Tensor, *, std: float
) -> torch.Tensor:
  error = (_rotation_error_magnitude(pred_rot_mat, target_rot_mat) ** 2).mean(-1)
  return exp_squared_error(error, std)


def motion_body_lin_vel_from_state(
  pred_lin_vel: torch.Tensor, ref_lin_vel: torch.Tensor, *, std: float
) -> torch.Tensor:
  return exp_squared_error(mean_squared_l2(pred_lin_vel, ref_lin_vel), std)


def motion_body_ang_vel_from_state(
  pred_ang_vel: torch.Tensor, ref_ang_vel: torch.Tensor, *, std: float
) -> torch.Tensor:
  return exp_squared_error(mean_squared_l2(pred_ang_vel, ref_ang_vel), std)


def _command(env: ManagerBasedRlEnv, command_name: str) -> MotionCommand:
  return cast(MotionCommand, env.command_manager.get_term(command_name))


def _body_indexes(
  command: MotionCommand, body_names: tuple[str, ...] | None
) -> list[int]:
  return [
    index
    for index, name in enumerate(command.cfg.body_names)
    if body_names is None or name in body_names
  ]


def motion_global_anchor_position_error_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  command = _command(env, command_name)
  return motion_global_root_pos_from_state(
    command.robot_anchor_pos_w, command.anchor_pos_w, std=std
  )


def motion_global_anchor_orientation_error_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  command = _command(env, command_name)
  return motion_global_root_ori_from_state(
    matrix_from_quat(command.robot_anchor_quat_w),
    matrix_from_quat(command.anchor_quat_w),
    std=std,
  )


def motion_relative_body_position_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = _command(env, command_name)
  indexes = _body_indexes(command, body_names)
  return motion_body_pos_from_state(
    command.robot_body_pos_w[:, indexes], command.body_pos_relative_w[:, indexes], std=std
  )


def motion_relative_body_orientation_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = _command(env, command_name)
  indexes = _body_indexes(command, body_names)
  return motion_body_ori_from_state(
    matrix_from_quat(command.robot_body_quat_w[:, indexes]),
    matrix_from_quat(command.body_quat_relative_w[:, indexes]),
    std=std,
  )


def motion_global_body_linear_velocity_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = _command(env, command_name)
  indexes = _body_indexes(command, body_names)
  return motion_body_lin_vel_from_state(
    command.robot_body_lin_vel_w[:, indexes], command.body_lin_vel_w[:, indexes], std=std
  )


def motion_global_body_angular_velocity_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = _command(env, command_name)
  indexes = _body_indexes(command, body_names)
  return motion_body_ang_vel_from_state(
    command.robot_body_ang_vel_w[:, indexes], command.body_ang_vel_w[:, indexes], std=std
  )

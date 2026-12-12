"""Velocity-command task slot and configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

from supermimic.base.semantics.command.task_spec import (
  ContinuousGoalSpec,
  TasksCfg,
  TaskSpec,
  register_task,
  register_tasks_cfg,
)

if TYPE_CHECKING:
  from supermimic.base.semantics.state import StateRepresentation


def make_velocity_task(
  lin_vel_x_range: tuple[float, float],
  lin_vel_y_range: tuple[float, float],
  ang_vel_z_range: tuple[float, float],
  window_frames: int,
  command_noise: tuple[float, float, float],
  device: str = "cpu",
) -> TaskSpec:
  """Velocity-command task: 3D body-frame ``[vx_b, vy_b, wz_b]``."""
  lo = torch.tensor(
    [lin_vel_x_range[0], lin_vel_y_range[0], ang_vel_z_range[0]], device=device
  )
  hi = torch.tensor(
    [lin_vel_x_range[1], lin_vel_y_range[1], ang_vel_z_range[1]], device=device
  )
  noise_half = torch.tensor(command_noise, device=device)

  def _clamp(cmd):
    return torch.clamp(cmd, lo.to(cmd.device), hi.to(cmd.device))

  def _centered_mean(track, motion_times):
    if window_frames <= 1:
      return track[motion_times]
    half = window_frames // 2
    offsets = (
      torch.arange(window_frames, device=motion_times.device, dtype=motion_times.dtype)
      - half
    )
    idx = (motion_times.unsqueeze(-1) + offsets).clamp(min=0, max=track.shape[0] - 1)
    return track[idx].mean(dim=1)

  def _body_frame_cmd(motion, times, quat):
    v_b = quat_apply_inverse(quat, _centered_mean(motion.root_lin_vel_w, times))
    w_b = quat_apply_inverse(quat, _centered_mean(motion.root_ang_vel_w, times))
    return torch.stack([v_b[:, 0], v_b[:, 1], w_b[:, 2]], dim=-1)

  def extract(source, aux_state):
    ref = source.reference_motion()
    if ref is not None:
      motion, times = ref
      cmd = _body_frame_cmd(motion, times, aux_state[:, 3:7])
    else:
      cmd = source.velocity_command()
      if cmd is None:
        raise RuntimeError(
          "The velocity task needs either a reference clip or an explicit "
          "velocity command on the task source."
        )
    noise = (torch.rand_like(cmd) * 2 - 1) * noise_half.to(cmd.device)
    return _clamp(cmd + noise)

  def precompute_replay_goal(motion):
    device = motion.root_lin_vel_w.device
    times = torch.arange(motion.root_lin_vel_w.shape[0], device=device)
    cmd = _body_frame_cmd(motion, times, motion.root_quat_w)
    return _clamp(cmd)

  return TaskSpec(
    name="velocity",
    goal_dim=3,
    extract_training_goal=extract,
    goal_specs=(
      ContinuousGoalSpec("Lin Vel X (m/s)", *lin_vel_x_range, step=0.1, default=0.0),
      ContinuousGoalSpec("Lin Vel Y (m/s)", *lin_vel_y_range, step=0.1, default=0.0),
      ContinuousGoalSpec("Ang Vel Z (rad/s)", *ang_vel_z_range, step=0.1, default=0.0),
    ),
    build_inference_goal_obs=lambda raw: raw,
    raw_goal_dim=3,
    precompute_replay_goal=precompute_replay_goal,
    compatible_with=lambda source: (
      source.reference_motion() is not None or source.velocity_command() is not None
    ),
  )


@dataclass(frozen=True)
class VelocityTaskCfg:
  """Body-frame velocity-command task."""

  lin_vel_x_range: tuple[float, float] = (-1.5, 1.5)
  lin_vel_y_range: tuple[float, float] = (-0.5, 0.5)
  ang_vel_z_range: tuple[float, float] = (-3.14, 3.14)
  window_frames: int = 25
  """Centered-mean window; 0/1 selects the raw instantaneous command."""
  command_noise: tuple[float, float, float] = (0.5, 0.5, 0.785)
  """Per-axis uniform-noise half-width, followed by range clamping."""


@register_tasks_cfg
@dataclass(frozen=True)
class VelocityTasksCfg(TasksCfg):
  """Task-slot config carrying velocity settings for velocity or mixed tasks."""

  velocity: VelocityTaskCfg = field(default_factory=VelocityTaskCfg)
  enabled: tuple[str, ...] = ("velocity",)


@register_task("velocity")
def _build_velocity_task(
  tasks: TasksCfg,
  representation: StateRepresentation,
  num_goals: int,
  device: str,
) -> TaskSpec:
  del representation, num_goals
  velocity = getattr(tasks, "velocity", None)
  if velocity is None:
    raise TypeError("The velocity task requires VelocityTasksCfg.")
  return make_velocity_task(
    velocity.lin_vel_x_range,
    velocity.lin_vel_y_range,
    velocity.ang_vel_z_range,
    velocity.window_frames,
    velocity.command_noise,
    device,
  )

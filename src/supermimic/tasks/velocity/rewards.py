"""Imagined-state adapters for shared velocity-command reward terms."""

from __future__ import annotations

import torch

from mjlabext.tasks.velocity.mdp.rewards import (
  track_angular_velocity_from_state,
  track_linear_velocity_from_state,
)
from supermimic.base.semantics.reward.kernels import RewardInput, register_reward_kernel


def _root_body_vel(vel_w: torch.Tensor, rot_mat: torch.Tensor) -> torch.Tensor:
  """World velocity of the root, rotated into the root body frame."""
  return torch.einsum("bji,bj->bi", rot_mat[:, 0], vel_w[:, 0])


def _command(inp: RewardInput) -> torch.Tensor:
  cmd = inp.source.velocity_command() if inp.source is not None else None
  if cmd is None:
    raise RuntimeError(
      "This reward term needs a velocity command but the task source has none."
    )
  return cmd


@register_reward_kernel("track_linear_velocity")
def _track_linear_velocity(inp: RewardInput, *, std: float, **_):
  return track_linear_velocity_from_state(
    _command(inp),
    _root_body_vel(inp.pred_lin_vel, inp.pred_rot_mat),
    std=std,
  )


@register_reward_kernel("track_angular_velocity")
def _track_angular_velocity(inp: RewardInput, *, std: float, **_):
  return track_angular_velocity_from_state(
    _command(inp),
    _root_body_vel(inp.pred_ang_vel, inp.pred_rot_mat),
    std=std,
  )

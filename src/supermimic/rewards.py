"""Pluggable reward functions for world-model actor rollouts.

The reward is deliberately decoupled from the state representation: a
``RewardFn`` receives the env (for the representation, its bound joint limits,
and ``dt``), the post-step state, the actions, and the reference body state, and
returns a per-env scalar. :func:`motion_tracking_reward` is the default objective;
applications with a different objective (e.g. reaching, manipulation) inject
their own ``RewardFn`` into :class:`supermimic.envs.world_model_env.WorldModelEnv`
without touching the representation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import torch

from supermimic.utils.tracking_reward import tracking_reward

if TYPE_CHECKING:
  from supermimic.envs.world_model_env import WorldModelEnv


class RewardFn(Protocol):
  """Per-env scalar reward for one WM step.

  ``action`` / ``last_action`` are raw policy outputs (pre-scale/offset), as the
  replay buffer stores them.
  """

  def __call__(
    self,
    env: "WorldModelEnv",
    next_aux_state: torch.Tensor,
    next_rep_state: torch.Tensor,
    next_joint_state: torch.Tensor,
    action: torch.Tensor,
    last_action: torch.Tensor,
    ref_body_pos_w: torch.Tensor,
    ref_body_quat_w: torch.Tensor,
    ref_body_lin_vel_w: torch.Tensor,
    ref_body_ang_vel_w: torch.Tensor,
  ) -> torch.Tensor: ...


def motion_tracking_reward(
  env: "WorldModelEnv",
  next_aux_state: torch.Tensor,
  next_rep_state: torch.Tensor,
  next_joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  ref_body_pos_w: torch.Tensor,
  ref_body_quat_w: torch.Tensor,
  ref_body_lin_vel_w: torch.Tensor,
  ref_body_ang_vel_w: torch.Tensor,
) -> torch.Tensor:
  """Default motion-tracking reward scored against the reference body state.

  Delegates body kinematics to the representation (``world_frame_bodies``) and
  the joint limits bound in ``StateRepresentation.bind`` — the representation
  stays a pure state-semantics object.
  """
  representation = env.representation
  return tracking_reward(
    next_aux_state,
    *representation.world_frame_bodies(next_aux_state, next_rep_state),
    next_joint_state,
    action,
    last_action,
    ref_body_pos_w,
    ref_body_quat_w,
    ref_body_lin_vel_w,
    ref_body_ang_vel_w,
    representation.soft_joint_pos_limits,
    representation.dt,
  )

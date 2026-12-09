"""Reward contract: the ``RewardFn`` protocol injected into the world-model env."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import torch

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

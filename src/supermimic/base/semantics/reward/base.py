"""Reward contract: the ``RewardFn`` protocol injected into the world-model env."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import torch

if TYPE_CHECKING:
  from supermimic.base.envs.world_model_env import WorldModelEnv
  from supermimic.base.semantics.task_source import ReferenceTargets


class RewardFn(Protocol):
  """Per-env scalar reward for one WM step.

  ``action`` / ``last_action`` are raw policy outputs (pre-scale/offset), as the
  replay buffer stores them. ``ref`` is the task source's reference targets, or
  ``None`` for tasks without a reference motion.
  """

  def __call__(
    self,
    env: "WorldModelEnv",
    next_aux_state: torch.Tensor,
    next_rep_state: torch.Tensor,
    next_joint_state: torch.Tensor,
    action: torch.Tensor,
    last_action: torch.Tensor,
    ref: ReferenceTargets | None,
  ) -> torch.Tensor: ...

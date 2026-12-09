"""Multi-task differentiable world model env for concurrent encoder training."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from tensordict import TensorDict

from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.semantics.command import build_actor_obs_td

if TYPE_CHECKING:
  from supermimic.modules import Dynamics
  from supermimic.storage import ReplayBuffer
  from supermimic.semantics.state import StateRepresentation
  from supermimic.semantics.reward import RewardFn
  from supermimic.semantics.command import TaskSpec


class MultiTaskWorldModelEnv(WorldModelEnv):
  """WM env for motion tracking with per-slot goal modalities.

  Reward defaults to motion-tracking but is injectable (``reward_fn``); tasks
  differ only in what ``goal_<name>`` key the actor's encoder consumes.
  ``get_observations`` emits all per-task goal keys full-batch and the actor
  slices its own slot range. The obs-history ring (history_length > 1) lives in
  the base.
  """

  def __init__(
    self,
    dynamics: Dynamics,
    representation: StateRepresentation,
    env: Any,
    batch_size: int,
    replay_buffer: ReplayBuffer,
    task_specs: list[TaskSpec],
    history_length: int,
    termination_softness: float,
    reward_fn: RewardFn | None = None,
    device: str = "cpu",
  ) -> None:
    self.task_specs = task_specs
    assert task_specs[0].name == "motion", "task_specs[0] must be the motion task"
    super().__init__(
      dynamics=dynamics,
      representation=representation,
      env=env,
      batch_size=batch_size,
      replay_buffer=replay_buffer,
      history_length=history_length,
      termination_softness=termination_softness,
      reward_fn=reward_fn,
      device=device,
    )

  def _build_task_goals(self) -> None:
    # The anchor task's goal is the actor goal already built in _update_goal; reuse it.
    anchor, *rest = self.task_specs
    self._task_goal_obs: dict[str, torch.Tensor] = {anchor.name: self._actor_goal_obs}
    for ts in rest:
      self._task_goal_obs[ts.name] = ts.extract_training_goal(
        self.motion, self.motion_times, self.aux_state
      ).clone()

  def get_observations(self) -> TensorDict:
    return build_actor_obs_td(
      self._task_goal_obs, self._sensor_history(), critic=self._critic_obs()
    )

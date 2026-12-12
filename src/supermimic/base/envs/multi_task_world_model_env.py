"""Multi-task differentiable world model env for concurrent encoder training."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from tensordict import TensorDict

from supermimic.base.envs.world_model_env import WorldModelEnv
from supermimic.base.semantics.command import build_actor_obs_td
from supermimic.base.semantics.task_source import TaskSource

if TYPE_CHECKING:
  from supermimic.base.modules import Dynamics
  from supermimic.base.semantics.command import TaskSpec
  from supermimic.base.semantics.reward import RewardFn
  from supermimic.base.semantics.state import StateRepresentation
  from supermimic.base.storage import ReplayBuffer


class MultiTaskWorldModelEnv(WorldModelEnv):
  """WM env with per-slot goal modalities.

  Tasks differ only in what ``goal_<name>`` key the actor's encoder consumes;
  the anchor is ``task_specs[0]`` and reuses the task source's own actor goal.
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
    task_source: TaskSource,
    task_specs: list[TaskSpec],
    history_length: int,
    termination_softness: float,
    reward_fn: RewardFn | None = None,
    reward_terms: tuple[str, ...] | None = None,
    device: str = "cpu",
  ) -> None:
    self.task_specs = task_specs
    assert task_specs, "task_specs must be non-empty"
    super().__init__(
      dynamics=dynamics,
      representation=representation,
      env=env,
      batch_size=batch_size,
      replay_buffer=replay_buffer,
      task_source=task_source,
      history_length=history_length,
      termination_softness=termination_softness,
      reward_fn=reward_fn,
      reward_terms=reward_terms,
      device=device,
    )

  def _build_task_goals(self) -> None:
    # The anchor task's goal is the task source's own goal; reuse it.
    anchor, *rest = self.task_specs
    self._task_goal_obs: dict[str, torch.Tensor] = {anchor.name: self._actor_goal_obs}
    for ts in rest:
      self._task_goal_obs[ts.name] = ts.extract_training_goal(
        self.task_source, self.aux_state
      ).clone()

  def get_observations(self) -> TensorDict:
    return build_actor_obs_td(
      self._task_goal_obs, self._sensor_history(), critic=self._critic_obs()
    )

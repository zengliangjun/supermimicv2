"""Differentiable world model environment.

Replaces the physics simulator with a learned ``Dynamics`` + ``StateRepresentation``
while a :class:`~supermimic.base.semantics.task_source.TaskSource` supplies the
per-step goals (a reference clip for tracking, a twist command for velocity).
Follows a template-method pattern inspired by mjlab's ManagerBasedRlEnv:

  reset()  →  _on_reset()  →  get_observations()
  step()   →  _wm_step()  →  _compute_commands()  →  get_observations()

``_wm_step`` bundles dynamics + termination + reward for one env step. The env
holds state only after ``reset()``. Subclasses implement only
``get_observations``, whose actor keys are the one thing that differs between a
single-actor policy and the multi-encoder actor, and may override
``_build_task_goals`` to emit extra per-task goal tensors.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import torch
from tensordict import TensorDict

from supermimic.base.semantics.reward import RewardFn, build_reward_fn
from supermimic.base.semantics.task_source import ReferenceTargets, TaskSource
from supermimic.base.semantics.termination import build_termination_fn
from supermimic.base.storage import ReplayBuffer

if TYPE_CHECKING:
  from supermimic.base.modules import Dynamics
  from supermimic.base.semantics.state import StateRepresentation


class WorldModelEnv(ABC):
  """Differentiable world model env.

  Owns the bundled ``_wm_step``, goal updates and the reset/observation
  plumbing, delegating everything task-specific (goals, reference targets,
  buffer fields) to its ``task_source``. ``get_observations`` is the only
  abstract method; subclasses choose how to assemble the actor observation.
  """

  def __init__(
    self,
    dynamics: Dynamics,
    representation: StateRepresentation,
    env: Any,
    batch_size: int,
    replay_buffer: ReplayBuffer,
    task_source: TaskSource,
    history_length: int,
    termination_softness: float,
    reward_fn: RewardFn | None = None,
    reward_terms: tuple[str, ...] | None = None,
    device: str = "cpu",
  ) -> None:
    self.device = device
    self.dynamics = dynamics
    self.representation = representation
    self.num_envs = batch_size
    self.replay_buffer = replay_buffer
    self.history_length = history_length
    # Assemble the default reward once from the task's reward config (the
    # single source of truth for term weights/params); the step path just calls
    # the bound callable — no second assembly in the world-model env.
    self._reward_fn: RewardFn = reward_fn or build_reward_fn(
      env, self.representation, reward_terms
    )

    # Analytic per-step reward ceiling: positive tracking-reward weights, dt-scaled.
    self.max_step_reward = env.unwrapped.step_dt * sum(
      term.weight for term in env.cfg.rewards.values() if term.weight > 0.0
    )

    # Task state (goals, reference targets, buffer columns) lives in the source.
    self.task_source = task_source
    self._num_actions = env.num_actions
    self._anchor_index = task_source.anchor_index

    if termination_softness <= 0.0:
      raise ValueError(
        f"termination_softness must be positive, got {termination_softness}"
      )
    # Assemble the soft termination once from the task's termination config (the
    # single source of truth for thresholds); time_out-style terms are skipped.
    self._termination_fn = build_termination_fn(
      env, self._anchor_index, termination_softness
    )

  # ------------------------------------------------------------------
  # Subclass surface
  # ------------------------------------------------------------------

  @abstractmethod
  def get_observations(self) -> TensorDict:
    """Build the observation TensorDict: a ``"critic"`` key plus the
    actor's input keys."""
    ...

  def _build_task_goals(self) -> None:  # noqa: B027
    """Build extra per-task goal tensors after a goal update. Default: none."""

  # ------------------------------------------------------------------
  # Template methods
  # ------------------------------------------------------------------

  @property
  def num_actions(self) -> int:
    """Dimension of the action space for the high-level policy."""
    return self._num_actions

  def reset(self, batch: TensorDict | None = None) -> TensorDict:
    """Reset buffers to ``batch`` (a fresh ``sample_initial_states()`` by
    default) and refresh goals."""
    if batch is None:
      batch = self.sample_initial_states()
    self.aux_state, self.rep_state = self._unpack_initial_states(batch)
    self.joint_state = self.representation.joint_state(self.rep_state)
    # Raw policy outputs (pre-scale/offset). Dynamics handles the transform;
    # the reward path consumes these directly.
    self.last_actions = batch["prev_action"].detach()
    self.sim_ctx = batch["sim_ctx"]
    self._on_reset(batch)
    return self.get_observations()

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, object]]:
    next_aux_state, next_rep_state, next_joint_state, term_prob, rewards = (
      self._wm_step(
        self.rep_state,
        self.aux_state,
        actions,
        self.last_actions,
        self.sim_ctx,
      )
    )
    self.rep_state = next_rep_state
    self.aux_state = next_aux_state
    self.joint_state = next_joint_state
    self.last_actions = actions

    self._compute_commands()

    if self.history_length > 1:
      self._past_sensors = torch.cat(
        [self._past_sensors[:, 1:], self._latest_sensor.unsqueeze(1)], dim=1
      )
    self._latest_sensor = self._synth_sensor()

    return self.get_observations(), rewards, term_prob, {}

  def _synth_sensor(self) -> torch.Tensor:
    """Synthesize the actor's sensor from the current WM state."""
    return self.representation.compute_actor_sensor(
      self.rep_state,
      self.sim_ctx,
      aux_state=self.aux_state,
      joint_state=self.joint_state,
      last_action=self.last_actions,
      noisy=True,
    )

  def _sensor_history(self) -> torch.Tensor:
    """The ``(B, history_length, sensor_dim)`` window; newest frame last."""
    latest = self._latest_sensor.unsqueeze(1)
    if self.history_length == 1:
      return latest
    return torch.cat([self._past_sensors, latest], dim=1)

  def _critic_obs(self) -> torch.Tensor:
    """The privileged critic input — full WM state, not the actor's sensor obs."""
    return torch.cat([self.rep_state, self._wm_goal_obs, self.sim_ctx], dim=-1)

  def _wm_step(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    action: torch.Tensor,
    last_action: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bundled dynamics + termination + reward for one env step.

    Returns ``(next_aux_state, next_rep_state, next_joint_state, term_prob,
    reward)``. ``action`` / ``last_action`` are raw policy outputs; Dynamics
    applies the scale/offset transform internally. Termination and reward both
    score the post-step state against the cached reference targets, the way the
    simulator scores it before advancing the task.
    """
    next_aux_state, next_rep_state = self.dynamics(
      rep_state, action, aux_state, sim_ctx
    )
    next_joint_state = self.representation.joint_state(next_rep_state)
    ref = self._ref_targets
    term_prob = self._compute_term_prob(next_aux_state, ref)
    reward = self._reward_fn(
      self,
      next_aux_state,
      next_rep_state,
      next_joint_state,
      action,
      last_action,
      ref,
    )
    return next_aux_state, next_rep_state, next_joint_state, term_prob, reward

  def _compute_term_prob(
    self,
    aux_state: torch.Tensor,
    ref: ReferenceTargets | None,
  ) -> torch.Tensor:
    """Soft termination from the task's declared threshold terms."""
    return self._termination_fn(aux_state, ref)

  def _on_reset(self, batch: TensorDict) -> None:
    """Restore the task state from the sampled batch and refresh goals."""
    self.task_source.reset(batch)
    self._update_goal()
    if self.history_length > 1:
      self._past_sensors = self._warmstart_past_sensors(
        batch["sensor_window"], batch["pad_mask"]
      )
    self._latest_sensor = self._synth_sensor()

  def _compute_commands(self) -> None:
    """Advance the task source one step and refresh goals."""
    self.task_source.advance()
    self._update_goal()

  def _update_goal(self) -> None:
    """Refresh the reference targets and rebuild every task goal."""
    self.task_source.update(self.aux_state)
    self._ref_targets = self.task_source.reference()
    self._wm_goal_obs = self.task_source.wm_goal
    self._actor_goal_obs = self.task_source.actor_goal
    self._build_task_goals()

  # ------------------------------------------------------------------
  # Shared helpers
  # ------------------------------------------------------------------

  def sample_initial_states(self) -> TensorDict:
    """Sample initial state snapshots from the replay buffer.

    With history_length > 1 the warm start draws the init state 1-step
    (H-independent) and keeps its real in-episode predecessors to seed the ring:
    ``sensor_window`` holds the H sensor frames ending at the init state, and
    ``pad_mask`` flags its clamp-padded slots.
    """
    if self.history_length == 1:
      return self.replay_buffer.sample(1, self.num_envs).squeeze(1)
    window, padded = self.replay_buffer.sample_causal(
      self.history_length, self.num_envs
    )
    batch = window[:, -1]
    batch["sensor_window"] = window["actor_obs"]
    batch["pad_mask"] = padded
    return batch

  def _warmstart_past_sensors(
    self, sensor_window: torch.Tensor, pad_mask: torch.Tensor
  ) -> torch.Tensor:
    """Noise the sampled predecessor window; clamp-padded slots (before the
    episode start) share the oldest real frame's single noise realization, the
    way the real-sim ring's reset padding does."""
    noisy = self.representation.add_proprio_noise(sensor_window[:, :-1])
    pad = pad_mask[:, :-1]  # padding is a leading run (sample_causal)
    first_real = (~pad).int().argmax(dim=1)
    shared = noisy[torch.arange(self.num_envs, device=self.device), first_real]
    return torch.where(pad.unsqueeze(-1), shared.unsqueeze(1), noisy)

  def _unpack_initial_states(
    self, batch: TensorDict
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract (aux_state, rep_state) from a sampled batch."""
    full_states = batch["state"]
    aux_state = self.representation.extract_aux_state(full_states)
    rep_state = self.representation.represent(full_states)
    return aux_state.detach(), rep_state.detach()

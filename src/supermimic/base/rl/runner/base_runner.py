from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from supermimic.base.modules import Dynamics
from supermimic.base.rl.algo.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.base.semantics.context import SimContext
from supermimic.base.semantics.reward.kernels import has_reward_kernel
from supermimic.base.semantics.state import (
  StateRepresentation,
  create_representation,
  infer_full_state_dim,
)
from supermimic.base.semantics.task_source import build_task_source
from supermimic.base.storage import FieldSpec, ReplayBuffer
from supermimic.base.utils.checkpoints import resolve_checkpoint_dir, save_run_config
from supermimic.base.utils.helpers import (
  extract_action_scale_offset,
  unpack_obs_dims,
)
from supermimic.base.utils.logger import Logger


@dataclass
class BaseRunnerCfg:
  """Shared configuration fields for all runners."""

  run_name: str | None = None
  checkpoint_dir: str | None = None
  headless: bool = True
  buffer_size: int = 1000
  representation: str = "gencoord"  # "gencoord" or "maxcoord"
  actor_obs: str = "rep_state"  # "rep_state" or "proprio"
  log_interval: int = 10
  save_interval: int = 1000
  history_length: int = 1
  termination_softness: float = 0.05
  dynamics_hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
  wm_reward_terms: tuple[str, ...] | None = None
  """Reward terms the world model can evaluate. ``None`` (default) demands a WM
  kernel for *every* term in the task config; set a subset for tasks whose
  config also carries contact/history terms the world model cannot compute."""
  wm: WorldModelLearnerCfg = field(default_factory=WorldModelLearnerCfg)


@dataclass
class WorldModel:
  """The world model plus the env dimensions and task source that sized it."""

  representation: StateRepresentation
  dynamics: Dynamics
  sim_context: SimContext
  task_source: Any
  num_goals: int
  num_actions: int

  def bundle(self) -> dict:
    """The ``world_model.pt`` contents."""
    return {
      "dynamics": self.dynamics.state_dict(),
      "sim_context": self.sim_context.state_dict(),
    }

  def load_bundle(self, bundle: dict) -> None:
    """Load a ``world_model.pt`` bundle."""
    self.dynamics.load_state_dict(bundle["dynamics"])
    self.sim_context.load_state_dict(bundle["sim_context"])


def build_world_model(cfg: BaseRunnerCfg, env, device: str) -> WorldModel:
  """Construct the representation and dynamics for ``env`` sized by ``cfg``.

  Resets ``env`` to read its observation dimensions.
  """
  if cfg.history_length > 1 and cfg.actor_obs != "proprio":
    raise RuntimeError(
      "history_length > 1 requires actor_obs='proprio' (--runner.actor-obs proprio)"
    )

  obs, _ = env.reset()
  num_full_state, num_goals = _obs_dims(obs, env.unwrapped, cfg.representation)
  num_actions = env.num_actions

  print(f"[INFO] State Dim: {num_full_state}, Goal Dim: {num_goals}")

  sim_context = SimContext.from_env(env.unwrapped)
  sim_ctx_dim = sim_context.output_dim
  print(
    f"[INFO] Sim Context: {sim_ctx_dim} dim ({[s.name for s in sim_context.specs]})"
  )

  default_joint_pos = env.unwrapped.scene["robot"].data.default_joint_pos[0].to(device)
  representation = create_representation(
    cfg.representation,
    num_full_state,
    num_actions,
    env.unwrapped.step_dt,
    env.unwrapped.cfg.decimation,
    default_joint_pos,
    actor_obs_mode=cfg.actor_obs,
  ).to(device)

  task_source = build_task_source(env.unwrapped, representation, device)
  representation.bind(env.unwrapped, sim_context, task_source)

  print(
    f"[INFO] Representation: {cfg.representation} "
    f"(full={representation.full_state_dim}, rep={representation.rep_state_dim}, "
    f"pred={representation.prediction_dim})"
  )

  action_scale, action_offset = extract_action_scale_offset(env)
  dynamics = Dynamics(
    representation,
    num_actions,
    sim_ctx_dim,
    action_scale,
    action_offset,
    hidden_dims=cfg.dynamics_hidden_dims,
  ).to(device)

  return WorldModel(
    representation=representation,
    dynamics=dynamics,
    sim_context=sim_context,
    task_source=task_source,
    num_goals=num_goals,
    num_actions=num_actions,
  )


def load_checkpoint(checkpoint_dir: str, wm: WorldModel, device: str) -> None:
  """Warm-start ``wm`` from a local checkpoint directory's world-model bundle."""
  print(f"[INFO] Loading World Model from local checkpoint: {checkpoint_dir}")
  ckpt_dir = resolve_checkpoint_dir(checkpoint_dir)
  wm.load_bundle(torch.load(ckpt_dir / "world_model.pt", map_location=device))


def _obs_dims(obs: TensorDict, env: Any, representation: str) -> tuple[int, int]:
  """Full-state / goal widths the world model is built around.

  Clip-driven tasks publish ``full_state`` / ``goal`` obs groups that fix both
  widths. Commanded tasks (e.g. velocity tracking) have neither, so derive them
  from the representation's own layout and the robot; with no reference clip
  there is no motion slot, hence no motion goal width.
  """
  if "full_state" in obs and "goal" in obs:
    return unpack_obs_dims(obs)
  num_full_state = infer_full_state_dim(representation, env)
  print(
    f"[INFO] Goal width from the task source: full_state={num_full_state} "
    f"(representation '{representation}'), goal=0."
  )
  return num_full_state, 0


class Ratio:
  def __init__(self, ratio: float) -> None:
    self._ratio = ratio
    self._prev: int | None = None

  def __call__(self, step: int) -> int:
    step = int(step)
    if self._ratio == 0:
      return 0
    if self._ratio < 0:
      return 1
    if self._prev is None:
      self._prev = step
      return 1
    repeats = int((step - self._prev) * self._ratio)
    self._prev += repeats / self._ratio
    return repeats


class BaseRunner[CfgT: BaseRunnerCfg]:
  """Base class with shared initialization for all runners.

  Handles: env dimension extraction, representation creation, world model
  setup, replay buffer, action manager, and logger. Subclasses implement
  ``_init_policy()`` for their specific policy setup.
  """

  cfg: CfgT

  def __init__(
    self,
    env,
    cfg: CfgT,
    task_id: str,
    device: str = "cuda:0",
  ):
    self.env = env
    self.cfg = cfg
    self.task_id = task_id
    self.device = device

    self._init_common()
    self._init_policy()

    self.logger = Logger(
      run_name=cfg.run_name,
      num_envs=env.num_envs,
      max_episode_length=env.max_episode_length,
      device=device,
    )

  def _init_common(self) -> None:
    wm = build_world_model(self.cfg, self.env, self.device)
    self._wm = wm
    self._representation = wm.representation
    self._dynamics = wm.dynamics
    self._sim_context = wm.sim_context
    self._num_goals = wm.num_goals
    self._num_actions = wm.num_actions

    if self.cfg.checkpoint_dir is not None:
      load_checkpoint(self.cfg.checkpoint_dir, wm, self.device)

    self.action_manager = self.env.unwrapped.action_manager
    # The runner, WM env and reset sampler share one task-state definition.
    self.task_source = wm.task_source
    self._resolve_reward_terms()

    self.replay_buffer = ReplayBuffer(
      schema=self._buffer_schema(),
      buffer_size=self.cfg.buffer_size,
      num_envs=self.env.num_envs,
      device=self.device,
      # Keep the buffer on CPU to save GPU memory; sampled windows move to
      # ``device`` on demand.
      storage_device="cpu",
    )
    self.world_model_learner = WorldModelLearner(
      self._dynamics, self._representation, self.cfg.wm, device=self.device
    )

    self._pending_norm_updates: list[tuple] = []
    self._sim_history: torch.Tensor | None = None

  def _seed_sim_history(self) -> None:
    """Seed the real-sim obs-history ring with the noised current sensor."""
    if self.cfg.history_length == 1:
      return
    seed = self._representation.add_proprio_noise(
      self.env.get_observations()["actor"].to(self.device)
    )
    self._sim_history = seed.unsqueeze(1).repeat(1, self.cfg.history_length, 1)

  def _collection_history(self, sensor: torch.Tensor) -> torch.Tensor:
    """The ``(B, history_length, sensor_dim)`` window for a real-sim actor step.
    history_length > 1 needs ``_seed_sim_history()`` first."""
    if self.cfg.history_length == 1:
      return sensor.unsqueeze(1)
    assert self._sim_history is not None
    return self._sim_history

  def _advance_sim_history(self, next_actor: torch.Tensor, dones: torch.Tensor) -> None:
    """Append the noised next sensor; rows whose episode just reset repeat that
    single realization, matching the warm-start padding."""
    if self.cfg.history_length == 1:
      return
    assert self._sim_history is not None
    next_sensor = self._representation.add_proprio_noise(next_actor)
    shifted = torch.cat([self._sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
    reset = dones.bool().view(-1, 1, 1)
    self._sim_history = torch.where(reset, next_sensor.unsqueeze(1), shifted)

  def _policy_input_dims(self) -> tuple[int, int]:
    """Compute actor and critic input dimensions from the representation."""
    actor_dim = self._representation.actor_obs_dim(
      self._num_actions,
      self.task_source.actor_goal_dim(self._num_goals),
      self.cfg.history_length,
    )
    critic_dim = (
      self._representation.rep_state_dim
      + self._num_goals
      + self._sim_context.output_dim
    )
    return actor_dim, critic_dim

  def _build_mlp(
    self,
    name: str,
    input_dim: int,
    output_dim: int,
    hidden_dims: tuple[int, ...],
    **kwargs: object,
  ) -> nn.Module:
    """Build an MLPModel with input obs normalization."""
    obs = TensorDict(
      {name: torch.zeros(1, input_dim, device=self.device)},
      batch_size=[1],
      device=self.device,
    )
    return MLPModel(
      obs=obs,
      obs_groups={name: [name]},
      obs_set=name,
      output_dim=output_dim,
      hidden_dims=hidden_dims,
      obs_normalization=True,
      **kwargs,
    ).to(self.device)

  @property
  def _stores_actor_obs(self) -> bool:
    """The buffer carries the real sensor only for its sole reader, the
    history warm-start (``WorldModelEnv.sample_initial_states``)."""
    return (
      self._representation.actor_obs_mode == "proprio" and self.cfg.history_length > 1
    )

  def _resolve_reward_terms(self) -> None:
    """Keep only the reward terms the world model can evaluate, if unset.

    Clip-driven tasks leave this ``None``, which demands a WM kernel for every
    term (the tracking contract). A commanded task's config also carries
    contact/history terms the world model does not model (foot gait, foot slip,
    ...), so default to exactly the terms that have a kernel.
    """
    if self.cfg.wm_reward_terms is not None:
      return
    if self.task_source.reference_motion() is not None:
      return
    reward_names = list(self.env.unwrapped.cfg.rewards)
    self.cfg.wm_reward_terms = tuple(n for n in reward_names if has_reward_kernel(n))
    skipped = [n for n in reward_names if n not in self.cfg.wm_reward_terms]
    print(f"[INFO] WM reward terms: {list(self.cfg.wm_reward_terms)}")
    print(f"[INFO] Reward terms skipped (not WM-computable): {skipped}")

  def _buffer_schema(self) -> dict[str, FieldSpec]:
    """Override to customize the replay buffer schema (e.g. extra fields)."""
    schema = {
      "state": FieldSpec(self._representation.full_state_dim),
      "action": FieldSpec(self._num_actions),
      "prev_action": FieldSpec(self._num_actions),
      # Task-state columns the source needs to restore a sampled mid-episode
      # step (clip frame for tracking, twist command for velocity).
      **self.task_source.buffer_fields(),
      "terminated": FieldSpec(dtype=torch.bool),
      "truncated": FieldSpec(dtype=torch.bool),
    }
    if self._stores_actor_obs:
      schema["actor_obs"] = FieldSpec(
        self._representation.proprio_obs_dim(self._num_actions)
      )
    schema["sim_ctx"] = FieldSpec(self._sim_context.output_dim)
    return schema

  def _init_policy(self) -> None:
    """Subclasses implement this to create their policy learner."""
    raise NotImplementedError

  def _step_and_store(
    self,
    actions: torch.Tensor,
    curr_states: torch.Tensor,
    actor_td: TensorDict | None = None,
    extra_fields: dict[str, torch.Tensor] | None = None,
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, object]]:
    """Step the env and write the transition to the replay buffer.

    When given, ``actor_td`` is queued for the actor-normalizer update.
    """
    raw_actions = actions.detach().clone()
    prev_action = self.action_manager.action.clone()

    next_obs, rewards, dones, extras = self.env.step(actions)

    truncated = extras.get(
      "time_outs",
      torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device),
    )
    terminated = dones.bool() & ~truncated

    fields: dict[str, torch.Tensor] = {
      "state": curr_states,
      "action": raw_actions,
      "prev_action": prev_action,
      "terminated": terminated,
      "truncated": truncated,
      # Pre-step task state, snapshotted by ``task_source.sync()`` before the step.
      **self.task_source.observe(),
    }
    if extra_fields:
      fields.update(extra_fields)
    self.replay_buffer.insert(TensorDict(fields, batch_size=[self.env.num_envs]))

    if actor_td is not None:
      self._pending_norm_updates.append(
        (
          curr_states.clone(),
          raw_actions.clone(),
          actor_td.detach().clone(),
        )
      )
    return next_obs, rewards, dones, extras

  def _flush_normalization(self) -> None:
    """Apply queued normalizer updates. Call outside ``inference_mode()``."""
    if not self._pending_norm_updates:
      return
    states, actions, actor_inputs = zip(*self._pending_norm_updates, strict=True)
    self.world_model_learner.update_normalization(torch.cat(states), torch.cat(actions))
    self._update_actor_normalization(actor_inputs)
    self._pending_norm_updates.clear()

  def _update_actor_normalization(self, actor_inputs: tuple[TensorDict, ...]) -> None:
    """Subclasses override to update the actor obs normalizer."""
    raise NotImplementedError

  def _create_log_dir(self, *extra_parts: str) -> Path:
    """Create and return a timestamped log directory."""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = Path("logs", self.task_id, *extra_parts, timestamp)
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Logging to {log_dir}")
    return log_dir

  def _init_logging(self, log_dir: Path) -> None:
    """Persist the run config locally and point the TensorBoard logger here."""
    save_run_config(log_dir, self.env.cfg, self.cfg)
    self.logger.set_log_dir(str(log_dir / "tensorboard"))
    print(f"[INFO] Run name: {self.cfg.run_name or log_dir.name}")

  def _cleanup(self) -> None:
    """Close environment and flush the TensorBoard logger."""
    env_close_fn = getattr(self.env, "close", None)
    if env_close_fn:
      env_close_fn()
    self.logger.close()

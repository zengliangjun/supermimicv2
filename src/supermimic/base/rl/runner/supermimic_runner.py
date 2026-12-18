from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

import torch
import tyro
from tensordict import TensorDict

from mjlabext.utils.compile import compile_or_eager
from supermimic.base.envs.multi_task_world_model_env import MultiTaskWorldModelEnv
from supermimic.base.modules import MultiEncoderAE, build_mlp
from supermimic.base.rl.algo.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearner,
  BpttPolicyLearnerCfg,
)
from supermimic.base.rl.runner.base_runner import (
  BaseRunner,
  BaseRunnerCfg,
  Ratio,
  WorldModel,
)
from supermimic.base.rl.runner.exporter import export_actor_as_onnx
from supermimic.base.rl.runner.reset_sampling import ReturnSamplerCfg
from supermimic.base.semantics.command import (
  TasksCfg,
  TaskSpec,
  build_actor_obs_td,
  resolve_task_specs,
)
from supermimic.base.utils.checkpoints import log_model_artifact

BpttCfg = Annotated[BpttPolicyLearnerCfg, tyro.conf.subcommand(name="bptt")]
ActorCriticCfg = Annotated[
  ActorCriticPolicyLearnerCfg, tyro.conf.subcommand(name="actor-critic")
]


@dataclass
class SuperMimicRunnerCfg(BaseRunnerCfg):
  max_iterations: int = 1000000
  replay_ratio: int = 16
  latent_dim: int = 32
  actor_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
  critic_hidden_dims: tuple[int, ...] = (256, 128)
  latent_bc_weight: float = 1e-1
  """Weight on the latent BC loss pulling non-anchor encoders toward the
  anchor encoder's latent on the same state. 0 disables."""
  tasks: TasksCfg = field(default_factory=TasksCfg)
  """Per-task hyperparameters."""
  slot_mix: dict[str, float] = field(default_factory=dict)
  """Fractional slot allocation per task. Must sum to 1.0."""
  policy: BpttCfg | ActorCriticCfg = field(default_factory=ActorCriticCfg)

  sampling_mode: Literal["uniform", "adaptive", "start", "return"] = "return"
  """RSI reset distribution: 'return' (concentrate resets on the bins where the
  policy earns low return; see ReturnSampler) or one of mjlab's native modes.
  train.py resolves this into the motion command's cfg before the env is built
  ('return' drives mjlab's 'external' mode)."""
  return_sampler: ReturnSamplerCfg = field(default_factory=ReturnSamplerCfg)


def build_actor(
  cfg: SuperMimicRunnerCfg,
  wm: WorldModel,
  device: str,
  task_specs: list[TaskSpec] | None = None,
) -> MultiEncoderAE:
  """Actor sized by ``cfg`` over compatible task slots."""
  if task_specs is None:
    task_specs = resolve_task_specs(cfg.tasks, wm.representation, wm.num_goals, device)
    task_specs = [ts for ts in task_specs if ts.supports(wm.task_source)]
  if not task_specs:
    raise RuntimeError("No task slot is compatible with this env's task source.")
  representation = wm.representation
  obs_dim = (
    representation.rep_state_dim
    if cfg.actor_obs == "rep_state"
    else representation.proprio_obs_dim(wm.num_actions)
  )
  return MultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=wm.num_actions,
    task_specs=task_specs,
    slot_mix=cfg.slot_mix,
    latent_dim=cfg.latent_dim,
    hidden_dims=cfg.actor_hidden_dims,
    latent_bc_weight=cfg.latent_bc_weight,
    history_length=cfg.history_length,
  ).to(device)


class SuperMimicRunner(BaseRunner[SuperMimicRunnerCfg]):
  """Trains WM + multi-encoder actor end-to-end via BPTT/AC.

  Slots are contiguous blocks of the env batch; each block routes through its
  task's encoder. Task specs differ in goal modality and source compatibility.
  """

  def _init_policy(self) -> None:
    task_specs = resolve_task_specs(
      self.cfg.tasks, self._representation, self._wm.num_goals, self.device
    )
    task_specs = [ts for ts in task_specs if ts.supports(self.task_source)]
    if not task_specs:
      raise RuntimeError("No task slot is compatible with this env's task source.")
    # Allocate slots over the tasks that exist: the configured mix, or an even
    # split when it names none of them (e.g. the motion/velocity default on a
    # velocity-only task).
    mix = {ts.name: self.cfg.slot_mix.get(ts.name, 0.0) for ts in task_specs}
    if not any(weight > 0.0 for weight in mix.values()):
      mix = {ts.name: 1.0 / len(task_specs) for ts in task_specs}
    self.cfg.slot_mix = mix

    actor = build_actor(self.cfg, self._wm, self.device, task_specs)
    self._active_task_specs = [
      ts for ts in actor.task_specs if self.cfg.slot_mix.get(ts.name, 0.0) > 0.0
    ]

    print("[INFO] Sim slot ranges:")
    for ts, (lo, hi) in zip(
      actor.task_specs, actor.slot_ranges(self.env.num_envs), strict=True
    ):
      print(f"  {ts.name}: [{lo}, {hi}) — goal_dim={ts.goal_dim}")
    _, critic_input_dim = self._policy_input_dims()
    critic = build_mlp(
      critic_input_dim,
      self.cfg.critic_hidden_dims,
      output_dim=1,
    ).to(self.device)

    policy_cfg = self.cfg.policy

    self.wm_env = MultiTaskWorldModelEnv(
      dynamics=self._dynamics,
      representation=self._representation,
      env=self.env,
      batch_size=policy_cfg.batch_size,
      replay_buffer=self.replay_buffer,
      task_source=self.task_source,
      task_specs=self._active_task_specs,
      history_length=self.cfg.history_length,
      termination_softness=self.cfg.termination_softness,
      reward_terms=self.cfg.wm_reward_terms,
      device=self.device,
    )
    if torch.cuda.is_available():
      self.wm_env.step = compile_or_eager(self.wm_env.step, name="wm_env.step")
      self.wm_env.reset = compile_or_eager(self.wm_env.reset, name="wm_env.reset")

    self._configure_reset_sampling()

    if isinstance(policy_cfg, ActorCriticPolicyLearnerCfg):
      self.policy_learner = ActorCriticPolicyLearner(
        actor, critic, self.wm_env, policy_cfg, device=self.device
      )
    else:
      self.policy_learner = BpttPolicyLearner(
        actor, self.wm_env, policy_cfg, device=self.device
      )

  def _build_sim_obs_td(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    sim_actor_obs: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> TensorDict:
    proprio = self.cfg.actor_obs == "proprio"
    sensor = self._representation.compute_actor_sensor(
      rep_state,
      sim_ctx,
      aux_state=aux_state,
      sim_actor_obs=sim_actor_obs if proprio else None,
      noisy=proprio,
    )
    goals = {
      ts.name: ts.extract_training_goal(self.task_source, aux_state)
      for ts in self._active_task_specs
    }
    return build_actor_obs_td(goals, self._collection_history(sensor))

  def _configure_reset_sampling(self) -> None:
    self.task_source.configure_reset_sampling(
      self.cfg,
      num_envs=self.env.num_envs,
      max_step_reward=self.wm_env.max_step_reward,
      device=self.device,
    )

  def step(self) -> int:
    with torch.inference_mode():
      obs = self.env.get_observations()
      curr_states = obs["full_state"].to(self.device)
      sim_actor_obs = obs["actor"].to(self.device)

      # Pre-step task state; env.step() advances the command term in place.
      self.task_source.sync(self.env.unwrapped)

      rep_state = self._representation.represent(curr_states)
      aux_state = self._representation.extract_aux_state(curr_states)
      sim_ctx = self._sim_context.read(self.env.unwrapped)
      actor_td = self._build_sim_obs_td(rep_state, aux_state, sim_actor_obs, sim_ctx)

      actions = self.policy_learner.actor(actor_td)
      actions = actions + torch.randn_like(actions) * self.policy_learner.cfg.noise

      extra_fields = {"sim_ctx": sim_ctx}
      if self._stores_actor_obs:
        extra_fields["actor_obs"] = sim_actor_obs

      next_obs, rewards, dones, extras = self._step_and_store(
        actions,
        curr_states,
        actor_td=actor_td,
        extra_fields=extra_fields,
      )
      self._advance_sim_history(next_obs["actor"].to(self.device), dones)
      terminated = self.env.unwrapped.termination_manager.terminated
      self.logger.process_env_step(rewards, terminated, extras)

      manager = self.env.unwrapped.termination_manager
      truncated = manager.time_outs.to(self.device, torch.bool)
      self.task_source.record_reset_step(rewards, terminated, truncated, manager)

    self._flush_normalization()
    return self.env.num_envs

  def _update_actor_normalization(self, actor_inputs: tuple[TensorDict, ...]) -> None:
    self.policy_learner.actor.train()
    for actor_td in actor_inputs:
      self.policy_learner.actor.update_normalization(actor_td)

  def auxiliary_update(self) -> dict[str, float]:
    """Per-iteration work outside WM/actor learning, e.g. an auxiliary learner.

    Runs once per training update, after the world-model and policy updates; the
    returned metrics are merged into the logged loss dictionary. Default: none.
    """
    return {}

  def _save_checkpoint(self, log_dir: Path) -> list[str]:
    """Write this run's checkpoints into ``log_dir``; returns their paths."""
    world_model_path = str(log_dir / "world_model.pt")
    actor_path = str(log_dir / "actor.pt")
    torch.save(self._wm.bundle(), world_model_path)
    torch.save(self.policy_learner.actor.state_dict(), actor_path)
    checkpoint_files = [world_model_path, actor_path]
    critic = getattr(self.policy_learner, "critic", None)
    if critic is not None:
      critic_path = str(log_dir / "critic.pt")
      torch.save(critic.state_dict(), critic_path)
      checkpoint_files.append(critic_path)
    # Skip ONNX export on huge datasets, and on tasks with no instance table.
    frames = self.task_source.frame_count
    if (
      self._representation.actor_obs_mode == "proprio"
      and frames is not None
      and frames <= 15_000
    ):
      checkpoint_files += export_actor_as_onnx(
        actor=self.policy_learner.actor,
        env=self.env.unwrapped,
        path=str(log_dir),
        run_name=self.cfg.run_name or log_dir.name,
        term_widths=self._representation.proprio_term_widths(self._num_actions),
      )
    return checkpoint_files

  def run(self) -> None:
    log_dir = self._create_log_dir()
    self._init_logging(log_dir)

    self.env.reset()
    self._seed_sim_history()

    print(f"[INFO] Starting training loop for {self.cfg.max_iterations} iterations...")

    should_train = Ratio(
      self.env.num_envs
      / self.cfg.wm.num_batches
      / self.cfg.wm.batch_size
      / self.cfg.wm.horizon
      * self.cfg.replay_ratio
    )

    num_collected_steps = 0
    start_time = time.time()
    wm_learn_time = 0.0
    policy_learn_time = 0.0
    loss_dict: dict[str, torch.Tensor] = {}
    log_count = 0
    uploader = ThreadPoolExecutor(max_workers=1)
    upload: Future | None = None

    for step in range(self.cfg.max_iterations):
      num_collected_steps += self.step()

      for _ in range(should_train(step)):
        if self.replay_buffer.num_transitions < self.cfg.wm.horizon:
          continue

        data = (
          self.replay_buffer.sample(self.cfg.wm.horizon, self.cfg.wm.batch_size)
          for _ in range(self.cfg.wm.num_batches)
        )

        start_wm_time = time.time()
        wm_logs = self.world_model_learner.update(data)
        wm_learn_time += time.time() - start_wm_time

        start_policy_time = time.time()
        policy_logs = self.policy_learner.update()
        policy_learn_time += time.time() - start_policy_time

        loss_dict.update(wm_logs)
        loss_dict.update(policy_logs)
        loss_dict.update(self.auxiliary_update())

      if step % self.cfg.log_interval == 0:
        elapsed_time = time.time() - start_time
        total_train_time = wm_learn_time + policy_learn_time
        collect_time = elapsed_time - total_train_time

        self.logger.log(
          it=log_count,
          total_it=self.cfg.max_iterations // self.cfg.log_interval,
          collect_time=collect_time,
          wm_learn_time=wm_learn_time,
          policy_learn_time=policy_learn_time,
          loss_dict=loss_dict,
          num_collected_steps=num_collected_steps,
        )

        log_count += 1
        start_time = time.time()
        wm_learn_time = 0
        policy_learn_time = 0
        num_collected_steps = 0

      if step % self.cfg.save_interval == 0:
        # The previous version must be logged before its files are overwritten.
        if upload is not None:
          upload.result()
        checkpoint_files = self._save_checkpoint(log_dir)
        upload = uploader.submit(log_model_artifact, checkpoint_files, str(log_dir))

    uploader.shutdown()
    self._cleanup()

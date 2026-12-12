"""Reference-clip task source and its registration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from tensordict import TensorDict

from supermimic.base.semantics.task_source import (
  KinematicsBinding,
  ReferenceTargets,
  TaskSource,
  register_task_source,
)
from supermimic.base.storage import FieldSpec
from supermimic.tasks.tracking.goal_spec import (
  actor_goal_dim as motion_actor_goal_dim,
)
from supermimic.tasks.tracking.goal_spec import (
  compute_wm_goal,
)
from supermimic.tasks.tracking.reset_sampling import ReturnSampler

if TYPE_CHECKING:
  from mjlab.tasks.tracking.mdp.commands import MotionLoader

  from supermimic.base.semantics.state import StateRepresentation


class MotionTaskSource(TaskSource):
  """Reference-clip task: goals and targets advance one motion frame per step."""

  def __init__(
    self,
    motion_cmd: Any,
    representation: StateRepresentation,
    device: str = "cpu",
  ) -> None:
    self.motion_cmd = motion_cmd
    self.motion = motion_cmd.motion
    self._representation = representation
    self._device = device
    self.anchor_index = motion_cmd.motion_anchor_body_index
    self.sampling_mode = motion_cmd.cfg.sampling_mode
    self.frame_count = int(self.motion.time_step_total)
    self.bin_count = int(motion_cmd.bin_count)
    self._times = torch.zeros(0, dtype=torch.long, device=device)
    self._reference: ReferenceTargets | None = None
    self._sampler: ReturnSampler | None = None
    self.wm_goal: torch.Tensor
    self.actor_goal: torch.Tensor

  def sync(self, env: Any) -> None:
    self._times = env.command_manager.get_term("motion").time_steps.to(self._device).clone()

  def reset(self, batch: TensorDict) -> None:
    self._times = batch["motion_time"]

  def advance(self) -> None:
    """Advance the reference clip one frame, clamped at clip ends."""
    next_times = self._times + 1
    ends = self.motion.motion_ends
    pos = torch.searchsorted(ends, next_times).clamp(max=ends.numel() - 1)
    at_end = ends[pos] == next_times
    self._times = torch.where(at_end, self._times, next_times)

  def update(self, aux_state: torch.Tensor) -> None:
    self._reference = ReferenceTargets(*self.motion.body_state(self._times))
    self.wm_goal, self.actor_goal = compute_wm_goal(
      self.motion, self._times, aux_state
    )

  def actor_goal_at(self, aux_state: torch.Tensor) -> torch.Tensor:
    return compute_wm_goal(self.motion, self._times, aux_state)[1]

  def actor_goal_dim(self, wm_goal_dim: int) -> int:
    return motion_actor_goal_dim(wm_goal_dim)

  def reference(self) -> ReferenceTargets | None:
    return self._reference

  def reference_motion(self) -> tuple[MotionLoader, torch.Tensor] | None:
    return self.motion, self._times

  def kinematics(self, env: Any) -> KinematicsBinding:
    return KinematicsBinding(self.motion.fk, self.motion_cmd.body_indexes)

  @property
  def body_names(self) -> tuple[str, ...]:
    return tuple(self.motion_cmd.cfg.body_names)

  def observe(self) -> dict[str, torch.Tensor]:
    return {"motion_time": self._times}

  def buffer_fields(self) -> dict[str, FieldSpec]:
    return {"motion_time": FieldSpec(dtype=torch.long)}

  def frame_index(self) -> torch.Tensor | None:
    return self._times

  def clip_end(self, termination_manager: Any) -> torch.Tensor | None:
    return termination_manager.get_term("motion_end")

  def set_sampling_distribution(self, weights: torch.Tensor) -> None:
    self.motion_cmd.set_sampling_distribution(weights)

  def configure_reset_sampling(
    self,
    cfg: Any,
    num_envs: int,
    max_step_reward: float,
    device: str,
  ) -> None:
    expected = "external" if cfg.sampling_mode == "return" else cfg.sampling_mode
    if self.sampling_mode != expected:
      raise RuntimeError(
        f"runner sampling_mode='{cfg.sampling_mode}' needs the motion command "
        f"in '{expected}' mode but the env was built with '{self.sampling_mode}'; "
        "resolve it into the env cfg before env creation ('external' also needs "
        "an mjlab with MotionCommand external-mode support)"
      )
    if cfg.sampling_mode != "return":
      return
    self._sampler = ReturnSampler(
      cfg=cfg.return_sampler,
      bin_count=self.bin_count,
      frame_count=self.frame_count,
      num_envs=num_envs,
      max_step_reward=max_step_reward,
      device=device,
    )

  def record_reset_step(
    self,
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    termination_manager: Any,
  ) -> None:
    if self._sampler is None:
      return
    clip_end = self.clip_end(termination_manager)
    if clip_end is None:
      clip_end = torch.zeros_like(truncated)
    clip_end = clip_end.to(rewards.device, torch.bool)
    weights = self._sampler.record(
      self.frame_index(),
      rewards,
      terminated.to(rewards.device, torch.bool) & ~truncated,
      clip_end,
      truncated & ~clip_end,
    )
    if weights is not None:
      self.set_sampling_distribution(weights)


@register_task_source
def _build_motion_task_source(
  env: Any, representation: StateRepresentation, device: str
) -> MotionTaskSource | None:
  active = getattr(env.command_manager, "active_terms", ())
  if "motion" not in active:
    return None
  return MotionTaskSource(
    env.command_manager.get_term("motion"), representation, device
  )

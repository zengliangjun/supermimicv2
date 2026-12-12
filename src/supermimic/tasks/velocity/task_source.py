"""Body-frame velocity-command task source and its registration."""

from __future__ import annotations

from typing import Any

import torch
from tensordict import TensorDict

from supermimic.base.semantics.task_source import TaskSource, register_task_source
from supermimic.base.storage import FieldSpec


class VelocityCommandTaskSource(TaskSource):
  """Body-frame twist command with no reference motion.

  The command is held constant across an imagination rollout, avoiding RNG in
  the CUDA-graph-captured step.
  """

  def __init__(
    self,
    env: Any,
    command_name: str = "twist",
    device: str = "cpu",
  ) -> None:
    self._env = env
    self._command_name = command_name
    self._device = device
    self._command = torch.zeros(env.num_envs, 3, device=device)
    self._body_names = tuple(env.scene["robot"].body_names)
    self.wm_goal: torch.Tensor
    self.actor_goal: torch.Tensor

  def sync(self, env: Any) -> None:
    term = env.command_manager.get_term(self._command_name)
    self._command = term.command.to(self._device).float().clone()

  def reset(self, batch: TensorDict) -> None:
    self._command = batch["command"].to(self._device).float()

  def advance(self) -> None:
    """The command is held for the whole rollout; nothing to advance."""

  def update(self, aux_state: torch.Tensor) -> None:
    del aux_state
    self.wm_goal = self.actor_goal = self._command

  def actor_goal_at(self, aux_state: torch.Tensor) -> torch.Tensor:
    del aux_state
    return self._command

  def velocity_command(self) -> torch.Tensor | None:
    return self._command

  @property
  def body_names(self) -> tuple[str, ...]:
    return self._body_names

  def observe(self) -> dict[str, torch.Tensor]:
    return {"command": self._command}

  def buffer_fields(self) -> dict[str, FieldSpec]:
    return {"command": FieldSpec(3)}


@register_task_source
def _build_velocity_task_source(
  env: Any, representation: Any, device: str
) -> VelocityCommandTaskSource | None:
  del representation
  active = getattr(env.command_manager, "active_terms", ())
  if "twist" not in active:
    return None
  return VelocityCommandTaskSource(env, "twist", device)

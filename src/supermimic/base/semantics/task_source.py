"""Task-provided goals, reference targets and replay state.

The base env and runner depend only on this interface. Concrete task packages
register builders that inspect the real env and return a source when they support
its command terms.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import torch
from tensordict import TensorDict

from supermimic.base.storage import FieldSpec

if TYPE_CHECKING:
  from supermimic.base.semantics.state import StateRepresentation


@dataclass(frozen=True)
class ReferenceTargets:
  """Per-body world-frame reference the reward and termination score against."""

  body_pos_w: torch.Tensor
  body_quat_w: torch.Tensor
  body_lin_vel_w: torch.Tensor | None = None
  body_ang_vel_w: torch.Tensor | None = None


@dataclass(frozen=True)
class KinematicsBinding:
  """Optional task-specific FK and tracked-body selection."""

  forward_kinematics: Any | None = None
  body_indexes: Any | None = None


class TaskSource(ABC):
  """Per-step goals, reference targets and buffer fields for one task."""

  anchor_index: int = 0
  sampling_mode: str | None = None
  frame_count: int | None = None
  bin_count: int | None = None

  wm_goal: torch.Tensor
  actor_goal: torch.Tensor

  @abstractmethod
  def sync(self, env: Any) -> None:
    """Snapshot the live task state from the real env (pre-step)."""

  @abstractmethod
  def reset(self, batch: TensorDict) -> None:
    """Restore the task state of a sampled replay batch."""

  @abstractmethod
  def advance(self) -> None:
    """Advance one env step."""

  @abstractmethod
  def update(self, aux_state: torch.Tensor) -> None:
    """Recompute reference targets and goals for the current task state."""

  @abstractmethod
  def actor_goal_at(self, aux_state: torch.Tensor) -> torch.Tensor:
    """Actor-facing goal at the current task state."""

  def actor_goal_dim(self, wm_goal_dim: int) -> int:
    """Actor goal width corresponding to the env's full WM goal width."""
    return wm_goal_dim

  def reference(self) -> ReferenceTargets | None:
    return None

  def reference_motion(self) -> tuple[Any, torch.Tensor] | None:
    return None

  def velocity_command(self) -> torch.Tensor | None:
    return None

  def kinematics(self, env: Any) -> KinematicsBinding | None:
    """Task-specific FK/body selection, or ``None`` for the whole robot."""
    return None

  @property
  def body_names(self) -> tuple[str, ...]:
    raise NotImplementedError

  def observe(self) -> dict[str, torch.Tensor]:
    return {}

  def buffer_fields(self) -> dict[str, FieldSpec]:
    return {}

  def frame_index(self) -> torch.Tensor | None:
    return None

  def clip_end(self, termination_manager: Any) -> torch.Tensor | None:
    return None

  def set_sampling_distribution(self, weights: torch.Tensor) -> None:  # noqa: B027
    """Push a reset distribution into the underlying task command."""

  def configure_reset_sampling(  # noqa: B027
    self,
    cfg: Any,
    num_envs: int,
    max_step_reward: float,
    device: str,
  ) -> None:
    """Configure optional task-owned reset sampling."""

  def record_reset_step(  # noqa: B027
    self,
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    termination_manager: Any,
  ) -> None:
    """Record one real-env step for optional task-owned reset sampling."""


TaskSourceBuilder = Callable[
  [Any, "StateRepresentation", str], TaskSource | None
]
_TASK_SOURCE_BUILDERS: list[TaskSourceBuilder] = []


def register_task_source(builder: TaskSourceBuilder) -> TaskSourceBuilder:
  """Register a task-source factory; unsupported envs return ``None``."""
  _TASK_SOURCE_BUILDERS.append(builder)
  return builder


def build_task_source(
  env: Any, representation: StateRepresentation, device: str = "cpu"
) -> TaskSource:
  """Build the first registered source that supports ``env``."""
  for builder in _TASK_SOURCE_BUILDERS:
    source = builder(env, representation, device)
    if source is not None:
      return source
  active = list(getattr(env.command_manager, "active_terms", ()))
  raise ValueError(
    f"No registered task source supports the env's command terms {active}."
  )

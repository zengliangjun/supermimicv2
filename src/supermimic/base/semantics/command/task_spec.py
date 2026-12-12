"""Generic task-slot contracts and registries for the multi-encoder actor."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from tensordict import TensorDict

if TYPE_CHECKING:
  from supermimic.base.semantics.state import StateRepresentation
  from supermimic.base.semantics.task_source import TaskSource


@dataclass(frozen=True)
class ContinuousGoalSpec:
  """Slider control for one raw-goal dim (viewer UI)."""

  name: str
  min: float
  max: float
  step: float
  default: float


@dataclass(frozen=True)
class DiscreteGoalSpec:
  """Dropdown control for one raw-goal dim with a fixed value set."""

  name: str
  choices: tuple[float, ...]
  default: float


type GoalSpec = ContinuousGoalSpec | DiscreteGoalSpec


ExtractTrainingGoal = Callable[["TaskSource", torch.Tensor], torch.Tensor]
BuildInferenceGoalObs = Callable[[torch.Tensor], torch.Tensor]
PrecomputeReplayGoal = Callable[[Any], torch.Tensor]
SourceCompatibility = Callable[["TaskSource"], bool]


@dataclass(frozen=True)
class TaskSpec:
  """Contract for one task slot of the multi-encoder actor."""

  name: str
  goal_dim: int
  extract_training_goal: ExtractTrainingGoal
  goal_specs: tuple[GoalSpec, ...] = ()
  build_inference_goal_obs: BuildInferenceGoalObs | None = None
  raw_goal_dim: int = 0
  precompute_replay_goal: PrecomputeReplayGoal | None = None
  compatible_with: SourceCompatibility | None = None

  def supports(self, source: TaskSource) -> bool:
    """Whether this slot can extract goals from ``source``."""
    return self.compatible_with is None or self.compatible_with(source)


def build_actor_obs_td(
  goals_by_name: dict[str, torch.Tensor],
  history: torch.Tensor,
  critic: torch.Tensor | None = None,
) -> TensorDict:
  """Build actor history plus one ``goal_<name>`` key per task."""
  obs: dict[str, torch.Tensor] = {"history": history}
  if critic is not None:
    obs["critic"] = critic
  obs.update({f"goal_{name}": goal for name, goal in goals_by_name.items()})
  return TensorDict(obs, batch_size=[history.shape[0]], device=history.device)


@dataclass(frozen=True)
class TasksCfg:
  """Enabled task slots, in encoder order.

  Task packages may register dataclass extensions carrying their own settings;
  checkpoint reconstruction selects the extension matching the serialized keys.
  """

  enabled: tuple[str, ...] = ()


_TASKS_CFG_TYPES: list[type[TasksCfg]] = []


def register_tasks_cfg(cls: type[TasksCfg]) -> type[TasksCfg]:
  """Register a dataclass extension for checkpoint reconstruction."""
  _TASKS_CFG_TYPES.append(cls)
  return cls


def resolve_tasks_cfg_type(raw: dict[str, Any]) -> type[TasksCfg]:
  """Select the registered config type with the best serialized-field match."""
  candidates = [TasksCfg, *_TASKS_CFG_TYPES]

  def score(cls: type[TasksCfg]) -> tuple[int, int]:
    names = {field.name for field in dataclasses.fields(cls)}
    return len(names & raw.keys()), -len(names)

  return max(candidates, key=score)


TaskBuilder = Callable[["TasksCfg", "StateRepresentation", int, str], TaskSpec]
_TASK_BUILDERS: dict[str, TaskBuilder] = {}


def register_task(name: str):
  """Register a task builder under ``name`` (decorator)."""

  def deco(builder: TaskBuilder) -> TaskBuilder:
    _TASK_BUILDERS[name] = builder
    return builder

  return deco


def resolve_task_specs(
  tasks: TasksCfg,
  representation: StateRepresentation,
  num_goals: int,
  device: str = "cpu",
) -> list[TaskSpec]:
  """Build the enabled task slots, in ``tasks.enabled`` order."""
  specs: list[TaskSpec] = []
  for name in tasks.enabled:
    builder = _TASK_BUILDERS.get(name)
    if builder is None:
      raise ValueError(f"Unknown task: {name}. Registered: {sorted(_TASK_BUILDERS)}.")
    specs.append(builder(tasks, representation, num_goals, device))
  return specs

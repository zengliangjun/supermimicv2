"""Motion-tracking task slot."""

from __future__ import annotations

from typing import TYPE_CHECKING

from supermimic.base.semantics.command.task_spec import (
  TasksCfg,
  TaskSpec,
  register_task,
)
from supermimic.tasks.tracking.goal_spec import actor_goal_dim

if TYPE_CHECKING:
  from supermimic.base.semantics.state import StateRepresentation


def make_motion_task(representation: StateRepresentation, num_goals: int) -> TaskSpec:
  """Motion-tracking task: goal is the full motion target (actor side)."""
  del representation

  def extract(source, aux_state):
    return source.actor_goal_at(aux_state)

  return TaskSpec(
    name="motion",
    goal_dim=actor_goal_dim(num_goals),
    extract_training_goal=extract,
    compatible_with=lambda source: source.reference_motion() is not None,
  )


@register_task("motion")
def _build_motion_task(
  tasks: TasksCfg,
  representation: StateRepresentation,
  num_goals: int,
  device: str,
) -> TaskSpec:
  del tasks, device
  return make_motion_task(representation, num_goals)

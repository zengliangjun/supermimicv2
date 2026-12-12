"""Generic command/goal contracts for policy task slots."""

from supermimic.base.semantics.command.task_spec import (
  ContinuousGoalSpec,
  DiscreteGoalSpec,
  TasksCfg,
  TaskSpec,
  build_actor_obs_td,
  register_task,
  register_tasks_cfg,
  resolve_task_specs,
  resolve_tasks_cfg_type,
)

__all__ = [
  "ContinuousGoalSpec",
  "DiscreteGoalSpec",
  "TaskSpec",
  "TasksCfg",
  "build_actor_obs_td",
  "register_task",
  "register_tasks_cfg",
  "resolve_task_specs",
  "resolve_tasks_cfg_type",
]

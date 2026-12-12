"""Registry mapping environment task ids to SuperMimic runner presets.

Environment packages register only simulator tasks. Algorithm-side composition
modules register runner factories here, keeping mutable configs out of the
mjlab environment registry and giving each run a fresh runner config.
"""

from __future__ import annotations

from collections.abc import Callable

from supermimic.base.rl.runner.supermimic_runner import SuperMimicRunnerCfg

RunnerCfgFactory = Callable[[], SuperMimicRunnerCfg]

_RUNNER_CFG_FACTORIES: dict[str, RunnerCfgFactory] = {}


def register_runner_cfg(task_id: str, factory: RunnerCfgFactory) -> None:
  """Declare the runner preset used for ``task_id``."""
  _RUNNER_CFG_FACTORIES[task_id] = factory


def resolve_runner_cfg(task_id: str) -> SuperMimicRunnerCfg:
  """Build a fresh runner config, falling back to the generic default."""
  factory = _RUNNER_CFG_FACTORIES.get(task_id)
  return factory() if factory is not None else SuperMimicRunnerCfg()

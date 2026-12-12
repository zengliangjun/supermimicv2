"""Tracking-specific algorithm composition for the G1 environments."""

import supermimic.tasks.tracking  # noqa: F401
import supermimic.tasks.velocity  # noqa: F401  (mixed tracking preset)
from mjlabext.tasks.tracking.config.g1 import GENCOORD_TASK_ID, MAXCOORD_TASK_ID
from supermimic.base.envs.task_repr import register_task_representation
from supermimic.base.rl.runner.supermimic_runner import SuperMimicRunnerCfg
from supermimic.base.rl.runner.task_config import register_runner_cfg
from supermimic.tasks.velocity.task_spec import VelocityTasksCfg


def unitree_g1_tracking_runner_cfg() -> SuperMimicRunnerCfg:
  """Build the shared-default world-model RL preset for motion tracking."""
  cfg = SuperMimicRunnerCfg()
  cfg.tasks = VelocityTasksCfg(enabled=("motion", "velocity"))
  cfg.slot_mix = {"motion": 1.0, "velocity": 0.0}
  return cfg


for task_id in (GENCOORD_TASK_ID, MAXCOORD_TASK_ID):
  register_runner_cfg(task_id, unitree_g1_tracking_runner_cfg)

# Checkpoint validation reads these declarations instead of parsing task ids.
register_task_representation(GENCOORD_TASK_ID, "gencoord")
register_task_representation(MAXCOORD_TASK_ID, "maxcoord")

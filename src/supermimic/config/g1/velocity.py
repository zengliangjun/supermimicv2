"""Velocity-specific algorithm composition for the G1 environments."""

import supermimic.tasks.velocity  # noqa: F401
from mjlabext.tasks.velocity.config.g1 import VELOCITY_TASK_IDS
from supermimic.base.rl.runner.supermimic_runner import SuperMimicRunnerCfg
from supermimic.base.rl.runner.task_config import register_runner_cfg
from supermimic.tasks.velocity.task_spec import VelocityTasksCfg


def unitree_g1_velocity_runner_cfg() -> SuperMimicRunnerCfg:
  """World-model RL preset for commanded G1 velocity tracking."""
  cfg = SuperMimicRunnerCfg()
  cfg.run_name = "g1_velocity_wmrl"
  cfg.tasks = VelocityTasksCfg()
  cfg.slot_mix = {"velocity": 1.0}
  # These terms depend only on predicted state, action and velocity command.
  cfg.wm_reward_terms = (
    "track_linear_velocity",
    "track_angular_velocity",
    "body_orientation_l2",
    "body_ang_vel",
    "joint_pos_limits",
    "action_rate_l2",
  )
  return cfg


for task_id in VELOCITY_TASK_IDS:
  register_runner_cfg(task_id, unitree_g1_velocity_runner_cfg)

"""Robot-agnostic reward terms for SuperMimic tracking tasks."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlabext.mdp import rewards as shared_mdp
from mjlabext.tasks.tracking.mdp import rewards as tracking_mdp


def make_rewards(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """Build the SuperMimic tracking rewards.

  Motion-tracking terms reward anchor/body pose and velocity agreement with the
  reference; ``action_rate_l2`` and ``joint_limit`` regularize the controls. The
  self-collision cost is omitted (the world model handles contact itself).
  """
  cfg.rewards = {
    "motion_global_root_pos": RewardTermCfg(
      func=tracking_mdp.motion_global_anchor_position_error_exp,
      weight=0.5,
      params={"command_name": "motion", "std": 0.3},
    ),
    "motion_global_root_ori": RewardTermCfg(
      func=tracking_mdp.motion_global_anchor_orientation_error_exp,
      weight=0.5,
      params={"command_name": "motion", "std": 0.4},
    ),
    "motion_body_pos": RewardTermCfg(
      func=tracking_mdp.motion_relative_body_position_error_exp,
      weight=1.0,
      params={"command_name": "motion", "std": 0.3},
    ),
    "motion_body_ori": RewardTermCfg(
      func=tracking_mdp.motion_relative_body_orientation_error_exp,
      weight=1.0,
      params={"command_name": "motion", "std": 0.4},
    ),
    "motion_body_lin_vel": RewardTermCfg(
      func=tracking_mdp.motion_global_body_linear_velocity_error_exp,
      weight=1.0,
      params={"command_name": "motion", "std": 1.0},
    ),
    "motion_body_ang_vel": RewardTermCfg(
      func=tracking_mdp.motion_global_body_angular_velocity_error_exp,
      weight=1.0,
      params={"command_name": "motion", "std": 3.14},
    ),
    "action_rate_l2": RewardTermCfg(func=shared_mdp.action_rate_l2, weight=-1e-1),
    "joint_limit": RewardTermCfg(
      func=shared_mdp.joint_pos_limits,
      weight=-2.0,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
  }
  return cfg

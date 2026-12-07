"""Robot-agnostic MDP manager config for SuperMimic tracking tasks.

Actions, commands, and terminations are parameterized by the robot-specific
values (action scale, tracked bodies, anchor) so this module never hard-codes a
robot.
"""

from __future__ import annotations

from typing import Sequence

import mjlab.envs.mdp as mdp
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.tracking import mdp as tracking_mdp
from mjlabext.tasks.tracking.mdp import terminations
from mjlabext.tasks.tracking.mdp.commands import MotionCommandCfg


def make_actions(
  cfg: ManagerBasedRlEnvCfg, *, scale
) -> ManagerBasedRlEnvCfg:
  """Build the joint-position action with a per-joint action scale."""
  cfg.actions = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=scale,
      use_default_offset=True,
    )
  }
  return cfg


def make_commands(
  cfg: ManagerBasedRlEnvCfg,
  *,
  body_names: Sequence[str],
  anchor_body_name: str,
) -> ManagerBasedRlEnvCfg:
  """Build the SuperMimic motion command.

  Uses the ``mjlabext`` ``MotionCommandCfg``, tracks ``body_names``, anchors at
  ``anchor_body_name``, and disables reset-state randomization (RSI) so rollouts
  always start at the motion's first frame.
  """
  cfg.commands = {
    "motion": MotionCommandCfg(
      entity_name="robot",
      resampling_time_range=(1.0e9, 1.0e9),
      debug_vis=True,
      pose_range={},
      velocity_range={},
      joint_position_range=(-0.1, 0.1),
      motion_file="",
      anchor_body_name=anchor_body_name,
      body_names=tuple(body_names),
      sampling_mode="start",
    )
  }
  return cfg


def make_curriculum(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """Curriculum terms.

  SuperMimic has no curriculum. Override curriculum customization here when
  needed.
  """
  cfg.curriculum = {}
  return cfg


def make_metrics(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """Metrics terms.

  SuperMimic has no extra metrics. Override metrics customization here when
  needed.
  """
  cfg.metrics = {}
  return cfg


def make_terminations(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """Build the termination terms.

  ``time_out`` and the anchor drift checks come from the base tracking task; the
  ``mjlabext`` ``motion_end`` fires one step before the reference clip ends.
  """
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "anchor_pos": TerminationTermCfg(
      func=tracking_mdp.bad_anchor_pos_z_only,
      params={"command_name": "motion", "threshold": 0.25},
    ),
    "anchor_ori": TerminationTermCfg(
      func=tracking_mdp.bad_anchor_ori,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "command_name": "motion",
        "threshold": 0.8,
      },
    ),
    "motion_end": TerminationTermCfg(
      func=terminations.motion_end,
      time_out=True,
      params={"command_name": "motion"},
    ),
  }
  return cfg

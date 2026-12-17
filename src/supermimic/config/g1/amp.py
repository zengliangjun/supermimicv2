"""G1 AMP feature defaults and task composition."""

import os
from pathlib import Path

from mjlabext.tasks.amp.config.g1 import AMP_TRACKING_TASK_ID, AMP_VELOCITY_TASK_ID
from supermimic.amp.cfg import AmpCfg, register_task_amp
from supermimic.base.envs.task_repr import register_task_representation
from supermimic.base.rl.runner.task_config import register_runner_cfg
from supermimic.config.g1.tracking import unitree_g1_tracking_runner_cfg
from supermimic.config.g1.velocity import unitree_g1_velocity_runner_cfg
from mjlabext.assets.robots.g1.constants import AMP_BODY_NAMES, ANCHOR_BODY

# Override at runtime with AMP_EXPERT_DIR to train on a subset, e.g. only the
# walking clips: ``AMP_EXPERT_DIR=assets/g1/amp/WalkandRun``.
_DEFAULT_EXPERT_DIR = Path(__file__).resolve().parents[4] / "assets" / "g1" / "amp"
EXPERT_DIR = Path(os.environ.get("AMP_EXPERT_DIR", str(_DEFAULT_EXPERT_DIR)))


def g1_amp_cfg() -> AmpCfg:
  """The AMP setup the G1 locomotion task trains with."""
  return AmpCfg(
    amp_body_names=AMP_BODY_NAMES,
    anchor_name=ANCHOR_BODY,
    expert_dir=str(EXPERT_DIR),
  )


# AMP changes the reward and runner class, not the underlying task preset.
register_runner_cfg(AMP_TRACKING_TASK_ID, unitree_g1_tracking_runner_cfg)
register_runner_cfg(AMP_VELOCITY_TASK_ID, unitree_g1_velocity_runner_cfg)

register_task_representation(AMP_TRACKING_TASK_ID, "gencoord")
register_task_amp(AMP_TRACKING_TASK_ID, g1_amp_cfg())
register_task_amp(AMP_VELOCITY_TASK_ID, g1_amp_cfg())

"""G1 tracking, velocity and AMP composition presets."""

from supermimic.config.g1.amp import AMP_TRACKING_TASK_ID, AMP_VELOCITY_TASK_ID
from supermimic.config.g1.tracking import unitree_g1_tracking_runner_cfg
from supermimic.config.g1.velocity import unitree_g1_velocity_runner_cfg

__all__ = [
  "AMP_TRACKING_TASK_ID",
  "AMP_VELOCITY_TASK_ID",
  "unitree_g1_tracking_runner_cfg",
  "unitree_g1_velocity_runner_cfg",
]

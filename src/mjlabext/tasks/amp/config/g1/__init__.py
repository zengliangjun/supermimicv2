"""Register the G1 environments used by the AMP algorithm plugin."""

from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task

from mjlabext.tasks.tracking.config.g1 import BASE_TASK_ID
from mjlabext.tasks.tracking.config.g1.env_cfgs import gencoord_env_cfg
from mjlabext.tasks.velocity.config.g1 import FLAT_TASK_ID
from mjlabext.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg

AMP_TRACKING_TASK_ID = "SuperMimic-AMP-GenCoord-G1"
AMP_VELOCITY_TASK_ID = "Unitree-G1-Flat-AMP"

register_mjlab_task(
  task_id=AMP_TRACKING_TASK_ID,
  env_cfg=gencoord_env_cfg(),
  play_env_cfg=gencoord_env_cfg(play=True),
  rl_cfg=load_rl_cfg(BASE_TASK_ID),
)
register_mjlab_task(
  task_id=AMP_VELOCITY_TASK_ID,
  env_cfg=unitree_g1_flat_env_cfg(),
  play_env_cfg=unitree_g1_flat_env_cfg(play=True),
  rl_cfg=load_rl_cfg(FLAT_TASK_ID),
)

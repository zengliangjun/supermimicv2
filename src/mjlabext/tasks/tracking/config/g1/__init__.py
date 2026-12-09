"""Register the SuperMimic G1 tracking tasks."""

from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task

from supermimic.envs.task_repr import register_task_representation

from .env_cfgs import gencoord_env_cfg, maxcoord_env_cfg

# We reuse the RL config from the base tracking task.
BASE_TASK_ID = "Mjlab-Tracking-Flat-Unitree-G1"

GENCOORD_TASK_ID = "SuperMimic-GenCoord-G1"
MAXCOORD_TASK_ID = "SuperMimic-MaxCoord-G1"

# Declare each task's representation once, so checkpoint validation reads config
# instead of guessing from the task-id string.
register_task_representation(GENCOORD_TASK_ID, "gencoord")
register_task_representation(MAXCOORD_TASK_ID, "maxcoord")

try:
  register_mjlab_task(
    task_id=GENCOORD_TASK_ID,
    env_cfg=gencoord_env_cfg(),
    play_env_cfg=gencoord_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered.
  pass

try:
  register_mjlab_task(
    task_id=MAXCOORD_TASK_ID,
    env_cfg=maxcoord_env_cfg(),
    play_env_cfg=maxcoord_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered.
  pass

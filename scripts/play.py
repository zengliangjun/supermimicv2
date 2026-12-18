"""Play a SuperMimic multi-encoder actor against the sim."""

from __future__ import annotations

import os
import os.path as osp
import sys

ROOT_DIR = osp.dirname(osp.dirname(osp.abspath(__file__)))
SOURCE_DIR = osp.join(ROOT_DIR, "src")
sys.path.insert(0, SOURCE_DIR)
os.chdir(ROOT_DIR)

import glob
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mjlab.tasks  # noqa: F401
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg

import mjlabext.tasks.tracking.config.g1  # noqa: F401
import supermimic.config.g1.tracking  # noqa: F401
from mjlabext.tasks.tracking.mdp import commands
from mjlabext.utils.torch_compat import configure_torch_backends_compat
from supermimic.base.rl.runner.base_runner import build_world_model
from supermimic.base.rl.runner.run_config import (
  check_representation_matches,
  load_runner_cfg,
)
from supermimic.base.rl.runner.supermimic_runner import build_actor
from supermimic.base.utils.checkpoints import load_run_config, resolve_checkpoint_dir
from supermimic.viewer import (
  SuperMimicNativeViewer,
  SuperMimicViserViewer,
  create_wm_vis_model,
)


@dataclass
class PlayConfig:
  checkpoint_dir: str
  motion_file: str | None = None
  initial_task: Literal["motion", "velocity"] = "motion"
  """Task selected when the viewer opens. Switch live via the GUI dropdown."""
  device: str | None = None
  num_steps_rollout: int = 1000000
  viewer: Literal["auto", "native", "viser"] = "viser"


def play(task_id: str, cfg: PlayConfig) -> None:
  configure_torch_backends_compat()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  print(f"[INFO] Loading environment: {task_id}")
  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.observations["actor"].enable_corruption = True

  print(f"[INFO] Loading checkpoint from: {cfg.checkpoint_dir}")
  ckpt_dir = resolve_checkpoint_dir(cfg.checkpoint_dir)
  run_config = load_run_config(ckpt_dir)
  runner_cfg = load_runner_cfg(run_config)
  saved_repr = run_config.get("representation") or runner_cfg.representation
  check_representation_matches(task_id, saved_repr)

  saved_motion = (
    run_config.get("env_cfg", {})
    .get("commands", {})
    .get("motion", {})
    .get("motion_file")
  )
  command_term = env_cfg.commands["motion"]
  assert isinstance(command_term, commands.MotionCommandCfg)
  motion_names: list[str] = []
  if cfg.motion_file is not None:
    expanded = os.path.expanduser(cfg.motion_file)
    if any(c in expanded for c in "*?[]"):
      files = sorted(glob.glob(expanded))
    else:
      files = [expanded]
    if not files:
      raise ValueError(f"No motion files matched: {cfg.motion_file}")
    command_term.motion_file = files
    motion_names = [Path(f).stem for f in files]
    print(f"[INFO] Using {len(files)} local motion(s)")
  elif saved_motion:
    motion_files = saved_motion if isinstance(saved_motion, list) else [saved_motion]
    motion_files = [os.path.expanduser(f) for f in motion_files]
    command_term.motion_file = (
      motion_files if len(motion_files) > 1 else motion_files[0]
    )
    motion_names = [Path(f).stem for f in motion_files]
    print(f"[INFO] Loaded {len(motion_files)} motion(s) from saved config")

  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))

  wm = build_world_model(runner_cfg, env, device)
  representation = wm.representation
  dynamics = wm.dynamics

  model_dir = ckpt_dir
  wm.load_bundle(torch.load(model_dir / "world_model.pt", map_location=device))
  dynamics.eval()

  actor = build_actor(runner_cfg, wm, device)
  actor.load_state_dict(torch.load(model_dir / "actor.pt", map_location=device))
  actor.eval()

  wm_vis_model = create_wm_vis_model(env.unwrapped.sim.mj_model)

  if cfg.viewer == "auto":
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    resolved = "native" if has_display else "viser"
  else:
    resolved = cfg.viewer
  print(f"[INFO] Starting viewer: {resolved}")

  if resolved == "native":
    SuperMimicNativeViewer(
      env=env,
      actor=actor,
      dynamics=dynamics,
      representation=representation,
      wm_vis_model=wm_vis_model,
      num_steps_rollout=cfg.num_steps_rollout,
      sim_context=wm.sim_context,
      task_specs=actor.task_specs,
      initial_task=cfg.initial_task,
    ).run()
  else:
    SuperMimicViserViewer(
      env=env,
      actor=actor,
      dynamics=dynamics,
      representation=representation,
      wm_vis_model=wm_vis_model,
      num_steps_rollout=cfg.num_steps_rollout,
      motion_names=motion_names,
      sim_context=wm.sim_context,
      task_specs=actor.task_specs,
      initial_task=cfg.initial_task,
    ).run()

  env.close()


def main() -> None:
  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(PlayConfig, args=remaining_args, config=mjlab.TYRO_FLAGS)
  play(chosen_task, args)


if __name__ == "__main__":
  main()

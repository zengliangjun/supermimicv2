"""Script to train World Model using SuperMimicRunner."""

from __future__ import annotations
import os
import sys
import os.path as osp
ROOT_DIR = osp.dirname(osp.dirname(osp.abspath(__file__)))
SOURCE_DIR = osp.join(ROOT_DIR, "src")
sys.path.insert(0, SOURCE_DIR)
os.chdir(ROOT_DIR)

from dataclasses import dataclass

# import mjlab.tasks  # noqa: F401
import tyro
import mjlab
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.registry import list_tasks, load_env_cfg

import mjlabext.tasks  # noqa: F401
import supermimic.config  # noqa: F401

from mjlabext.tasks.tracking.train_utils import create_env, setup_device
from supermimic.amp.cfg import get_task_amp
from supermimic.amp.runner import AmpRunner
from supermimic.base.rl.runner.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.base.rl.runner.task_config import resolve_runner_cfg
from supermimic.base.envs.task_repr import get_task_representation


@dataclass
class TrainConfig:
  env: ManagerBasedRlEnvCfg
  runner: SuperMimicRunnerCfg

  # Experiment & Environment
  num_envs: int = 4096
  device: str | None = None
  motion_file: str | None = None

  @staticmethod
  def from_task(task_id: str) -> "TrainConfig":
    env_cfg = load_env_cfg(task_id, play=False)
    return TrainConfig(
      env=env_cfg,
      runner=resolve_runner_cfg(task_id),
    )


def main() -> None:
  # Parse first argument to choose the task.
  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task),
    config=mjlab.TYRO_FLAGS,
  )

  device = setup_device(args.device)
  print(f"[INFO] Loading environment: {chosen_task}")

  # Reference-clip tasks own a "motion" command; commanded tasks (e.g. velocity)
  # have none, so the clip-specific knobs below only apply when it is present.
  motion_cmd = args.env.commands.get("motion")

  if args.motion_file:
    if motion_cmd is None:
      raise ValueError(
        f"Task '{chosen_task}' has no motion command; --motion-file is invalid."
      )
    # Local motions handed straight to MotionLoader (globs/concatenates).
    if "," in args.motion_file:
      motion_cmd.motion_file = [
        os.path.expanduser(p.strip()) for p in args.motion_file.split(",")
      ]
    else:
      motion_cmd.motion_file = os.path.expanduser(args.motion_file)
    print(f"[INFO] Using local motion file: {args.motion_file}")

  # Representation is declared by the task at registration, not guessed from id.
  declared_repr = get_task_representation(chosen_task)
  if declared_repr is not None and args.runner.representation != declared_repr:
    print(
      f"[INFO] Using task-declared representation '{declared_repr}' "
      f"(was '{args.runner.representation}')"
    )
    args.runner.representation = declared_repr

  if motion_cmd is not None:
    motion_cmd.sampling_mode = (
      "external" if args.runner.sampling_mode == "return" else args.runner.sampling_mode
    )

  env = create_env(args.env, args.num_envs, device)

  # Init Runner; the task's AMP declaration decides whether the style term runs.
  runner_cls = AmpRunner if get_task_amp(chosen_task) is not None else SuperMimicRunner
  runner = runner_cls(
    env=env,
    cfg=args.runner,
    task_id=chosen_task,
    device=device,
  )

  runner.run()


if __name__ == "__main__":
    # sys.argv += [
    #   "SuperMimic-GenCoord-G1",
    #   "--env.commands.motion.motion-file",
    #   "assets/g1/LAFAN1_Retargeting_Dataset/dance2_subject1.npz"
    # ]

    # sys.argv += [
    #   "Unitree-G1-Flat",
    #   "--num_envs=512",
    # ]
    main()

"""Script to test PPORunner."""

from __future__ import annotations
import os
import sys
import os.path as osp
ROOT_DIR = osp.dirname(osp.dirname(osp.abspath(__file__)))
SOURCE_DIR = osp.join(ROOT_DIR, "src")
sys.path.insert(0, SOURCE_DIR)
os.chdir(ROOT_DIR)


from mjlabext.tasks.tracking.train_utils import create_env, setup_device

from dataclasses import dataclass

import tyro
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.registry import list_tasks, load_env_cfg

import mjlabext.tasks.tracking.config.g1  # noqa: F401
import mjlabext.tasks.velocity.config.g1  # noqa: F401
import supermimic.config.g1.tracking  # noqa: F401
from supermimic.tasks.tracking.ppo import PpoRunner, PpoRunnerCfg
from supermimic.base.envs.task_repr import get_task_representation


@dataclass
class TrainConfig:
  env: ManagerBasedRlEnvCfg
  runner: PpoRunnerCfg

  # Experiment & Environment
  num_envs: int = 1024
  device: str | None = None
  motion_file: str | None = None

  @staticmethod
  def from_task(task_id: str) -> "TrainConfig":
    env_cfg = load_env_cfg(task_id, play=False)
    return TrainConfig(
      env=env_cfg,
      runner=PpoRunnerCfg(),
    )


def main() -> None:
  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=(tyro.conf.AvoidSubcommands, tyro.conf.FlagConversionOff),
  )
  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task),
    config=(tyro.conf.AvoidSubcommands, tyro.conf.FlagConversionOff),
  )

  device = setup_device(args.device)
  print(f"[INFO] Loading environment: {chosen_task}")

  motion_cmd = args.env.commands.get("motion")

  if args.motion_file:
    if motion_cmd is None:
      raise ValueError(
        f"Task '{chosen_task}' has no motion command; --motion-file is invalid."
      )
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

  env = create_env(args.env, args.num_envs, device)

  # Init Runner
  runner = PpoRunner(
    env=env,
    cfg=args.runner,
    task_id=chosen_task,
    device=device,
  )

  runner.run()


if __name__ == "__main__":
  main()

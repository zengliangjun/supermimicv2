import torch
from typing import cast
from mjlab.envs import ManagerBasedRlEnv
from mjlabext.tasks.tracking.mdp import commands

def motion_end(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    command = cast(commands.MotionCommand, env.command_manager.get_term(command_name))
    next_time_steps = command.time_steps + 1
    return torch.isin(next_time_steps, command.motion.motion_ends)

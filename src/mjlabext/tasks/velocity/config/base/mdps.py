import math
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
import mjlabext.tasks.velocity.mdp as mdp
from mjlabext.mdp import terminations as shared_terminations


def make_metrics() -> dict[str, MetricsTermCfg]:
    """Create the metrics for the velocity task."""
    return {
      "mean_action_acc": MetricsTermCfg(
        func=mdp.mean_action_acc,
      ),
    }


def make_actions() -> dict[str, ActionTermCfg]:
    return {
        "joint_pos": JointPositionActionCfg(
          entity_name="robot",
          actuator_names=(".*",),
          scale=0.25,  # Override per-robot.
          use_default_offset=True,
        )
    }


def make_commands() -> dict[str, CommandTermCfg]:
    """Create the commands for the velocity task."""
    return {
        "twist": UniformVelocityCommandCfg(
            entity_name="robot",
            resampling_time_range=(3.0, 8.0),
            rel_standing_envs=0.05,
            rel_heading_envs=0.25,
            heading_command=True,
            heading_control_stiffness=0.5,
            debug_vis=True,
            ranges=UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 2.0),
                lin_vel_y=(-1.0, 1.0),
                ang_vel_z=(-1.0, 1.0),
                heading=(-math.pi, math.pi),
            ),
        )
    }


def make_terminations() -> dict[str, TerminationTermCfg]:
    """Create the terminations for the velocity task."""
    return {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "fell_over": TerminationTermCfg(
            func=shared_terminations.bad_orientation,
            params={"limit_angle": math.radians(70.0)},
        ),
    }


def make_curriculum() -> dict[str, CurriculumTermCfg]:
    """Create the curriculum for the velocity task."""
    return {
        "terrain_levels": CurriculumTermCfg(
            func=mdp.terrain_levels_vel,
            params={"command_name": "twist"},
        ),
        "command_vel": CurriculumTermCfg(
            func=mdp.commands_vel,
            params={
                "command_name": "twist",
                "velocity_stages": [
                  {
                      "step": 0,
                      "lin_vel_x": (-0.5, 1.0),
                      "lin_vel_y": (-0.5, 0.5),
                      "ang_vel_z": (-1.0, 1.0)
                  },
                  {
                      "step": 5000 * 24,
                      "lin_vel_x": (-1.0, 2.0),
                      "lin_vel_y": (-1.0, 1.0)
                  },
                ],
            },
        ),
    }

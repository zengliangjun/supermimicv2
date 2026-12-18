from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

import mjlabext.tasks.velocity.mdp as mdp
from mjlabext.tasks.tracking.config.base.observations import (
  gencoord_full_state_group,
)
from mjlabext.tasks.velocity.mdp import twist_command


def make_observation() -> ObservationGroupCfg:

    actor_terms = {
        "base_ang_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_ang_vel"},
            noise=Unoise(n_min=-0.2, n_max=0.2),
        ),
        "projected_gravity": ObservationTermCfg(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        ),
        "command": ObservationTermCfg(
            func=mdp.generated_commands,
            params={"command_name": "twist"},
        ),
        "phase": ObservationTermCfg(
            func=mdp.phase,
            params={"period": 0.6, "command_name": "twist"},
        ),
        "joint_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel,
            noise=Unoise(n_min=-0.01, n_max=0.01),
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel,
            noise=Unoise(n_min=-1.5, n_max=1.5),
        ),
        "actions": ObservationTermCfg(func=mdp.last_action),
        # "height_scan": ObservationTermCfg(
        #     func=envs_mdp.height_scan,
        #     params={"sensor_name": "terrain_scan"},
        #     noise=Unoise(n_min=-0.1, n_max=0.1),
        #     scale=1 / 5,
        # ),
    }

    critic_terms = {
        **actor_terms,
        "base_lin_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_lin_vel"},
            noise=Unoise(n_min=-0.5, n_max=0.5),
        ),
        "height_scan": ObservationTermCfg(
            func=envs_mdp.height_scan,
            params={"sensor_name": "terrain_scan"},
            scale=1 / 5,
        ),
        "foot_height": ObservationTermCfg(
            func=mdp.foot_height,
            params={"asset_cfg": SceneEntityCfg("robot", site_names=())},  # Set per-robot.
        ),
        "foot_air_time": ObservationTermCfg(
            func=mdp.foot_air_time,
            params={"sensor_name": "feet_ground_contact"},
        ),
        "foot_contact": ObservationTermCfg(
            func=mdp.foot_contact,
            params={"sensor_name": "feet_ground_contact"},
        ),
        "foot_contact_forces": ObservationTermCfg(
            func=mdp.foot_contact_forces,
            params={"sensor_name": "feet_ground_contact"},
        ),
    }

    return {
        "actor": ObservationGroupCfg(
            terms=actor_terms,
            concatenate_terms=True,
            enable_corruption=True,
            history_length=13,
        ),
        "critic": ObservationGroupCfg(
            terms=critic_terms,
            concatenate_terms=True,
            enable_corruption=False,
            history_length=13,
        ),
        ##
        # World-model state
        ##

        # SuperMimic reconstructs the simulator state from this group; it carries the
        # same generalized-coordinate layout the tracking tasks publish.
        "full_state": gencoord_full_state_group(),
        # The world model's goal for a commanded task is the twist command itself.
        "goal": ObservationGroupCfg(
          terms={"command": ObservationTermCfg(func=twist_command)},
          concatenate_terms=True,
          enable_corruption=False,
        )
    }

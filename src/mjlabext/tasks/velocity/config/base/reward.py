
import math
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
import mjlabext.tasks.velocity.mdp as mdp
from mjlabext.mdp import rewards as shared_mdp


##
# Rewards
##

def make_rewards() -> RewardTermCfg:

    return {
        "track_linear_velocity": RewardTermCfg(
            func=mdp.track_linear_velocity,
            weight=1.0,
            params={"command_name": "twist", "std": math.sqrt(0.25)},
        ),
        "track_angular_velocity": RewardTermCfg(
            func=mdp.track_angular_velocity,
            weight=1.0,
            params={"command_name": "twist", "std": math.sqrt(0.5)},
        ),
        "body_orientation_l2": RewardTermCfg(
            func=mdp.body_orientation_l2,
            weight=-1.0,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=())},  # Set per-robot.
        ),
        "pose": RewardTermCfg(
            func=mdp.variable_posture,
            weight=1.0,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "command_name": "twist",
                "std_standing": {},  # Set per-robot.
                "std_walking": {},  # Set per-robot.
                "std_running": {},  # Set per-robot.
                "walking_threshold": 0.1,
                "running_threshold": 1.5,
            },
        ),
        "body_ang_vel": RewardTermCfg(
            func=mdp.body_angular_velocity_penalty,
            weight=-0.05,  # Override per-robot
            params={"asset_cfg": SceneEntityCfg("robot", body_names=())},  # Set per-robot.
        ),
        "angular_momentum": RewardTermCfg(
            func=mdp.angular_momentum_penalty,
            weight=-0.025,  # Override per-robot
            params={"sensor_name": "robot/root_angmom"},
        ),
        "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-200.0),
        "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-7),
        "joint_pos_limits": RewardTermCfg(func=shared_mdp.joint_pos_limits, weight=-10.0),
        "action_rate_l2": RewardTermCfg(func=shared_mdp.action_rate_l2, weight=-0.05),
        "foot_gait": RewardTermCfg(
            func=mdp.feet_gait,
            weight=0.5,
            params={
                "period": 0.6,
                "offset": [0.0, 0.5],
                "threshold": 0.56,
                "command_threshold": 0.1,
                "command_name": "twist",
                "sensor_name": "feet_ground_contact",
            },
        ),
        "foot_clearance": RewardTermCfg(
            func=mdp.feet_clearance,
            weight=-1.0,
            params={
                "target_height": 0.10,
                "command_name": "twist",
                "command_threshold": 0.1,
                "asset_cfg": SceneEntityCfg("robot", site_names=()),  # Set per-robot.
            },
        ),
        "foot_slip": RewardTermCfg(
            func=mdp.feet_slip,
            weight=-0.25,
            params={
                "sensor_name": "feet_ground_contact",
                "command_name": "twist",
                "command_threshold": 0.1,
                "asset_cfg": SceneEntityCfg("robot", site_names=()),  # Set per-robot.
            },
        ),
        "soft_landing": RewardTermCfg(
            func=mdp.soft_landing,
            weight=-1e-3,
            params={
                "sensor_name": "feet_ground_contact",
                "command_name": "twist",
                "command_threshold": 0.1,
            },
        ),
        "stand_still": RewardTermCfg(
            func=mdp.stand_still,
            weight=-1.0,
            params={
                "command_name": "twist",
                "command_threshold": 0.1,
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            },
        ),
    }

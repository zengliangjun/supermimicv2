
from mjlab.tasks.tracking.config.g1 import env_cfgs
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlabext.tasks.tracking.mdp import terminations, commands
from mjlab.tasks.tracking.tracking_env_cfg import VELOCITY_RANGE

def unitree_g1_flat_tracking_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create generalized-coordinate world model environment configuration based on G1 tracking."""
    cfg = env_cfgs.unitree_g1_flat_tracking_env_cfg(play=play)
    cfg.terminations["motion_end"] = TerminationTermCfg(
        func=terminations.motion_end, 
        time_out=True, 
        params={"command_name": "motion"}
    )
    cfg.commands["motion"] = commands.MotionCommandCfg(
        entity_name="robot",
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=True,
        pose_range={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        },
        velocity_range=VELOCITY_RANGE,
        joint_position_range=(-0.1, 0.1),
        # Override in robot cfg.
        motion_file="",
        anchor_body_name="",
        body_names=(),
    )

    motion_cmd = cfg.commands["motion"]
    assert isinstance(motion_cmd, commands.MotionCommandCfg)
    motion_cmd.anchor_body_name = "torso_link"
    motion_cmd.body_names = (
        "pelvis",
        "left_hip_roll_link",
        "left_knee_link",
        "left_ankle_roll_link",
        "right_hip_roll_link",
        "right_knee_link",
        "right_ankle_roll_link",
        "torso_link",
        "left_shoulder_roll_link",
        "left_elbow_link",
        "left_wrist_yaw_link",
        "right_shoulder_roll_link",
        "right_elbow_link",
        "right_wrist_yaw_link",
    )

    # Disable RSI randomization.
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}

    motion_cmd.sampling_mode = "start"

    return cfg


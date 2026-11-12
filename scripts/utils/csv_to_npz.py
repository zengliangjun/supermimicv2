import sys
import os.path as osp
ROOT_DIR = osp.abspath(osp.join(osp.dirname(__file__), "../.."))
SOURCE_DIR = osp.join(ROOT_DIR, "src")
print(SOURCE_DIR)
sys.path.insert(0, SOURCE_DIR)

import numpy as np
import torch
import tyro
from tqdm import tqdm

import mjlab
from mjlab.entity import Entity
from mjlab.scene import Scene
from mjlab.sim.sim import Simulation, SimulationCfg

from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig

from mjlabext.csv2npz.loader import MotionLoader
from mjlabext.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg

# Joints of the input motion's joint columns, in column order.
JOINT_NAMES = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
)



def main(
  input_file: str,
  output_name: str,
  input_fps: float = 30.0,
  output_fps: float = 50.0,
  device: str = "cuda:0",
  render: bool = False,
  line_range: tuple[int, int] | None = None,
):
  """Convert motion from a CSV file to npz.

  Args:
    input_file: Path to the input CSV file.
    output_name: Name of the motion in the W&B registry.
    input_fps: Frame rate of the CSV file.
    output_fps: Desired output frame rate.
    device: Device to use.
    render: Whether to render the motion and save a video.
    line_range: Range of lines to process from the CSV file.
  """
  if device.startswith("cuda") and not torch.cuda.is_available():
    print("[WARNING]: CUDA is not available. Falling back to CPU. This may be slow.")
    device = "cpu"

  motion = MotionLoader(
    motion_file=input_file,
    input_fps=input_fps,
    output_fps=output_fps,
    line_range=line_range,
    device=device,
    joint_names=JOINT_NAMES,
  )
  log = motion.arrays()

  env_cfg = unitree_g1_flat_tracking_env_cfg()

  np.savez(output_name, **log)
  print(f"Saving to {output_name}...")

  if render:
    import mediapy as media

    scene = Scene(env_cfg.scene, device=device)
    sim = Simulation(
      num_envs=1, cfg=SimulationCfg(), model=scene.compile(), device=device
    )
    scene.initialize(sim.mj_model, sim.model, sim.data)
    viewer_cfg = ViewerConfig(
      height=480,
      width=640,
      origin_type=ViewerConfig.OriginType.ASSET_ROOT,
      entity_name="robot",
      distance=2.0,
      elevation=-5.0,
      azimuth=20,
    )
    renderer = OffscreenRenderer(
      model=sim.mj_model,
      cfg=viewer_cfg,
      scene=scene,
    )
    renderer.initialize()

    robot: Entity = scene["robot"]
    root_pose = torch.cat([motion.motion_base_poss, motion.motion_base_rots], dim=1)
    frames = []
    for i in tqdm(range(motion.output_frames), desc="Rendering frames"):
      robot.write_root_link_pose_to_sim(root_pose[i : i + 1])
      robot.write_joint_position_to_sim(motion.motion_dof_poss[i : i + 1])
      renderer.update(sim.data)
      frames.append(renderer.render())

    print("Creating video...")
    media.write_video("./motion.mp4", frames, fps=output_fps)


if __name__ == "__main__":
  sys.argv += [
    "--input_file", "/workspace1/MOTION_DATA/g1/LAFAN1_Retargeting_Dataset/dance2_subject1.csv",
    "--output_name", "/workspace0/MOTION/SUPERMIMIC/supermimic/assets/g1/LAFAN1_Retargeting_Dataset/dance2_subject1.npz",
    "--input_fps", 30.0,
    "--output_fps", 50.0
  ]
  tyro.cli(main, config=mjlab.TYRO_FLAGS)

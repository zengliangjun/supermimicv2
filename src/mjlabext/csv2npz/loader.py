import math
from typing import Any
import numpy as np
import torch

from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  quat_conjugate,
  quat_mul,
  quat_slerp,
)

class MotionLoader:
  def __init__(
    self,
    motion_file: str,
    input_fps: float,
    output_fps: float,
    joint_names: tuple[str, ...],
    line_range: tuple[int, int] | None = None,
    device: str = "cpu",
  ):
    self.motion_file: str = motion_file
    self.input_fps: float = input_fps
    self.output_fps: float = output_fps
    self.joint_names: tuple[str, ...] = joint_names
    self.input_dt: float = 1.0 / self.input_fps
    self.output_dt: float = 1.0 / self.output_fps
    self.device: str = device
    self.line_range: tuple[int, int] | None = line_range
    self._load_motion()
    self._interpolate_motion()
    self._compute_velocities()

  def _load_motion(self):
    """Loads motion from a CSV: [pos(3), quat_xyzw(4), joint_pos(N)]."""
    if self.line_range is None:
      motion = torch.from_numpy(np.loadtxt(self.motion_file, delimiter=","))
    else:
      motion = torch.from_numpy(
        np.loadtxt(
          self.motion_file,
          delimiter=",",
          skiprows=self.line_range[0] - 1,
          max_rows=self.line_range[1] - self.line_range[0] + 1,
        )
      )
    motion = motion.to(torch.float32).to(self.device)
    self.motion_base_poss_input: torch.Tensor = motion[:, :3]
    self.motion_base_rots_input: torch.Tensor = motion[:, 3:7][:, [3, 0, 1, 2]]  # xyzw -> wxyz
    self.motion_dof_poss_input: torch.Tensor = motion[:, 7 : 7 + len(self.joint_names)]
    self.input_frames: int = motion.shape[0]
    self.duration: float = (self.input_frames - 1) * self.input_dt

  def _interpolate_motion(self):
    """Interpolates the motion to the output fps."""
    # Include the end point when it lands on the output grid. The tolerance stops
    # float rounding from dropping it (e.g. 2.3 / 0.02 = 114.99999999999999).
    num_frames = math.floor(self.duration / self.output_dt + 1e-6) + 1
    times = (
      torch.arange(num_frames, device=self.device, dtype=torch.float32) * self.output_dt
    )
    self.output_frames = times.shape[0]
    index_0, index_1, blend = self._compute_frame_blend(times)
    self.motion_base_poss = self._lerp(
      self.motion_base_poss_input[index_0],
      self.motion_base_poss_input[index_1],
      blend.unsqueeze(1),
    )
    self.motion_base_rots = self._slerp(
      self.motion_base_rots_input[index_0],
      self.motion_base_rots_input[index_1],
      blend,
    )
    self.motion_dof_poss = self._lerp(
      self.motion_dof_poss_input[index_0],
      self.motion_dof_poss_input[index_1],
      blend.unsqueeze(1),
    )
    print(
      f"Motion interpolated, input frames: {self.input_frames}, "
      f"input fps: {self.input_fps}, "
      f"output frames: {self.output_frames}, "
      f"output fps: {self.output_fps}"
    )

  def _lerp(
    self, a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor
  ) -> torch.Tensor:
    """Linear interpolation between two tensors."""
    return a * (1 - blend) + b * blend

  def _slerp(
    self, a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor
  ) -> torch.Tensor:
    """Spherical linear interpolation between two quaternions."""
    slerped_quats = torch.zeros_like(a)
    for i in range(a.shape[0]):
      slerped_quats[i] = quat_slerp(a[i], b[i], float(blend[i]))
    return slerped_quats

  def _compute_frame_blend(
    self, times: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes the frame blend for the motion."""
    phase = times / self.duration
    index_0 = (phase * (self.input_frames - 1)).floor().long()
    index_1 = torch.minimum(index_0 + 1, torch.tensor(self.input_frames - 1))
    blend = phase * (self.input_frames - 1) - index_0
    return index_0, index_1, blend

  def _compute_velocities(self):
    """Computes the velocities of the motion."""
    self.motion_base_lin_vels = torch.gradient(
      self.motion_base_poss, spacing=self.output_dt, dim=0
    )[0]
    self.motion_dof_vels = torch.gradient(
      self.motion_dof_poss, spacing=self.output_dt, dim=0
    )[0]
    self.motion_base_ang_vels = self._so3_derivative(
      self.motion_base_rots, self.output_dt
    )

  def _so3_derivative(self, rotations: torch.Tensor, dt: float) -> torch.Tensor:
    """Computes the derivative of a sequence of SO3 rotations.

    Args:
      rotations: shape (B, 4).
      dt: time step.
    Returns:
      shape (B, 3).
    """
    q_prev, q_next = rotations[:-2], rotations[2:]
    q_rel = quat_mul(q_next, quat_conjugate(q_prev))  # shape (B−2, 4)

    omega = axis_angle_from_quat(q_rel) / (2.0 * dt)  # shape (B−2, 3)
    omega = torch.cat(
      [omega[:1], omega, omega[-1:]], dim=0
    )  # repeat first and last sample
    return omega

  def arrays(self) -> dict[str, Any]:
    """The motion file arrays: the root link's world pose and twist and the joint
    states per output frame, the joint names and the output fps."""
    return {
      "fps": np.array([self.output_fps]),
      "joint_names": np.array(self.joint_names),
      "joint_pos": self.motion_dof_poss.cpu().numpy(),
      "joint_vel": self.motion_dof_vels.cpu().numpy(),
      "root_pos_w": self.motion_base_poss.cpu().numpy(),
      "root_quat_w": self.motion_base_rots.cpu().numpy(),
      "root_lin_vel_w": self.motion_base_lin_vels.cpu().numpy(),
      "root_ang_vel_w": self.motion_base_ang_vels.cpu().numpy(),
    }

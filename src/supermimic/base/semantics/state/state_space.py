"""Pure state-space math for the world model.

A ``StateSpace`` answers two questions and nothing else: how a full simulated
state is encoded into the world model's representation, and how a predicted
delta is integrated back into the next state. It owns no observations, no
goals, and no policy-facing concerns — those live in ``obs_spec`` and
``goal_spec``.

Two spaces are provided:
- :class:`GenCoordSpace`: generalized-coordinate (joint-space)
- :class:`MaxCoordSpace`: maximal-coordinate per-body
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply, quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.utils.forward_kinematics import ForwardKinematics

  from supermimic.base.semantics.context import SimContext
  from supermimic.base.semantics.task_source import TaskSource

from supermimic.base.semantics.state.obs_spec import PROPRIO_WM_TERM_ORDER
from supermimic.base.utils.analytic_ik import AnalyticIK
from supermimic.base.utils.gencoord_helpers import (
  compute_gencoord_state,
  decompose_rep_state,
  rep_state_dim_from_num_joints,
)
from supermimic.base.utils.helpers import (
  quat_integrate,
  rodrigues_apply,
  rodrigues_precompute,
  rot6d_to_matrix,
)
from supermimic.base.utils.maxcoord_helpers import (
  compute_maxcoord_rep_state,
  decompose_maxcoord_rep_state,
  maxcoord_full_state_dim,
  maxcoord_prediction_dim,
  maxcoord_rep_state_dim,
  reconstruct_full_from_aux_and_rep,
  world_frame_bodies,
)


def _root_loss_blocks(aux_state: torch.Tensor) -> dict[str, torch.Tensor]:
  """World root position (3) and rotation (9) as squared-error channels.

  The rotation is scaled by sqrt(1/2) so a plain squared difference is
  0.5*||dR||_F^2 = 2(1 - cos theta) = theta^2 + O(theta^4): a nominal in radians.
  """
  rot = matrix_from_quat(aux_state[..., 3:7]).flatten(-2, -1)
  return {"root_pos": aux_state[..., :3], "root_ori": rot * math.sqrt(0.5)}


def body_forward_kinematics(env: ManagerBasedRlEnv) -> ForwardKinematics:
  """FK over every robot body in entity order, for tasks without a clip."""
  from mjlabext.utils.forward_kinematics import ForwardKinematics

  robot = env.scene["robot"]
  body_ids = robot.indexing.body_ids
  return ForwardKinematics(
    env.sim.mj_model,
    body_ids,
    robot.indexing.joint_q_adr,
    torch.arange(body_ids.numel()),
    device=env.device,
  )


class StateSpace(nn.Module, ABC):
  """Abstract state algebra shared by every representation.

  Subclasses must set these instance attributes in ``__init__``:
    full_state_dim, rep_state_dim, prediction_dim, num_joints

  And extend this class attribute to cover every key ``loss_blocks`` returns:
    LOSS_WEIGHT_CONFIG: dict[str, str]
  """

  full_state_dim: int
  rep_state_dim: int
  prediction_dim: int
  num_joints: int

  # Each channel group's nominal-error field on ``WorldModelLearnerCfg``. Every
  # space scores the integrated root pose; subclasses add their own.
  LOSS_WEIGHT_CONFIG: dict[str, str] = {
    "root_pos": "nominal_error_root_pose_pos",
    "root_ori": "nominal_error_root_pose_ori",
  }

  substep_coeff: float = 1.0

  def bind(
    self,
    env: ManagerBasedRlEnv,
    sim_context: SimContext,
    task_source: TaskSource | None = None,
  ) -> None:
    """Resolve env-dependent state the space needs; no-op by default."""

  @abstractmethod
  def represent(self, full_state: torch.Tensor) -> torch.Tensor: ...

  @abstractmethod
  def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
    """Extract auxiliary state [root_pos(3), root_quat(4)] from full state."""
    ...

  @abstractmethod
  def apply_prediction(
    self,
    aux_state: torch.Tensor,
    curr_rep_state: torch.Tensor,
    prediction: torch.Tensor,
    dt: float,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply prediction to produce next aux_state and next rep_state.

    Returns:
      (next_aux_state, next_rep_state)
    """
    ...

  @abstractmethod
  def reconstruct_full_state(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> torch.Tensor:
    """Reconstruct full state from aux_state + rep_state (on-demand, for viz)."""
    ...

  @abstractmethod
  def joint_state(self, rep_state: torch.Tensor) -> torch.Tensor:
    """``[joint_pos, joint_vel]`` in ``qj`` column order."""
    ...

  @abstractmethod
  def obs_term(
    self,
    name: str,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    joint_state: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> torch.Tensor:
    """Synthesize one named proprio term from the WM-predicted state.

    Names are the task actor obs group's term keys; the assembly order is also
    task-driven, so this only owns the per-term math.
    """
    ...

  def compute_wm_obs(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    joint_state: torch.Tensor,
    sim_ctx: torch.Tensor,
    term_names: tuple[str, ...] | None = None,
  ) -> torch.Tensor:
    """Synthesize the state-derived proprio, in the given term order.

    ``term_names`` comes from the task's actor obs group (minus ``actions``,
    which the caller appends); defaults to the standard layout.
    """
    names = term_names or PROPRIO_WM_TERM_ORDER
    return torch.cat(
      [self.obs_term(n, rep_state, aux_state, joint_state, sim_ctx) for n in names],
      dim=-1,
    )

  @abstractmethod
  def world_frame_bodies(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """World-frame ``(pos, rot_mat, lin_vel, ang_vel)`` of the tracked bodies."""
    ...

  @abstractmethod
  def loss_blocks(
    self, rep_state: torch.Tensor, aux_state: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    """The channel groups the state loss scores, keyed as ``LOSS_WEIGHT_CONFIG``.

    Whatever the blocks leave out is excluded from the loss.
    """
    ...


class GenCoordSpace(StateSpace):
  """Generalized-coordinate (joint-space) representation.

  Full state: [root_pos(3), root_quat(4), qj(N), root_lin_vel(3), root_ang_vel(3), vj(N)]
  Rep state:  [z(1), g_b(3), v_b(3), w_b(3), qj(N), vj(N)]
  Prediction: [Δv_b(3), Δw_b(3), Δvj(N)] — accel-level deltas in the current
  root frame; poses and derived channels are integrated analytically.
  """

  LOSS_WEIGHT_CONFIG = {
    **StateSpace.LOSS_WEIGHT_CONFIG,
    "joint_pos": "nominal_error_joint_pos",
    "joint_vel": "nominal_error_joint_vel",
  }

  def __init__(self, num_joints: int, default_joint_pos: torch.Tensor):
    super().__init__()
    self.num_joints = num_joints
    self.full_state_dim = 13 + 2 * num_joints
    self.rep_state_dim = rep_state_dim_from_num_joints(num_joints)
    self.prediction_dim = 6 + num_joints  # [Δv_b(3), Δw_b(3), Δvj(N)]
    self._default_joint_pos = default_joint_pos
    self.fk: ForwardKinematics  # set by bind

  def bind(
    self,
    env: ManagerBasedRlEnv,
    sim_context: SimContext,
    task_source: TaskSource | None = None,
  ) -> None:
    binding = None if task_source is None else task_source.kinematics(env)
    self.fk = (
      binding.forward_kinematics
      if binding is not None and binding.forward_kinematics is not None
      else body_forward_kinematics(env)
    )

  def represent(self, full_state: torch.Tensor) -> torch.Tensor:
    flat = full_state.reshape(-1, self.full_state_dim)
    rep = compute_gencoord_state(flat)
    return rep.reshape(*full_state.shape[:-1], -1)

  def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
    return full_state[..., :7]

  def apply_prediction(
    self,
    aux_state: torch.Tensor,
    curr_rep_state: torch.Tensor,
    prediction: torch.Tensor,
    dt: float,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Semi-implicit joint-space integration of accel-level predictions.

    The network output is ``[Δv_b, Δw_b, Δvj]`` in the CURRENT root
    frame; ``qj`` integrates the joint velocities, the root pose
    integrates the twist, and ``z``/``g_b`` are derived from the
    integrated pose, so every prediction maps to a kinematically
    consistent state. Pose updates weight the delta by ``substep_coeff``
    to match how the sim composes its substeps; velocity states advance
    by the full delta.
    """
    N = self.num_joints
    c = self.substep_coeff
    _, _, v_b, w_b, qj, vj = decompose_rep_state(curr_rep_state)
    dv_b = prediction[..., 0:3]
    dw_b = prediction[..., 3:6]
    dvj = prediction[..., 6 : 6 + N]

    next_v_cur = v_b + dv_b  # next twist, expressed in the current root frame
    next_w_cur = w_b + dw_b
    next_vj = vj + dvj
    next_qj = qj + (vj + c * dvj) * dt

    root_pos = aux_state[..., :3]
    root_quat = aux_state[..., 3:7]
    v_global = quat_apply(root_quat, next_v_cur)
    w_global = quat_apply(root_quat, next_w_cur)
    v_pose = quat_apply(root_quat, v_b + c * dv_b)
    w_pose = quat_apply(root_quat, w_b + c * dw_b)
    next_root_pos = root_pos + v_pose * dt
    next_root_quat = quat_integrate(root_quat, w_pose, dt)

    next_v_b = quat_apply_inverse(next_root_quat, v_global)
    next_w_b = quat_apply_inverse(next_root_quat, w_global)
    world_down = torch.zeros_like(v_global)
    world_down[..., 2] = -1.0
    next_g_b = quat_apply_inverse(next_root_quat, world_down)

    next_aux = torch.cat([next_root_pos, next_root_quat], dim=-1)
    next_rep = torch.cat(
      [next_root_pos[..., 2:3], next_g_b, next_v_b, next_w_b, next_qj, next_vj],
      dim=-1,
    )
    return next_aux, next_rep

  def reconstruct_full_state(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> torch.Tensor:
    z, _, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
    root_pos = aux_state[..., :3]
    root_quat = aux_state[..., 3:7]
    # Override root Z with rep_state's z
    root_pos = torch.cat([root_pos[..., :2], z], dim=-1)
    v_global = quat_apply(root_quat, v_b)
    w_global = quat_apply(root_quat, w_b)
    parts = [root_pos, root_quat, qj, v_global, w_global, vj]
    return torch.cat(parts, dim=-1)

  def loss_blocks(
    self, rep_state: torch.Tensor, aux_state: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    # z, g_b and the root twist all follow from the integrated root pose.
    _, _, _, _, joint_pos, joint_vel = decompose_rep_state(rep_state)
    return {
      **_root_loss_blocks(aux_state),
      "joint_pos": joint_pos,
      "joint_vel": joint_vel,
    }

  def world_frame_bodies(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _, _, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    pos, quat, lin_vel, ang_vel = self.fk(
      root_pos,
      root_quat,
      qj,
      quat_apply(root_quat, v_b),
      quat_apply(root_quat, w_b),
      vj,
    )
    return pos, matrix_from_quat(quat), lin_vel, ang_vel

  def joint_state(self, rep_state: torch.Tensor) -> torch.Tensor:
    _, _, _, _, qj, vj = decompose_rep_state(rep_state)
    return torch.cat([qj, vj], dim=-1)

  def obs_term(
    self,
    name: str,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    joint_state: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> torch.Tensor:
    del aux_state, sim_ctx
    _, g_b, _, w_b, _, _ = decompose_rep_state(rep_state)
    if name == "projected_gravity":
      return g_b
    if name == "base_ang_vel":
      return w_b
    qj, vj = joint_state.chunk(2, dim=-1)
    if name == "joint_pos":
      return qj - self._default_joint_pos
    if name == "joint_vel":
      return vj
    raise KeyError(f"GenCoordSpace has no proprio term {name!r}")


class MaxCoordSpace(StateSpace):
  """Maximal-coordinate per-body representation (following control_vae).

  Full state: [body_pos(B*3), body_quat(B*4), body_lin_vel(B*3), body_ang_vel(B*3)]
  Rep state:  [local_pos(B*3), local_rot_6d(B*6), local_vel(B*3), local_avel(B*3),
               root_height(1), up_dir(3)]
  Aux state:  [root_pos(3), root_quat(4)]
  Prediction: [vel_delta(B*3), avel_delta(B*3)] in root body frame
  """

  LOSS_WEIGHT_CONFIG = {
    **StateSpace.LOSS_WEIGHT_CONFIG,
    "body_pos": "nominal_error_body_pos",
    "body_rot": "nominal_error_body_rot",
    "body_vel": "nominal_error_body_vel",
    "body_avel": "nominal_error_body_avel",
  }

  def __init__(self, num_bodies: int, default_joint_pos: torch.Tensor):
    super().__init__()
    self.num_bodies = num_bodies
    self.full_state_dim = maxcoord_full_state_dim(num_bodies)
    self.rep_state_dim = maxcoord_rep_state_dim(num_bodies)
    self.prediction_dim = maxcoord_prediction_dim(num_bodies)
    self.num_joints = default_joint_pos.shape[0]
    self.register_buffer("_default_joint_pos", default_joint_pos, persistent=False)
    self.register_buffer("_gravity_w", torch.tensor([0.0, 0.0, -1.0]), persistent=False)
    self.analytic_ik: AnalyticIK  # set by bind
    self._encoder_bias: tuple[slice, SimContext] | None = None

  def bind(
    self,
    env: ManagerBasedRlEnv,
    sim_context: SimContext,
    task_source: TaskSource | None = None,
  ) -> None:
    robot = env.scene["robot"]
    binding = None if task_source is None else task_source.kinematics(env)
    tracked = (
      binding.body_indexes
      if binding is not None and binding.body_indexes is not None
      else robot.indexing.body_ids
    )
    self.analytic_ik = AnalyticIK(
      env.sim.mj_model,
      robot.indexing.body_ids,
      robot.indexing.joint_q_adr,
      tracked,
      self._default_joint_pos.device,
      self._default_joint_pos.dtype,
    )
    columns = sim_context.find("encoder_bias")
    self._encoder_bias = None if columns is None else (columns, sim_context)

  def represent(self, full_state: torch.Tensor) -> torch.Tensor:
    flat = full_state.reshape(-1, self.full_state_dim)
    rep = compute_maxcoord_rep_state(flat, self.num_bodies)
    return rep.reshape(*full_state.shape[:-1], -1)

  def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
    B = self.num_bodies
    return torch.cat([full_state[..., :3], full_state[..., B * 3 : B * 3 + 4]], dim=-1)

  def apply_prediction(
    self,
    aux_state: torch.Tensor,
    curr_rep_state: torch.Tensor,
    prediction: torch.Tensor,
    dt: float,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Integrate state by prediction deltas in root body frame.

    Integrates positions and rotations in the current root frame,
    then applies a frame-change rotation to the new root frame. Pose
    updates weight the delta by ``substep_coeff`` to match how the sim
    composes its substeps; velocity states advance by the full delta.
    """
    B = self.num_bodies
    c = self.substep_coeff
    root_pos = aux_state[..., :3]
    root_quat = aux_state[..., 3:7]

    local_pos, local_rot_6d, local_vel, local_avel, _, _ = decompose_maxcoord_rep_state(
      curr_rep_state, B
    )

    # Prediction deltas (in root body frame)
    dv_local = prediction[..., : B * 3].unflatten(-1, (B, 3))
    dw_local = prediction[..., B * 3 : B * 6].unflatten(-1, (B, 3))

    # --- Step 1: Apply deltas in local frame ---
    next_vel = local_vel + dv_local
    next_avel = local_avel + dw_local
    pose_vel = local_vel + c * dv_local
    pose_avel = local_avel + c * dw_local

    # --- Step 2: Integrate in current root frame ---
    # Positions (with drift correction: subtract root_pos_local)
    root_pos_local = local_pos[..., 0:1, :]
    rel_vel = pose_vel - pose_vel[..., 0:1, :]
    next_pos = (local_pos - root_pos_local) + rel_vel * dt
    # Rotations (per-body omega, shared trig for 2 rot6d cols)
    k_body, cos_body, sin_body = rodrigues_precompute(pose_avel * dt)
    cols = local_rot_6d.unflatten(-1, (3, 2))
    c1_mid = rodrigues_apply(cols[..., 0], k_body, cos_body, sin_body)
    c2_mid = rodrigues_apply(cols[..., 1], k_body, cos_body, sin_body)

    # --- Step 3: Root pose in world frame (with drift correction) ---
    next_root_pos = root_pos + quat_apply(
      root_quat,
      root_pos_local.squeeze(-2) + pose_vel[..., 0, :] * dt,
    )
    next_root_quat = quat_integrate(
      root_quat, quat_apply(root_quat, pose_avel[..., 0, :]), dt
    )

    # --- Step 4: Frame change (old root → new root) ---
    frame_omega = -pose_avel[..., 0:1, :] * dt
    k_f, cos_f, sin_f = rodrigues_precompute(frame_omega)

    next_local_pos = rodrigues_apply(next_pos, k_f, cos_f, sin_f)
    next_local_vel = rodrigues_apply(next_vel, k_f, cos_f, sin_f)
    next_local_avel = rodrigues_apply(next_avel, k_f, cos_f, sin_f)
    next_local_rot_6d = torch.stack(
      [
        rodrigues_apply(c1_mid, k_f, cos_f, sin_f),
        rodrigues_apply(c2_mid, k_f, cos_f, sin_f),
      ],
      dim=-1,
    ).flatten(-2, -1)

    # --- Step 5: Aux state & trailing fields ---
    world_down = torch.zeros_like(next_root_pos)
    world_down[..., 2] = -1.0
    next_up_dir = quat_apply_inverse(next_root_quat, world_down)

    next_aux = torch.cat([next_root_pos, next_root_quat], dim=-1)
    next_rep = torch.cat(
      [
        next_local_pos.flatten(-2, -1),
        next_local_rot_6d.flatten(-2, -1),
        next_local_vel.flatten(-2, -1),
        next_local_avel.flatten(-2, -1),
        next_root_pos[..., 2:3],  # root_height
        next_up_dir,
      ],
      dim=-1,
    )
    return next_aux, next_rep

  def reconstruct_full_state(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> torch.Tensor:
    return reconstruct_full_from_aux_and_rep(aux_state, rep_state, self.num_bodies)

  def loss_blocks(
    self, rep_state: torch.Tensor, aux_state: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    # Body 0 is the root: its pose is identically zero/identity and its twist is
    # the root twist. root_height/up_dir also follow from the root pose. All of
    # them are scored by root_pos/root_ori instead.
    pos, rot_6d, vel, avel, _, _ = decompose_maxcoord_rep_state(
      rep_state, self.num_bodies
    )
    return {
      **_root_loss_blocks(aux_state),
      "body_pos": pos[..., 1:, :].flatten(-2, -1),
      "body_rot": rot_6d[..., 1:, :].flatten(-2, -1),
      "body_vel": vel[..., 1:, :].flatten(-2, -1),
      "body_avel": avel[..., 1:, :].flatten(-2, -1),
    }

  def world_frame_bodies(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return world_frame_bodies(aux_state, rep_state, self.num_bodies)

  def joint_state(self, rep_state: torch.Tensor) -> torch.Tensor:
    _, rot6d, _, avel, _, _ = decompose_maxcoord_rep_state(rep_state, self.num_bodies)
    return torch.cat(self.analytic_ik(rot6d_to_matrix(rot6d), avel), dim=-1)

  def obs_term(
    self,
    name: str,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    joint_state: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> torch.Tensor:
    if name == "projected_gravity":
      root_quat = aux_state[..., 3:7]
      g_w = self._gravity_w.expand(*aux_state.shape[:-1], 3)
      return quat_apply_inverse(root_quat, g_w)
    if name == "base_ang_vel":
      _, _, _, avel, _, _ = decompose_maxcoord_rep_state(rep_state, self.num_bodies)
      return avel[..., 0, :]
    joint_pos, joint_vel = joint_state.chunk(2, dim=-1)
    if name == "joint_pos":
      joint_pos_rel = joint_pos - self._default_joint_pos
      if self._encoder_bias is not None:
        columns, sim_context = self._encoder_bias
        joint_pos_rel = joint_pos_rel + sim_context.denormalize(sim_ctx, columns)
      return joint_pos_rel
    if name == "joint_vel":
      return joint_vel
    raise KeyError(f"MaxCoordSpace has no proprio term {name!r}")

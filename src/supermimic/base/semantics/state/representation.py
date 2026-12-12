"""State representation: the composition facade the rest of the code talks to.

Three concerns are combined here, each owned by its own module:

``state_space``
  how a full state is encoded and how a predicted delta is integrated
  (:class:`~supermimic.base.semantics.state.state_space.StateSpace`).
``obs_spec``
  the policy-facing proprio layout, its noise model and the actor-obs assembly.

:class:`StateRepresentation` wires them together and exposes one flat API, so
the env, the learners, the runner, the exporter and the viewer never need to
know which module a given piece of semantics lives in.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch
import torch.nn as nn

from supermimic.base.semantics.state import obs_spec
from supermimic.base.semantics.state.obs_spec import term_major_to_temporal
from supermimic.base.semantics.state.state_space import (
  GenCoordSpace,
  MaxCoordSpace,
  StateSpace,
)
from supermimic.base.utils.gencoord_helpers import infer_num_joints_from_state_dim
from supermimic.base.utils.maxcoord_helpers import maxcoord_full_state_dim

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from supermimic.base.semantics.context import SimContext
  from supermimic.base.semantics.task_source import TaskSource

__all__ = [
  "StateRepresentation",
  "GenCoordRepresentation",
  "MaxCoordRepresentation",
  "RepresentationBuilder",
  "RepresentationDimInference",
  "register_representation",
  "create_representation",
  "infer_full_state_dim",
  "term_major_to_temporal",
]

RepresentationBuilder = Callable[[int, torch.Tensor], "StateRepresentation"]
"""``(full_state_dim, default_joint_pos) -> StateRepresentation``.

Builders only construct the representation; :func:`create_representation` wires
the shared training/reward state (obs mode, noise bounds, dt, substep coeff).
"""

RepresentationDimInference = Callable[["ManagerBasedRlEnv"], int]
_REPRESENTATION_BUILDERS: dict[str, RepresentationBuilder] = {}
_REPRESENTATION_DIM_INFERENCERS: dict[str, RepresentationDimInference] = {}


def register_representation(
  name: str, *, dim_inference: RepresentationDimInference | None = None
):
  """Register a representation builder under ``name`` (decorator).

  External applications add a new state representation by implementing a
  :class:`StateSpace` and decorating its builder with
  ``@register_representation("myrep")`` — no core edit required.
  """

  def deco(builder: RepresentationBuilder) -> RepresentationBuilder:
    _REPRESENTATION_BUILDERS[name] = builder
    if dim_inference is not None:
      _REPRESENTATION_DIM_INFERENCERS[name] = dim_inference
    return builder

  return deco


def infer_full_state_dim(name: str, env: ManagerBasedRlEnv) -> int:
  """Infer a representation's state width when the env publishes no full-state obs."""
  inference = _REPRESENTATION_DIM_INFERENCERS.get(name)
  if inference is None:
    raise ValueError(
      f"Representation '{name}' has no env dimension inference; "
      "publish a full_state observation group or register dim_inference."
    )
  return inference(env)


def create_representation(
  name: str,
  full_state_dim: int,
  num_actions: int,
  dt: float,
  decimation: int,
  default_joint_pos: torch.Tensor,
  actor_obs_mode: str,
) -> StateRepresentation:
  """Create a state representation wired up for training and reward compute."""
  builder = _REPRESENTATION_BUILDERS.get(name)
  if builder is None:
    raise ValueError(
      f"Unknown representation: {name}. "
      f"Registered: {sorted(_REPRESENTATION_BUILDERS)}."
    )
  rep = builder(full_state_dim, default_joint_pos)
  rep.actor_obs_mode = actor_obs_mode
  rep._num_actions = num_actions
  if actor_obs_mode == "proprio":
    # Zero default; bind() fills the real per-dim bounds from the task's actor
    # obs group (the single source of truth for noise).
    rep.register_buffer(
      "_proprio_noise_bounds",
      rep.proprio_noise_bounds(num_actions, default_joint_pos.device),
      persistent=False,
    )
  rep.dt = dt
  # Semi-implicit composition of `decimation` substeps under constant accel.
  rep.substep_coeff = (decimation + 1) / (2 * decimation)
  return rep


class StateRepresentation(nn.Module):
  """Facade over ``StateSpace`` and ``ObsSpec``.

  ``space`` owns the state algebra; the methods below delegate to it or to the
  observation spec, keeping the public API flat and call sites unaware of the split.
  """

  actor_obs_mode: str = "rep_state"
  dt: float = 1.0

  def __init__(self, space: StateSpace):
    super().__init__()
    self.space = space

  # ------------------------------------------------------------------
  # State space (delegated)
  # ------------------------------------------------------------------

  @property
  def full_state_dim(self) -> int:
    return self.space.full_state_dim

  @property
  def rep_state_dim(self) -> int:
    return self.space.rep_state_dim

  @property
  def prediction_dim(self) -> int:
    return self.space.prediction_dim

  @property
  def num_joints(self) -> int:
    return self.space.num_joints

  @property
  def LOSS_WEIGHT_CONFIG(self) -> dict[str, str]:
    return self.space.LOSS_WEIGHT_CONFIG

  @property
  def substep_coeff(self) -> float:
    return self.space.substep_coeff

  @substep_coeff.setter
  def substep_coeff(self, value: float) -> None:
    self.space.substep_coeff = value

  def represent(self, full_state: torch.Tensor) -> torch.Tensor:
    return self.space.represent(full_state)

  def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
    return self.space.extract_aux_state(full_state)

  def apply_prediction(
    self,
    aux_state: torch.Tensor,
    curr_rep_state: torch.Tensor,
    prediction: torch.Tensor,
    dt: float,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    return self.space.apply_prediction(aux_state, curr_rep_state, prediction, dt)

  def reconstruct_full_state(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> torch.Tensor:
    return self.space.reconstruct_full_state(aux_state, rep_state)

  def joint_state(self, rep_state: torch.Tensor) -> torch.Tensor:
    return self.space.joint_state(rep_state)

  def compute_wm_obs(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    joint_state: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> torch.Tensor:
    return self.space.compute_wm_obs(
      rep_state,
      aux_state,
      joint_state,
      sim_ctx,
      term_names=getattr(self, "_wm_term_names", None),
    )

  def world_frame_bodies(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return self.space.world_frame_bodies(aux_state, rep_state)

  def loss_blocks(
    self, rep_state: torch.Tensor, aux_state: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    return self.space.loss_blocks(rep_state, aux_state)

  def bind(
    self,
    env: ManagerBasedRlEnv,
    sim_context: SimContext,
    task_source: TaskSource | None = None,
  ) -> None:
    """Resolve env-dependent state needed by the reward and the proprio sensor."""
    self._soft_joint_pos_limits = env.scene["robot"].data.soft_joint_pos_limits[0]
    if self.actor_obs_mode == "proprio":
      # The task's actor obs group is the single source of truth for the
      # proprio layout (term order + widths) and per-term noise.
      names = tuple(env.cfg.observations["actor"].terms.keys())
      widths = [
        int(torch.tensor(dims).prod().item())
        for dims in env.observation_manager.group_obs_term_dim["actor"]
      ]
      self._proprio_term_names = names
      self._proprio_term_widths = widths
      self._wm_term_names = tuple(n for n in names if n != "actions")
      self._proprio_noise_bounds = obs_spec.proprio_noise_bounds_from_cfg(
        env.cfg.observations["actor"],
        names,
        widths,
        self._proprio_noise_bounds.device,
      )
    self.space.bind(env, sim_context, task_source)

  @property
  def soft_joint_pos_limits(self) -> torch.Tensor:
    """Per-joint soft position limits, bound from the env in :meth:`bind`."""
    return self._soft_joint_pos_limits

  # ------------------------------------------------------------------
  # Observation spec (delegated)
  # ------------------------------------------------------------------

  def proprio_obs_dim(self, num_actions: int) -> int:
    """Dim of the deploy-shape sensor proprio."""
    widths = getattr(self, "_proprio_term_widths", None)
    if widths is not None:
      return sum(widths)
    return obs_spec.proprio_obs_dim(self.num_joints, num_actions)

  def proprio_term_widths(self, num_actions: int) -> list[int]:
    """Per-term widths of the sensor proprio, in the task's actor obs order."""
    widths = getattr(self, "_proprio_term_widths", None)
    if widths is not None:
      return list(widths)
    return obs_spec.proprio_term_widths(self.num_joints, num_actions)

  def proprio_noise_bounds(
    self, num_actions: int, device: torch.device | str
  ) -> torch.Tensor:
    """Per-dim uniform-noise half-widths matching the sensor proprio layout."""
    return obs_spec.proprio_noise_bounds(self.num_joints, num_actions, device)

  def actor_obs_dim(
    self, num_actions: int, actor_goal_dim: int, history_length: int
  ) -> int:
    """Actor input width for sensor history plus an already-sized actor goal."""
    sensor_dim = (
      self.rep_state_dim
      if self.actor_obs_mode != "proprio"
      else self.proprio_obs_dim(num_actions)
    )
    return history_length * sensor_dim + actor_goal_dim

  def add_proprio_noise(self, obs: torch.Tensor) -> torch.Tensor:
    """Add per-dim uniform proprio jitter — the single noise site shared by the
    synthesized sensor and the real-sim / imagination history rings."""
    return obs_spec.add_proprio_noise(obs, self._proprio_noise_bounds)

  def compute_actor_sensor(
    self,
    rep_state: torch.Tensor,
    sim_ctx: torch.Tensor,
    aux_state: torch.Tensor | None = None,
    joint_state: torch.Tensor | None = None,
    last_action: torch.Tensor | None = None,
    sim_actor_obs: torch.Tensor | None = None,
    noisy: bool = False,
  ) -> torch.Tensor:
    """Sensor-or-state half of the actor input (no goal).

    Returns ``rep_state`` in rep_state mode. In proprio mode, returns
    ``sim_actor_obs`` if provided (mjlab's ``obs["actor"]``) else
    synthesizes via :meth:`compute_wm_obs`; ``noisy=True`` adds per-dim
    uniform jitter scaled by the precomputed ``_proprio_noise_bounds``. ``aux_state``,
    ``joint_state`` and ``last_action`` are required only when synthesizing
    (proprio mode with no ``sim_actor_obs``).
    """
    return obs_spec.compute_actor_sensor(
      self.space,
      self.actor_obs_mode,
      getattr(self, "_proprio_noise_bounds", None),
      rep_state,
      sim_ctx,
      aux_state,
      joint_state,
      last_action,
      sim_actor_obs,
      noisy,
      term_names=getattr(self, "_wm_term_names", None),
    )

  def build_actor_obs(
    self, sensor_history: torch.Tensor, actor_goal: torch.Tensor
  ) -> torch.Tensor:
    """Flatten the ``(B, history_length, sensor_dim)`` window and cat the goal."""
    return obs_spec.build_actor_obs(sensor_history, actor_goal)

class GenCoordRepresentation(StateRepresentation):
  """Generalized-coordinate (joint-space) representation."""

  def __init__(self, num_joints: int, default_joint_pos: torch.Tensor):
    super().__init__(GenCoordSpace(num_joints, default_joint_pos))


class MaxCoordRepresentation(StateRepresentation):
  """Maximal-coordinate per-body representation (following control_vae)."""

  def __init__(self, num_bodies: int, default_joint_pos: torch.Tensor):
    super().__init__(MaxCoordSpace(num_bodies, default_joint_pos))

  @property
  def num_bodies(self) -> int:
    return self.space.num_bodies


# ---------------------------------------------------------------------------
# Built-in representation builders
# ---------------------------------------------------------------------------


def _gencoord_full_state_dim(env: ManagerBasedRlEnv) -> int:
  num_joints = int(env.scene["robot"].data.joint_pos.shape[-1])
  return 13 + 2 * num_joints


def _maxcoord_full_state_dim(env: ManagerBasedRlEnv) -> int:
  return maxcoord_full_state_dim(len(env.scene["robot"].body_names))


@register_representation("gencoord", dim_inference=_gencoord_full_state_dim)
def _build_gencoord(
  full_state_dim: int, default_joint_pos: torch.Tensor
) -> StateRepresentation:
  num_joints = infer_num_joints_from_state_dim(full_state_dim)
  return GenCoordRepresentation(num_joints, default_joint_pos)


@register_representation("maxcoord", dim_inference=_maxcoord_full_state_dim)
def _build_maxcoord(
  full_state_dim: int, default_joint_pos: torch.Tensor
) -> StateRepresentation:
  if full_state_dim % 13 != 0:
    raise ValueError(
      f"Maxcoord full_state_dim ({full_state_dim}) must be divisible by 13"
    )
  return MaxCoordRepresentation(full_state_dim // 13, default_joint_pos)

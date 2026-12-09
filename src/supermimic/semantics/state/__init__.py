"""State-space semantics: state algebra, observation contract and goal layout."""

from supermimic.semantics.state.representation import (
  GenCoordRepresentation,
  MaxCoordRepresentation,
  RepresentationBuilder,
  StateRepresentation,
  create_representation,
  register_representation,
)
from supermimic.semantics.state.obs_spec import (
  PROPRIO_TERM_ORDER,
  term_major_to_temporal,
)
from supermimic.semantics.state.state_space import GenCoordSpace, MaxCoordSpace, StateSpace
from supermimic.semantics.command.goal_spec import (
  GOAL_FRAME_STRIDE,
  GOAL_REL_ORI_DIM,
  GOAL_REL_POS_DIM,
  NUM_GOAL_FRAMES,
  actor_goal_dim,
  assemble_anchor_window,
  compute_wm_goal,
  extract_actor_goal,
  goal_window_indices,
  motion_anchor_window,
  motion_goal_window,
)

__all__ = [
  "GOAL_FRAME_STRIDE",
  "GOAL_REL_ORI_DIM",
  "GOAL_REL_POS_DIM",
  "NUM_GOAL_FRAMES",
  "PROPRIO_TERM_ORDER",
  "GenCoordRepresentation",
  "GenCoordSpace",
  "MaxCoordRepresentation",
  "MaxCoordSpace",
  "RepresentationBuilder",
  "StateRepresentation",
  "StateSpace",
  "actor_goal_dim",
  "assemble_anchor_window",
  "compute_wm_goal",
  "create_representation",
  "extract_actor_goal",
  "goal_window_indices",
  "motion_anchor_window",
  "motion_goal_window",
  "register_representation",
  "term_major_to_temporal",
]

"""State-space semantics: state algebra and observation contracts."""

from supermimic.base.semantics.state.obs_spec import (
  PROPRIO_TERM_ORDER,
  term_major_to_temporal,
)
from supermimic.base.semantics.state.representation import (
  GenCoordRepresentation,
  MaxCoordRepresentation,
  RepresentationBuilder,
  RepresentationDimInference,
  StateRepresentation,
  create_representation,
  infer_full_state_dim,
  register_representation,
)
from supermimic.base.semantics.state.state_space import (
  GenCoordSpace,
  MaxCoordSpace,
  StateSpace,
)

__all__ = [
  "PROPRIO_TERM_ORDER",
  "GenCoordRepresentation",
  "GenCoordSpace",
  "MaxCoordRepresentation",
  "MaxCoordSpace",
  "RepresentationBuilder",
  "RepresentationDimInference",
  "StateRepresentation",
  "StateSpace",
  "create_representation",
  "infer_full_state_dim",
  "register_representation",
  "term_major_to_temporal",
]

"""Configuration for return-based reset sampling.

The sampling algorithm is task-owned; this dataclass stays in the base runner
configuration so serialized runs and the CLI retain a stable schema.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ReturnSamplerCfg:
  gamma: float = 0.99
  """Discount of the measured return; sets v_max = max_step_reward / (1 - gamma)."""
  horizon: int = 20
  """Steps per update."""
  memory: int = 256
  """Maximum number of earlier samples represented by a bin's running mean."""
  steepness: float = 25.0
  """Softmax gain on V / v_max."""
  explore: float = 0.5
  """Share of resets spread uniformly over all bins."""
  keep: float = 0.1
  """Share retained for bins on which sampling effort has concentrated."""

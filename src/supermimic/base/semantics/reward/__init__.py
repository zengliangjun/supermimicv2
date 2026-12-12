"""Pluggable reward objectives for world-model actor rollouts.

The reward is decoupled from the state representation: a :class:`RewardFn`
receives the env, the post-step state, the actions, and the reference body
state, and returns a per-env scalar.

Layout:

* :mod:`.base` — the :class:`RewardFn` protocol.
* :mod:`.kernels` — per-term WM kernels registered by task-config term name
  (the dual-state term's WM twin), plus the shared :class:`RewardInput` bundle.
* :mod:`.assemble` — :func:`build_reward_fn`, which reads the task's reward
  config off the real env and binds each term to its kernel. Weights/params are
  declared only in the task config; nothing here re-declares them.

A custom objective (reaching, manipulation, style...) is injected into
:class:`supermimic.base.envs.world_model_env.WorldModelEnv` via its ``reward_fn``
argument; the representation and the env stay untouched.
"""

from supermimic.base.semantics.reward.assemble import build_reward_fn
from supermimic.base.semantics.reward.base import RewardFn

__all__ = ["RewardFn", "build_reward_fn"]

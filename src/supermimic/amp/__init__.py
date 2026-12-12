"""AMP task: the tracking world model plus an imagined style-reward term.

Imports ``supermimic.base`` only; independent of :mod:`supermimic.tasks`.
The style term is not a dual-state reward term — the simulator has no
discriminator — so a task declares it through :class:`~supermimic.amp.cfg.AmpCfg`
at registration time and :class:`~supermimic.amp.runner.AmpRunner` appends it to
the world-model rollout only.
"""

__all__: list[str] = []

"""Pure semantic contracts: state space, sim context, command/goal, reward.

Nothing in this package imports an environment, a runner, or touches IO. Import
``state`` before ``command``: the command builders consume state semantics.
"""

__all__: list[str] = []

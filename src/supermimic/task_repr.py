"""Registry mapping env task ids to the state representation they require.

A task id is just a label; the representation is a property of the env config.
This module keeps the two decoupled: each task declares its representation once
at registration time (see the robot config's ``__init__``), and checkpoint
validation reads that declaration instead of parsing the task-id string.
"""

from __future__ import annotations

_TASK_REPRESENTATIONS: dict[str, str] = {}


def register_task_representation(task_id: str, representation: str) -> None:
  """Declare the representation an env task was built with."""
  _TASK_REPRESENTATIONS[task_id] = representation


def get_task_representation(task_id: str) -> str | None:
  """The declared representation for ``task_id``, or ``None`` if unregistered."""
  return _TASK_REPRESENTATIONS.get(task_id)


def check_representation_matches(task_id: str, representation_name: str) -> None:
  """Validate ``representation_name`` against the task's declared representation.

  ``representation_name`` comes from the run/checkpoint config; the expected
  value comes from the task's registration, not from the task-id string.
  """
  expected = get_task_representation(task_id)
  if expected is None:
    raise ValueError(
      f"Task '{task_id}' has no registered representation; cannot validate the "
      "checkpoint. Declare it with register_task_representation()."
    )
  if representation_name != expected:
    raise ValueError(
      f"{task_id} is a {expected} task but the run/checkpoint was trained with "
      f"{representation_name}; pass a matching task id"
    )

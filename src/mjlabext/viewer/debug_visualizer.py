import mujoco
import numpy as np

from mjlab.viewer import debug_visualizer
from abc import abstractmethod



class DebugVisualizer(debug_visualizer.DebugVisualizer):

    @abstractmethod
    def add_ghost_entity(
            self,
            qpos: np.ndarray,
            model: mujoco.MjModel,
            mocap_pos: np.ndarray | None = None,
            mocap_quat: np.ndarray | None = None,
            alpha: float = 0.5,
            label: str | None = None,
        ) -> None:
        ...

    @abstractmethod
    def add_ghost_bodies(
        self,
        model: mujoco.MjModel,
        body_ids: np.ndarray,
        body_xpos: np.ndarray,
        body_xquat: np.ndarray,
        label: str | None = None,
    ) -> None:
        ...


class NullDebugVisualizer(debug_visualizer.NullDebugVisualizer):

    def add_ghost_entity(
        self, qpos, model, alpha=0.5, label=None
    ) -> None:
        pass

    def add_ghost_bodies(
        self, model, body_ids, body_xpos, body_xquat, label=None
    ) -> None:
        pass


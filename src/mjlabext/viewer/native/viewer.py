import mujoco

from mjlab.viewer.native import viewer
from mjlabext.viewer.native.visualizer import MujocoNativeDebugVisualizer


class NativeMujocoViewer(viewer.NativeMujocoViewer):

  def _update_debug_visualizers(self, viewer: mujoco.viewer.Handle) -> None:
    viewer.user_scn.ngeom = 0
    if self._show_debug_vis and hasattr(self.env.unwrapped, "update_visualizers"):
      assert self.mjm is not None
      visualizer = MujocoNativeDebugVisualizer(
        viewer.user_scn, self.mjm, self.env_idx, self._show_all_envs
      )
      self.env.unwrapped.update_visualizers(visualizer)
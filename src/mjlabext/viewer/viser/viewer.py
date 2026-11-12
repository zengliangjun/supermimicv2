
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import viser
from typing_extensions import override

from mjlab.sim.sim import Simulation
from mjlab.viewer.base import (
  ViewerAction,
)
from mjlab.viewer.viser.overlays import (
  ViserCameraOverlays,
  ViserContactOverlays,
  ViserDebugOverlays,
  ViserTermOverlays,
)
from mjlab.viewer.viser import viewer

from mjlabext.viewer.viser.scene import MjlabViserScene


class ViserPlayViewer(viewer.ViserPlayViewer):

  @override
  def setup(self) -> None:
    """Setup the viewer resources."""
    sim = self.env.unwrapped.sim
    assert isinstance(sim, Simulation)

    self._threadpool = ThreadPoolExecutor(max_workers=1)
    self._counter = 0
    self._pending_update_reasons: set[viewer.UpdateReason] = set()

    # Create MjlabViserScene for all 3D visualization (with debug visualization enabled).
    self._scene = MjlabViserScene(
      server=self._server,
      mj_model=sim.mj_model,
      num_envs=self.env.num_envs,
      sim_model=sim.model,
      expanded_fields=sim.expanded_fields,
    )

    self._scene.env_idx = self.cfg.env_idx
    self._scene.debug_visualization_enabled = (
      True  # Enable debug visualization by default
    )

    # Create tab group.
    tabs = self._server.gui.add_tab_group()

    # Main tab with simulation controls and display settings.
    with tabs.add_tab("Controls", icon=viser.Icon.SETTINGS):
      # Status display.
      with self._server.gui.add_folder("Info"):
        self._status_html = self._server.gui.add_html("")

      # Simulation controls.
      with self._server.gui.add_folder("Simulation"):
        # Play/Pause button.
        self._pause_button = self._server.gui.add_button(
          "Play" if self._is_paused else "Pause",
          icon=viser.Icon.PLAYER_PLAY if self._is_paused else viser.Icon.PLAYER_PAUSE,
        )

        @self._pause_button.on_click
        def _(_) -> None:
          self.request_toggle_pause()

        # Single-step button.
        self._step_button = self._server.gui.add_button(
          "Step",
          icon=viser.Icon.PLAYER_TRACK_NEXT,
        )

        @self._step_button.on_click
        def _(_) -> None:
          self.request_single_step()

        # Reset button.
        reset_button = self._server.gui.add_button("Reset Environment")

        @reset_button.on_click
        def _(_) -> None:
          self.request_reset()

        # Speed controls.
        speed_buttons = self._server.gui.add_button_group(
          "Speed",
          options=["Slower", "1x", "Faster"],
        )

        @speed_buttons.on_click
        def _(event) -> None:
          if event.target.value == "Slower":
            self.request_speed_down()
          elif event.target.value == "1x":
            self.request_reset_speed()
          else:
            self.request_speed_up()

      # Let command terms create their own GUI controls.
      env = self.env.unwrapped
      if env.command_manager.active_terms:
        with self._server.gui.add_folder("Commands"):
          env.command_manager.create_gui(
            self._server,
            lambda: self._scene.env_idx,
            on_change=self._scene.request_update,
            request_action=self.request_action,
          )

      # Add standard visualization options from MjlabViserScene.
      def _debug_viz_extra() -> None:
        env.command_manager.create_debug_vis_gui(
          self._server, on_change=self._scene.request_update
        )
        self._create_sensor_debug_vis_gui()
        self._create_reward_debug_vis_gui()

      with self._server.gui.add_folder("Scene"):
        self._scene.create_scene_gui(
          camera_distance=self.cfg.distance,
          camera_azimuth=self.cfg.azimuth,
          camera_elevation=self.cfg.elevation,
          debug_viz_extra_gui=_debug_viz_extra,
        )

      self._camera_overlays = ViserCameraOverlays(self._server, self.env, sim.mj_model)
      if self._camera_overlays.has_cameras:
        with self._server.gui.add_folder("Camera Feeds"):
          self._camera_overlays.setup_controls()

    self._prev_env_idx = self._scene.env_idx

    # Visualization tab (overlay controls: contacts, forces, inertia, etc.).
    with tabs.add_tab("Visualization", icon=viser.Icon.EYE):
      self._scene.create_overlay_gui()

    self._term_overlays = ViserTermOverlays(
      self._server,
      self.env,
      self._scene,
      self.frame_time,
      reward_bar_max_terms=self.cfg.reward_bar_max_terms,
    )
    self._term_overlays.setup_tabs(tabs)
    self._debug_overlays = ViserDebugOverlays(self.env, self._scene)
    self._contact_overlays = ViserContactOverlays(self._scene)

    # Groups tab (geom/site/joint/tendon/actuator visibility).
    with tabs.add_tab("Groups", icon=viser.Icon.LAYERS_INTERSECT):
      self._scene.create_groups_gui()

    # Checkpoints tab (optional, when checkpoint_manager is provided).
    if self._ckpt_mgr is not None:
      is_wandb = self._ckpt_mgr.run_url is not None
      with tabs.add_tab("Checkpoints", icon=viser.Icon.DATABASE):
        if is_wandb:
          url = self._ckpt_mgr.run_url
          self._server.gui.add_html(
            '<div style="font-size:0.85em;line-height:1.25;'
            'padding:0 1em 0.5em 1em;">'
            "<strong>Source:</strong> W&B<br/>"
            f"<strong>Run:</strong>"
            f" {self._ckpt_mgr.run_name}<br/>"
            f"<strong>Status:</strong>"
            f" {self._ckpt_mgr.run_status}<br/>"
            f'<a href="{url}" target="_blank"'
            f' style="color:#3b82f6;">'
            f"Open in W&B</a>"
            "</div>"
          )
        else:
          self._server.gui.add_html(
            '<div style="font-size:0.85em;line-height:1.25;'
            'padding:0 1em 0.5em 1em;">'
            "<strong>Source:</strong> Local"
            "</div>"
          )

        self._ckpt_dropdown = self._server.gui.add_dropdown(
          "Checkpoint",
          options=[self._ckpt_mgr.current_name],
          initial_value=self._ckpt_mgr.current_name,
        )
        self._ckpt_user_event = Event()
        self._ckpt_user_event.set()

        @self._ckpt_dropdown.on_update
        def _(_) -> None:
          if self._ckpt_user_event.is_set():
            self._actions.append((ViewerAction.FETCH_CHECKPOINT, "selected"))

        ckpt_buttons = self._server.gui.add_button_group(
          "",
          options=["Sync", "Use Latest"],
        )

        @ckpt_buttons.on_click
        def _(event) -> None:
          if event.target.value == "Sync":
            self._actions.append((ViewerAction.FETCH_CHECKPOINT, "refresh"))
          else:
            self._actions.append((ViewerAction.FETCH_CHECKPOINT, "latest"))

      # Populate the dropdown on startup.
      self._actions.append((ViewerAction.FETCH_CHECKPOINT, "refresh"))
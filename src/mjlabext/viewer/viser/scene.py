
from __future__ import annotations

import threading
from typing import Any

import mujoco
import numpy as np
import torch
import trimesh
import viser
from mjviser.conversions import create_primitive_mesh, mujoco_mesh_to_trimesh
from mujoco import mjtGeom
from typing_extensions import override


from mjlab.viewer.viser import scene
from mjlabext.viewer.debug_visualizer import DebugVisualizer


def _create_geom_mesh(
    mj_model: mujoco.MjModel, geom_id: int
) -> trimesh.Trimesh | None:
    if mj_model.geom_type[geom_id] == mjtGeom.mjGEOM_MESH:
        return mujoco_mesh_to_trimesh(mj_model, geom_id)
    return create_primitive_mesh(mj_model, geom_id)

class MjlabViserScene(scene.MjlabViserScene, DebugVisualizer):
    def __init__(
        self,
        server: viser.ViserServer,
        mj_model: mujoco.MjModel,
        num_envs: int,
        sim_model: Any | None = None,
        expanded_fields: set[str] | None = None,
    ) -> None:
        super().__init__(server, mj_model, num_envs, sim_model, expanded_fields)
        self._queued_ghost_bodies: list = []
        # Ghost models need their own MjData: `mj_forward` writes into the data's
        # fixed-size arenas sized by the data's own model, so reusing the scene's
        # `_viz_data` (sized by the base model) with a differently shaped ghost
        # model corrupts the heap and segfaults later on unrelated reads.
        # Keyed by `id(model)`; the model is kept alive so the id stays valid.
        self._ghost_data: dict[int, tuple[mujoco.MjModel, mujoco.MjData]] = {}
        # `_sync_ghosts` runs on the viser update thread but may overlap with a
        # previous update; an MjData is not thread-safe, so serialize syncs.
        self._ghost_lock = threading.Lock()
        # Instance count each batched handle was created with.
        self._ghost_counts: dict[tuple[int, int], int] = {}

    def _viz_data_for(self, model: mujoco.MjModel) -> mujoco.MjData:
        """Per-ghost-model MjData, created once and reused across frames."""
        entry = self._ghost_data.get(id(model))
        if entry is None or entry[0] is not model:
            entry = (model, mujoco.MjData(model))
            self._ghost_data[id(model)] = entry
        return entry[1]

    @override
    def add_ghost_entity(
        self,
        qpos: np.ndarray | torch.Tensor,
        model: mujoco.MjModel,
        mocap_pos: np.ndarray | torch.Tensor | None = None,
        mocap_quat: np.ndarray | torch.Tensor | None = None,
        alpha: float = 0.5,
        label: str | None = None,
    ) -> None:
        del mocap_pos, mocap_quat
        if not self.debug_visualization_enabled:
            return
        qpos = scene._to_numpy(qpos)
        self._queued_ghosts.append(
            (qpos.copy(), model, alpha, label or f"env_{self.env_idx}")
        )

    @override
    def add_ghost_bodies(
        self,
        model: mujoco.MjModel,
        body_ids: np.ndarray,
        body_xpos: np.ndarray,
        body_xquat: np.ndarray,
        label: str | None = None,
    ) -> None:
        if not self.debug_visualization_enabled:
            return
        self._queued_ghost_bodies.append(
            (
                model,
                np.asarray(body_ids).copy(),
                np.asarray(body_xpos).copy(),
                np.asarray(body_xquat).copy(),
                label or f"env_{self.env_idx}",
            )
        )

    @override
    def clear(self) -> None:
        super().clear()
        self._queued_ghost_bodies.clear()

    def _collect_ghost_geoms(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        model_id: int,
        body_data: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray, np.ndarray]]],
        body_id_filter: set[int] | None = None,
    ) -> None:
        """Collect visible geom transforms from viz_data into body_data.

        Args:
        model: MuJoCo model for geom metadata.
        data: Visualization-only MjData belonging to ``model``.
        model_id: Identity key for the model (`id(model)`).
        body_data: Dict to populate with (position, wxyz, color_uint8) tuples.
        body_id_filter: If provided, only include geoms belonging to these bodies.
        """
        body_geoms: dict[int, list[int]] = {}
        for gi in range(model.ngeom):
            bid = model.geom_bodyid[gi]
            if body_id_filter is not None and bid not in body_id_filter:
                continue
            if model.geom_rgba[gi, 3] == 0:
                continue
            group = int(model.geom_group[gi])
            if group >= 6 or not self.geom_groups_visible[group]:
                continue
            if model.body_dofnum[bid] == 0 and model.body_parentid[bid] == 0:
                continue
            body_geoms.setdefault(bid, []).append(gi)

        for bid, bid_geom_ids in body_geoms.items():
            key = (model_id, bid)
            # Copy out of the MjData arenas: the transform consumer must never
            # hold a view into native memory that mujoco may reuse.
            pos = np.array(data.xpos[bid], dtype=np.float64, copy=True)
            # MuJoCo already stores the body orientation as a wxyz quaternion;
            # reading it directly avoids a matrix->quaternion conversion in the
            # viser update thread, which is where this path used to crash.
            wxyz = np.array(data.xquat[bid], dtype=np.float64, copy=True)
            if not (np.isfinite(pos).all() and np.isfinite(wxyz).all()):
                continue
            body_data.setdefault(key, []).append(
                (
                (pos + self._scene_offset).copy(),
                wxyz,
                (model.geom_rgba[bid_geom_ids[0]][:3] * 255).astype(np.uint8),
                )
            )

            # Cache combined mesh per (model, body).
            by_model = self._ghost_meshes.setdefault(model_id, {})
            if bid not in by_model:
                meshes = []
                for gid in bid_geom_ids:
                    mesh = _create_geom_mesh(model, gid)
                    if mesh is not None:
                        T = np.eye(4)
                        rot = np.zeros(9, dtype=np.float64)
                        mujoco.mju_quat2Mat(rot, np.asarray(model.geom_quat[gid]))
                        T[:3, :3] = rot.reshape(3, 3)
                        T[:3, 3] = model.geom_pos[gid]
                        mesh.apply_transform(T)
                        meshes.append(mesh)
                if meshes:
                    by_model[bid] = (
                        meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
                    )


    def _sync_ghosts(self) -> None:
        """Render queued ghosts as one batched handle per (model, body)."""
        # MjData is not thread-safe and viser updates can overlap, so two syncs
        # must never run `mj_forward` on the same data concurrently.
        with self._ghost_lock:
            self._sync_ghosts_locked()

    def _sync_ghosts_locked(self) -> None:
        # Snapshot: the queue is refilled by the env thread while we sync.
        ghosts = list(self._queued_ghosts)
        ghost_bodies = list(self._queued_ghost_bodies)
        if not ghosts and not ghost_bodies:
            for handle in self._ghost_handles.values():
                handle.visible = False
            return

        body_data: dict[
            tuple[int, int],
            list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        ] = {}
        alpha_by_model: dict[int, float] = {}

        # Process entity ghosts (FK-based).
        for qpos, model, alpha, _label in ghosts:
            model_id = id(model)
            alpha_by_model[model_id] = alpha

            # Forward kinematics on this model's own visualization-only MjData.
            data = self._viz_data_for(model)
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)

            self._collect_ghost_geoms(model, data, model_id, body_data)

        # Process body ghosts (direct world-frame poses, no FK).
        for model, body_ids, body_xpos, body_xquat, _label in ghost_bodies:
            model_id = id(model)
            alpha_by_model.setdefault(model_id, 0.5)

            data = self._viz_data_for(model)
            for i, bid in enumerate(body_ids):
                bid_int = int(bid)
                data.xpos[bid_int] = body_xpos[i]
                mujoco.mju_quat2Mat(data.xmat[bid_int], body_xquat[i])

            self._collect_ghost_geoms(
                model, data, model_id, body_data, set(int(b) for b in body_ids)
            )

        # Remove stale handles.
        for key in set(self._ghost_handles) - set(body_data):
            self._ghost_handles.pop(key).remove()
            self._ghost_counts.pop(key, None)

        # Create or update handles.
        for (model_id, bid), transforms in body_data.items():
            mesh = self._ghost_meshes.get(model_id, {}).get(bid)
            if mesh is None:
                continue

            positions = np.array([t[0] for t in transforms], dtype=np.float32)
            wxyzs = np.array([t[1] for t in transforms], dtype=np.float32)
            colors = np.array([t[2] for t in transforms], dtype=np.uint8)
            alpha = alpha_by_model.get(model_id, 0.5)
            key = (model_id, bid)

            # A batched handle's instance buffer is fixed at creation time:
            # assigning more rows than it was built with overruns that buffer
            # and corrupts the heap, so rebuild whenever the count changes.
            handle = self._ghost_handles.get(key)
            if handle is not None and self._ghost_counts.get(key) != len(positions):
                handle.remove()
                handle = None
                self._ghost_handles.pop(key, None)
                self._ghost_counts.pop(key, None)

            if handle is None:
                self._ghost_handles[key] = self.server.scene.add_batched_meshes_simple(
                f"/debug/ghosts/body_{bid}_{model_id}",
                mesh.vertices,
                mesh.faces,
                batched_wxyzs=wxyzs,
                batched_positions=positions,
                batched_colors=colors,
                opacity=alpha,
                cast_shadow=False,
                receive_shadow=False,
                )
                self._ghost_counts[key] = len(positions)
            else:
                try:
                    handle.batched_positions = positions
                    handle.batched_wxyzs = wxyzs
                    handle.batched_colors = colors
                    handle.visible = True
                except Exception:
                    handle.remove()
                    self._ghost_handles[key] = self.server.scene.add_batched_meshes_simple(
                        f"/debug/ghosts/body_{bid}_{model_id}",
                        mesh.vertices,
                        mesh.faces,
                        batched_wxyzs=wxyzs,
                        batched_positions=positions,
                        batched_colors=colors,
                        opacity=alpha,
                        cast_shadow=False,
                        receive_shadow=False,
                    )
                    self._ghost_counts[key] = len(positions)

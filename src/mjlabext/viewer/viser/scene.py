
from __future__ import annotations

from typing import Any

import mujoco
import numpy as np
import torch
import trimesh
import viser
import viser.transforms as vtf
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
        model_id: int,
        body_data: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray, np.ndarray]]],
        body_id_filter: set[int] | None = None,
    ) -> None:
        """Collect visible geom transforms from viz_data into body_data.

        Args:
        model: MuJoCo model for geom metadata.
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
            body_data.setdefault(key, []).append(
                (
                (self._viz_data.xpos[bid] + self._scene_offset).copy(),
                vtf.SO3.from_matrix(self._viz_data.xmat[bid].reshape(3, 3)).wxyz.copy(),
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
                        T[:3, :3] = vtf.SO3(model.geom_quat[gid]).as_matrix()
                        T[:3, 3] = model.geom_pos[gid]
                        mesh.apply_transform(T)
                        meshes.append(mesh)
                if meshes:
                    by_model[bid] = (
                        meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
                    )


    def _sync_ghosts(self) -> None:
        """Render queued ghosts as one batched handle per (model, body)."""
        if not self._queued_ghosts and not self._queued_ghost_bodies:
            for handle in self._ghost_handles.values():
                handle.visible = False
            return

        body_data: dict[
            tuple[int, int],
            list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        ] = {}
        alpha_by_model: dict[int, float] = {}

        # Process entity ghosts (FK-based).
        for qpos, model, alpha, _label in self._queued_ghosts:
            model_id = id(model)
            alpha_by_model[model_id] = alpha

            # Forward kinematics on the visualization-only MjData.
            self._viz_data.qpos[:] = qpos
            mujoco.mj_forward(model, self._viz_data)

            self._collect_ghost_geoms(model, model_id, body_data)

        # Process body ghosts (direct world-frame poses, no FK).
        for model, body_ids, body_xpos, body_xquat, _label in self._queued_ghost_bodies:
            model_id = id(model)
            alpha_by_model.setdefault(model_id, 0.5)

            for i, bid in enumerate(body_ids):
                bid_int = int(bid)
                self._viz_data.xpos[bid_int] = body_xpos[i]
                mujoco.mju_quat2Mat(self._viz_data.xmat[bid_int], body_xquat[i])

            self._collect_ghost_geoms(
                model, model_id, body_data, set(int(b) for b in body_ids)
            )

        # Remove stale handles.
        for key in set(self._ghost_handles) - set(body_data):
            self._ghost_handles.pop(key).remove()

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

            if key not in self._ghost_handles:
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
            else:
                handle = self._ghost_handles[key]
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

"""Live viewport simulation session manager, multi-layer cloth unification, and Shape Key baker."""
from __future__ import annotations

from dataclasses import dataclass, field
import time

import numpy as np
import bpy

from ..core import (
    ClothModel,
    LearnedOptimizer,
    NedoSolver,
    SimConfig,
    SimControl,
    SimState,
    TetModel,
    load_weights,
)
from .blender_mesh import (
    ColliderManager,
    apply_positions_to_object,
    blender_to_nedo,
    evaluate_pin_targets,
    extract_cloth_from_object,
    extract_merged_cloth_from_objects,
    extract_softbody_from_object,
)


@dataclass
class ObjectSimEntry:
    obj_name: str
    role: str  # "CLOTH" | "SOFTBODY" | "CLOTH_MERGED"
    model: ClothModel | TetModel
    solver: NedoSolver
    state: SimState
    local_rest: np.ndarray
    # For merged multi-layer cloth: list of (obj_name, v_start, v_end, local_rest)
    member_slices: list[tuple[str, int, int, np.ndarray]] = field(default_factory=list)


class SimulationSession:
    """Coordinates NeDO solvers across all simulated objects in the active Blender scene."""

    def __init__(self) -> None:
        self.entries: dict[str, ObjectSimEntry] = {}
        self.colliders = ColliderManager()
        self.is_live_playing: bool = False
        self._network_cache: tuple[str, LearnedOptimizer] | None = None
        self.last_frame_ms: float = 0.0
        self.total_steps: int = 0
        self.last_backend: str = "Not initialized"

    def _get_network(self, weights_path: str) -> LearnedOptimizer:
        key = weights_path.strip()
        if self._network_cache is not None and self._network_cache[0] == key:
            return self._network_cache[1]
        weights, cfg = load_weights(key if key else None)
        net = LearnedOptimizer(weights, cfg)
        self._network_cache = (key, net)
        return net

    def _build_config(self, scene: bpy.types.Scene, obj: bpy.types.Object) -> SimConfig:
        s_props = scene.nedo_scene
        o_props = obj.nedo_obj
        fps = max(float(scene.render.fps) / max(float(scene.render.fps_base), 1e-4), 1.0)
        substeps = max(1, int(s_props.substeps))
        dt = 1.0 / (fps * substeps)

        wind_z = np.array([s_props.wind_dir[0], s_props.wind_dir[1], s_props.wind_dir[2]], dtype=np.float32)
        wind_y = blender_to_nedo(wind_z)

        return SimConfig(
            density=o_props.density,
            tri_ke=o_props.tri_ke,
            tri_ka=o_props.tri_ka,
            edge_ke=o_props.edge_ke,
            friction=o_props.friction,
            cloth_friction=o_props.cloth_friction,
            tet_density=o_props.tet_density,
            young_modulus=o_props.young_modulus,
            poisson_ratio=o_props.poisson_ratio,
            dt=dt,
            gravity=s_props.gravity,
            gravity_dir=(0.0, -1.0, 0.0),
            damping_rate=s_props.damping_rate,
            wind_velocity=(float(wind_y[0]), float(wind_y[1]), float(wind_y[2])),
            wind_strength=s_props.wind_strength,
            body_contact_radius=s_props.body_contact_radius,
            body_contact_stiffness=s_props.body_contact_stiffness,
            enable_self_collision=s_props.enable_self_collision,
            cloth_contact_radius=s_props.cloth_contact_radius,
            cloth_contact_stiffness=s_props.cloth_contact_stiffness,
            friction_eps=s_props.friction_eps,
            stitch_stiffness=o_props.stitch_stiffness,
            enable_plasticity=o_props.enable_plasticity,
            plastic_yield=o_props.plastic_yield,
            plastic_rate=o_props.plastic_rate,
            enable_tearing=o_props.enable_tearing,
            tear_threshold=o_props.tear_threshold,
            iterations=s_props.iterations,
            enable_dat=s_props.enable_dat,
            query_radius=s_props.query_radius,
            dat_gamma=s_props.dat_gamma,
            reuse_contacts=s_props.reuse_contacts,
            initialization=s_props.initialization,
            use_native=(s_props.backend == "AUTO"),
        )

    def _active_sim_objects(self, scene: bpy.types.Scene) -> list[bpy.types.Object]:
        return [
            o for o in scene.objects
            if o.type == "MESH" and o.nedo_obj.role in ("CLOTH", "SOFTBODY")
        ]

    def _active_colliders(self, scene: bpy.types.Scene) -> list[bpy.types.Object]:
        return [
            o for o in scene.objects
            if o.type == "MESH" and o.nedo_obj.role == "COLLIDER" and not o.hide_viewport
        ]

    def _iter_member_objects(self, scene: bpy.types.Scene):
        """Yield (obj, local_rest) for every simulated Blender object (handles merged multi-layer cloth)."""
        for entry in self.entries.values():
            if entry.member_slices:
                for m_name, _s, _e, m_rest in entry.member_slices:
                    obj = scene.objects.get(m_name)
                    if obj is not None and obj.type == "MESH":
                        yield obj, m_rest
            else:
                obj = scene.objects.get(entry.obj_name)
                if obj is not None and obj.type == "MESH":
                    yield obj, entry.local_rest

    def initialize(self, scene: bpy.types.Scene) -> int:
        """Build solvers for all Cloth and Soft Body objects in the scene.

        When Self-Collision is enabled and 2+ Cloth objects exist, merges them into a single
        unified NeDO ClothModel so stacked garment layers collide penetration-free via DAT.
        """
        self.reset(scene, restore_meshes=False)
        s_props = scene.nedo_scene
        net = self._get_network(s_props.weights_path)
        sim_objs = self._active_sim_objects(scene)

        cloth_objs = [o for o in sim_objs if o.nedo_obj.role == "CLOTH"]
        soft_objs = [o for o in sim_objs if o.nedo_obj.role == "SOFTBODY"]

        if len(cloth_objs) >= 2 and s_props.enable_self_collision:
            merged_model, slices = extract_merged_cloth_from_objects(
                cloth_objs, filter_rings=s_props.filter_rings
            )
            cfg = self._build_config(scene, cloth_objs[0])
            solver = NedoSolver(merged_model, net, cfg)
            state = solver.create_state()
            self.entries["__NeDO_MultiLayer_Cloth__"] = ObjectSimEntry(
                obj_name=cloth_objs[0].name,
                role="CLOTH_MERGED",
                model=merged_model,
                solver=solver,
                state=state,
                local_rest=np.empty((0, 3), dtype=np.float32),
                member_slices=slices,
            )
            self.last_backend = solver.backend_name
        else:
            for obj in cloth_objs:
                model, local_rest = extract_cloth_from_object(
                    obj, pin_group=obj.nedo_obj.pin_group, filter_rings=s_props.filter_rings
                )
                cfg = self._build_config(scene, obj)
                solver = NedoSolver(model, net, cfg)
                state = solver.create_state()
                self.entries[obj.name] = ObjectSimEntry(
                    obj_name=obj.name,
                    role="CLOTH",
                    model=model,
                    solver=solver,
                    state=state,
                    local_rest=local_rest,
                )
                self.last_backend = solver.backend_name

        for obj in soft_objs:
            model, local_rest = extract_softbody_from_object(
                obj,
                pin_group=obj.nedo_obj.pin_group,
                resolution=obj.nedo_obj.tet_resolution,
                filter_rings=s_props.filter_rings,
            )
            cfg = self._build_config(scene, obj)
            solver = NedoSolver(model, net, cfg)
            state = solver.create_state()
            self.entries[obj.name] = ObjectSimEntry(
                obj_name=obj.name,
                role="SOFTBODY",
                model=model,
                solver=solver,
                state=state,
                local_rest=local_rest,
            )
            self.last_backend = solver.backend_name

        self.colliders.reset()
        self.total_steps = 0
        return len(self.entries)

    def reset(self, scene: bpy.types.Scene, restore_meshes: bool = True) -> None:
        if restore_meshes:
            for obj, local_rest in self._iter_member_objects(scene):
                if len(obj.data.vertices) == len(local_rest):
                    obj.data.vertices.foreach_set(
                        "co", np.ascontiguousarray(local_rest, dtype=np.float32).ravel()
                    )
                    obj.data.update()
        self.entries.clear()
        self.colliders.reset()
        self.total_steps = 0
        self.last_frame_ms = 0.0

    def _eval_entry_pins(self, scene: bpy.types.Scene, entry: ObjectSimEntry) -> np.ndarray | None:
        if not entry.solver.has_pins:
            return None
        if not entry.member_slices:
            obj = scene.objects.get(entry.obj_name)
            if obj is None:
                return None
            return evaluate_pin_targets(obj, entry.local_rest, entry.model, entry.solver.pin_indices)

        # Merged multi-layer cloth: assemble world-space pin targets across member objects
        pin_idx = entry.solver.pin_indices
        targets = entry.model.rest[pin_idx].copy()
        for m_name, v_start, v_end, m_rest in entry.member_slices:
            obj = scene.objects.get(m_name)
            if obj is None:
                continue
            mask = (pin_idx >= v_start) & (pin_idx < v_end)
            if np.any(mask):
                local_ids = pin_idx[mask] - v_start
                mat = np.array(obj.matrix_world, dtype=np.float32)
                world_z = (m_rest[local_ids] @ mat[:3, :3].T) + mat[:3, 3]
                targets[mask] = blender_to_nedo(world_z)
        return targets

    def step_frame(self, context: bpy.types.Context) -> float:
        """Advance all simulated objects by one Blender frame (N substeps)."""
        scene = context.scene
        if not self.entries:
            count = self.initialize(scene)
            if count == 0:
                return 0.0

        depsgraph = context.evaluated_depsgraph_get()
        colliders = self._active_colliders(scene)
        substeps = max(1, int(scene.nedo_scene.substeps))
        inv_substeps = 1.0 / substeps

        t0 = time.perf_counter()
        # Extract collider meshes once per frame (static BVHs cached, moving colliders interpolated)
        self.colliders.begin_frame(colliders, depsgraph)

        for entry in list(self.entries.values()):
            primary_obj = scene.objects.get(entry.obj_name)
            if primary_obj is None or primary_obj.type != "MESH":
                continue
            entry.solver.config = self._build_config(scene, primary_obj)

            for s in range(substeps):
                alpha = (s + 1) * inv_substeps
                pins = self._eval_entry_pins(scene, entry)
                b_pts, b_disp, b_nrm = self.colliders.query(
                    entry.state.positions,
                    colliders,
                    depsgraph=depsgraph,
                    cull_radius=max(entry.solver.config.body_contact_radius * 6.0, 0.05),
                    substep_alpha=alpha,
                    inv_substeps=inv_substeps,
                )
                ctrl = SimControl(
                    pin_targets=pins,
                    body_points=b_pts,
                    body_disp=b_disp,
                    body_normals=b_nrm,
                )
                entry.solver.step(entry.state, ctrl)

            if entry.member_slices:
                for m_name, v_start, v_end, _m_rest in entry.member_slices:
                    m_obj = scene.objects.get(m_name)
                    if m_obj is not None and m_obj.type == "MESH":
                        apply_positions_to_object(
                            m_obj, entry.state.positions[v_start:v_end], entry.model
                        )
            else:
                apply_positions_to_object(primary_obj, entry.state.positions, entry.model)

            self.last_backend = entry.solver.backend_name

        self.total_steps += 1
        self.last_frame_ms = (time.perf_counter() - t0) * 1000.0
        return self.last_frame_ms

    def bake_to_shape_keys(
        self, context: bpy.types.Context, frame_start: int, frame_end: int
    ) -> tuple[int, float]:
        """Bake frames [frame_start..frame_end] into animated Blender Shape Keys."""
        scene = context.scene
        t0 = time.perf_counter()
        orig_frame = scene.frame_current

        scene.frame_set(frame_start)
        count = self.initialize(scene)
        if count == 0:
            return 0, 0.0

        member_objs = [obj for obj, _ in self._iter_member_objects(scene)]
        for obj in member_objs:
            if obj.data.shape_keys:
                for kb in list(obj.data.shape_keys.key_blocks):
                    if kb.name.startswith("NeDO_F"):
                        obj.shape_key_remove(kb)
            if not obj.data.shape_keys:
                obj.shape_key_add(name="Basis", from_mix=False)

        frames_baked = 0
        for f in range(frame_start, frame_end + 1):
            scene.frame_set(f)
            if f > frame_start:
                self.step_frame(context)
            for obj in member_objs:
                kb = obj.shape_key_add(name=f"NeDO_F{f:04d}", from_mix=False)
                n_v = len(obj.data.vertices)
                coords = np.empty(n_v * 3, dtype=np.float32)
                obj.data.vertices.foreach_get("co", coords)
                kb.data.foreach_set("co", coords)

                if f > frame_start:
                    kb.value = 0.0
                    kb.keyframe_insert("value", frame=f - 1)
                kb.value = 1.0
                kb.keyframe_insert("value", frame=f)
                if f < frame_end:
                    kb.value = 0.0
                    kb.keyframe_insert("value", frame=f + 1)
            frames_baked += 1

        self.reset(scene, restore_meshes=True)
        scene.frame_set(orig_frame)
        return frames_baked, (time.perf_counter() - t0)


_SESSION = SimulationSession()


def get_session() -> SimulationSession:
    return _SESSION

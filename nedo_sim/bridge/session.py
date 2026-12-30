"""Live viewport simulation session manager, multi-layer cloth unification, and Shape Key baker."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import re
import tempfile
import time

import numpy as np
import bpy

from ..core import (
    ClothModel,
    CoupledSolverGroup,
    LearnedOptimizer,
    NedoSolver,
    SimConfig,
    SimControl,
    SimState,
    TetModel,
    load_weights,
)
from ..core.native_bridge import get_active_backend_status
from .blender_mesh import (
    NO_TEAR_FRAME,
    ColliderManager,
    PinBinding,
    apply_positions_to_object,
    attach_baked_tear_mask,
    blender_to_nedo,
    clear_torn_faces_on_object,
    collision_diagonals,
    extract_cloth_from_object,
    extract_cloth_pin_indices,
    extract_softbody_from_object,
    extract_softbody_pin_node_indices,
    extract_tri_to_poly,
    mark_baked_collision_triangulation,
    positions_to_local_z_up,
    remove_baked_tear_mask,
    remove_collision_triangulation,
    restore_preview_rest,
    set_collision_triangulation,
    sync_torn_faces_to_object,
    torn_polygon_mask,
)
from .point_cache import PC2Writer, attach_mesh_cache_modifier, remove_mesh_cache_modifier


@dataclass
class ObjectSimEntry:
    obj_name: str
    obj_uid: int
    role: str  # "CLOTH" | "SOFTBODY"
    model: ClothModel | TetModel
    solver: NedoSolver
    state: SimState
    local_rest: np.ndarray
    pin_binding: PinBinding
    pin_mode: str = "HARD"  # "HARD" | "ATTACH"
    tri_to_poly: np.ndarray | None = None
    rest_diagonals: np.ndarray | None = None
    bake_triangulation: bool = False
    last_torn_count: int = 0


@dataclass
class BakeSession:
    mode: str  # "POINT_CACHE" | "SHAPE_KEYS"
    frame_start: int
    frame_end: int
    orig_frame: int
    orig_subframe: float
    t0: float
    objects: dict[str, tuple[bpy.types.Object, bpy.types.Mesh]] = field(default_factory=dict)
    writers: dict[str, PC2Writer] = field(default_factory=dict)
    cache_paths: dict[str, Path] = field(default_factory=dict)
    tear_frames: dict[str, np.ndarray] = field(default_factory=dict)
    staged_keys: dict[str, list[tuple[str, int]]] = field(default_factory=dict)
    added_shape_bases: set[str] = field(default_factory=set)
    original_shared_meshes: list[tuple[bpy.types.Object, bpy.types.Mesh, bpy.types.Mesh]] = field(default_factory=list)
    suspended: list[tuple[object, str, bool]] = field(default_factory=list)
    frames_baked: int = 0
    cache_stage: tempfile.TemporaryDirectory | None = None

    def set_playback(self, *, restore=False):
        for item, prop, original in self.suspended:
            try:
                value = original if restore else prop == "mute"
                if getattr(item, prop) != value:
                    setattr(item, prop, value)
            except ReferenceError:
                # A modal bake can outlive a deleted object.
                continue

    def ready_to_publish(self):
        if not self.objects or not 0 < self.frames_baked == self.frame_end - self.frame_start + 1:
            return False
        for name in self.objects:
            obj = self.target(name)
            if obj is None or obj.data.users > 1:
                return False
            if self.mode == "SHAPE_KEYS":
                keys = obj.data.shape_keys
                staged = self.staged_keys.get(name, ())
                if not keys or len(staged) != self.frames_baked:
                    return False
                if any(key not in keys.key_blocks for key, _ in staged):
                    return False
            elif self.writers[name].num_samples != self.frames_baked:
                return False
        return True

    def target(self, name: str) -> bpy.types.Object | None:
        obj, mesh = self.objects[name]
        try:
            return obj if obj.type == "MESH" and obj.data == mesh else None
        except ReferenceError:
            return None


@dataclass
class AsyncFramePlan:
    active_names: list[str]
    collider_names: list[str]
    substeps: int
    current_substep: int
    inv_substeps: float
    use_coupled: bool
    scene_cfg: SimConfig | None
    frame_t0: float


class SimulationSession:
    """Coordinates NeDO solvers across all simulated objects in the active Blender scene."""

    def __init__(self) -> None:
        self.entries: dict[str, ObjectSimEntry] = {}
        self._scene_id: int | None = None
        self.colliders = ColliderManager()
        self._coupled_group: CoupledSolverGroup | None = None
        self.is_live_playing: bool = False
        self.is_baking: bool = False
        self._seeking_timeline = False
        self._timeline_cursor: tuple[int, int, int] | None = None
        self._network_cache: tuple[str, LearnedOptimizer] | None = None
        self.last_frame_ms: float = 0.0
        self.total_steps: int = 0
        self.last_backend: str = get_active_backend_status()[0]
        self._executor: ThreadPoolExecutor | None = None
        self._inflight_future: Future | None = None
        self._frame_plan: AsyncFramePlan | None = None
        self._cancel_requested: bool = False
        self.async_status: str = ""

    def _get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nedo_worker")
        return self._executor

    @property
    def is_async_busy(self) -> bool:
        return self._frame_plan is not None or self._inflight_future is not None

    def cancel_async(self, wait: bool = False) -> None:
        self._cancel_requested = self._inflight_future is not None and not wait
        self._frame_plan = None
        self.async_status = ""
        if wait and self._inflight_future is not None:
            try:
                self._inflight_future.result()
            except Exception:
                pass
            finally:
                self._inflight_future = None

    def shutdown_executor(self) -> None:
        self.cancel_async(wait=True)
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None

    def _get_network(self, settings) -> LearnedOptimizer:
        path = settings.weights_path.strip()
        path = bpy.path.abspath(path) if path else None
        key = path or settings.checkpoint
        if self._network_cache is not None and self._network_cache[0] == key:
            return self._network_cache[1]
        weights, cfg = load_weights(path, checkpoint=settings.checkpoint)
        net = LearnedOptimizer(weights, cfg)
        self._network_cache = (key, net)
        return net

    def _build_config(
        self, scene: bpy.types.Scene, obj: bpy.types.Object, *, has_colliders: bool
    ) -> SimConfig:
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
            attachment_stiffness=o_props.attachment_stiffness,
            preserve_rest_angles=o_props.preserve_rest_angles,
            enable_plasticity=o_props.enable_plasticity,
            plastic_yield=o_props.plastic_yield,
            plastic_rate=o_props.plastic_rate,
            enable_tearing=o_props.enable_tearing,
            tear_threshold=o_props.tear_threshold,
            iterations=s_props.iterations,
            enable_dat=s_props.enable_dat,
            enable_joint_body_dat=(
                has_colliders and o_props.role == "CLOTH" and s_props.enable_dat and s_props.enable_joint_body_dat
            ),
            query_radius=s_props.query_radius,
            dat_gamma=s_props.dat_gamma,
            reuse_contacts=s_props.reuse_contacts,
            initialization=s_props.initialization,
            gradient_clip=s_props.gradient_clip,
            use_native=(s_props.backend != "NUMPY"),
            inference_device=s_props.backend,
            scale_scope=s_props.scale_scope,
        )

    def has_active_scene(self, scene: bpy.types.Scene) -> bool:
        return bool(self.entries) and self._scene_id == scene.as_pointer()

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
        """Yield (obj, local_rest) for every simulated Blender object."""
        objects_by_uid = {obj.session_uid: obj for obj in scene.objects if obj.type == "MESH"}
        for entry in self.entries.values():
            obj = objects_by_uid.get(entry.obj_uid)
            if obj is not None:
                yield obj, entry.local_rest

    @staticmethod
    def _action_bindings(obj):
        keys = obj.data.shape_keys
        animation = keys.animation_data if keys else None
        if not animation:
            return
        if animation.action:
            yield animation
        pending = [strip for track in animation.nla_tracks for strip in track.strips]
        while pending:
            strip = pending.pop()
            if strip.type == "META":
                pending.extend(strip.strips)
            elif strip.action:
                yield strip

    @classmethod
    def _shape_curves(cls, obj):
        seen = set()
        for binding in cls._action_bindings(obj):
            action = binding.action
            slot = getattr(binding, "action_slot", None)
            identity = (action, slot)
            if identity in seen:
                continue
            seen.add(identity)
            if not hasattr(action, "slots"):
                yield action.fcurves
            elif slot:
                for layer in action.layers:
                    for strip in layer.strips:
                        bag = strip.channelbag(slot)
                        if bag:
                            yield bag.fcurves

    @classmethod
    def _isolate_actions(cls, obj, actions):
        # A mesh copy can still share its animation with another Key datablock.
        copies = {}
        for binding in cls._action_bindings(obj):
            action = binding.action
            if action not in actions:
                continue
            if action not in copies:
                if action.users <= 1 and not action.library:
                    continue
                copies[action] = action.copy()
            slot = getattr(binding, "action_slot", None)
            binding.action = copies[action]
            if slot:
                binding.action_slot = copies[action].slots[slot.identifier]

    @classmethod
    def _baked_shape_keys(cls, obj, *, include_ambiguous=False):
        for curves in cls._shape_curves(obj):
            legacy = {}
            for curve in curves:
                match = re.fullmatch(r'key_blocks\["(NeDO_F(-[0-9]{3,}|[0-9]{4,})(?:\.[0-9]+)?)"\]\.value', curve.data_path)
                if not match or match[1] not in obj.data.shape_keys.key_blocks:
                    continue
                if curve.group and curve.group.name == "NeDO Bake":
                    yield match[1], curves, curve
                elif not curve.group and "." not in match[1] and len(curve.keyframe_points) in (1, 2, 3):
                    # Older bakes have no group. Require the original one-frame pulse.
                    frame = int(match[2])
                    points = [tuple(point.co) for point in curve.keyframe_points]
                    pulse = [(frame - 1, 0), (frame, 1), (frame + 1, 0)]
                    # Only suspend an ambiguous pulse while sampling replacement pins.
                    if include_ambiguous and points == pulse[1:2]:
                        yield match[1], curves, curve
                    if points in (pulse, pulse[:2], pulse[1:]):
                        legacy[frame] = (match[1], curves, curve)
            # A single unmarked key cannot establish ownership.
            for frame, item in legacy.items():
                if frame - 1 in legacy or frame + 1 in legacy:
                    yield item

    @classmethod
    def clear_baked_shape_keys(cls, obj, *, inserting=False):
        actions = {curve.id_data for _, _, curve in cls._baked_shape_keys(obj)}
        keys = obj.data.shape_keys
        if inserting and keys and keys.animation_data:
            actions.add(keys.animation_data.action)
        if not actions:
            return 0
        cls._isolate_actions(obj, actions)
        names = set()
        for name, curves, curve in list(cls._baked_shape_keys(obj)):
            names.add(name)
            curves.remove(curve)
        for name in names:
            obj.shape_key_remove(obj.data.shape_keys.key_blocks[name])
        return len(names)

    @classmethod
    def _is_baked(cls, obj: bpy.types.Object) -> bool:
        return obj.modifiers.get("NeDO_Cache") is not None or any(
            cls._baked_shape_keys(obj)
        )

    def initialize(
        self, scene: bpy.types.Scene, depsgraph: bpy.types.Depsgraph | None = None, *, unbaked_only: bool = False
    ) -> int:
        """Build per-object solvers and optional unified CoupledSurfaceContacts across Cloth & Soft Body."""
        self.cancel_async(wait=True)
        self.reset(scene, restore_meshes=False)
        self._scene_id = scene.as_pointer()
        s_props = scene.nedo_scene
        net = self._get_network(s_props)
        sim_objs = self._active_sim_objects(scene)
        colliders = self._active_colliders(scene)

        for obj in sim_objs:
            if unbaked_only and self._is_baked(obj):
                continue
            if restore_preview_rest(obj):
                clear_torn_faces_on_object(obj)
            o_props = obj.nedo_obj
            freeze_pins = (o_props.pin_mode == "HARD")
            if o_props.role == "CLOTH":
                use_morton = len(obj.data.vertices) >= 2048
                model, local_rest = extract_cloth_from_object(
                    obj,
                    pin_group=o_props.pin_group,
                    filter_rings=s_props.filter_rings,
                    preserve_rest_angles=o_props.preserve_rest_angles,
                    density_group=o_props.density_group,
                    stiffness_group=o_props.stiffness_group,
                    bending_group=o_props.bending_group,
                    weight_min_scale=o_props.weight_min_scale,
                    use_morton=use_morton,
                    freeze_pins=freeze_pins,
                )
                pin_idx = (
                    np.nonzero(model.pinned)[0].astype(np.int32)
                    if freeze_pins
                    else extract_cloth_pin_indices(obj, model, o_props.pin_group)
                )
                tri_poly = extract_tri_to_poly(obj)
            else:
                model, local_rest = extract_softbody_from_object(
                    obj,
                    pin_group=o_props.pin_group,
                    resolution=o_props.tet_resolution,
                    filter_rings=s_props.filter_rings,
                    density_group=o_props.density_group,
                    stiffness_group=o_props.stiffness_group,
                    weight_min_scale=o_props.weight_min_scale,
                    freeze_pins=freeze_pins,
                )
                pin_idx = (
                    np.nonzero(model.pinned)[0].astype(np.int32)
                    if freeze_pins
                    else extract_softbody_pin_node_indices(obj, model, o_props.pin_group)
                )
                tri_poly = None

            rest_diagonals = collision_diagonals(obj.data) if o_props.role == "CLOTH" else None
            cfg = self._build_config(scene, obj, has_colliders=bool(colliders))
            use_diagonals = cfg.enable_dat and (cfg.enable_self_collision or cfg.enable_joint_body_dat)
            if o_props.role == "CLOTH" and not self.is_baking and not self._is_baked(obj):
                if use_diagonals:
                    set_collision_triangulation(obj, rest_diagonals)
                else:
                    remove_collision_triangulation(obj)
                    remove_collision_triangulation(obj, baked=True)
            solver = NedoSolver(model, net, cfg)
            state = solver.create_state()
            pin_binding = PinBinding.build(obj, model, pin_idx, depsgraph=depsgraph)
            self.entries[obj.name] = ObjectSimEntry(
                obj_name=obj.name,
                obj_uid=obj.session_uid,
                role=o_props.role,
                model=model,
                solver=solver,
                state=state,
                local_rest=local_rest,
                pin_binding=pin_binding,
                pin_mode=o_props.pin_mode,
                tri_to_poly=tri_poly,
                rest_diagonals=rest_diagonals,
                bake_triangulation=self.is_baking and use_diagonals,
            )
            self.last_backend = solver.backend_name

        if s_props.enable_self_collision and len(self.entries) >= 2:
            self._coupled_group = CoupledSolverGroup([e.solver for e in self.entries.values()])
        else:
            self._coupled_group = None

        self.colliders.reset()
        if colliders and self.entries:
            # Point contacts and joint projection both use collider motion.
            self.colliders.begin_frame(colliders, depsgraph or bpy.context.evaluated_depsgraph_get())
        self.total_steps = 0
        return len(self.entries)

    def reset(self, scene: bpy.types.Scene, restore_meshes: bool = True) -> None:
        self.cancel_async(wait=True)
        if restore_meshes:
            restored = set()
            for obj in scene.objects:
                if obj.type != "MESH":
                    continue
                remove_collision_triangulation(obj)
                if restore_preview_rest(obj):
                    restored.add(obj.data.as_pointer())
                    clear_torn_faces_on_object(obj)
            if self._scene_id == scene.as_pointer():
                for obj, local_rest in self._iter_member_objects(scene):
                    if obj.data.as_pointer() not in restored and len(obj.data.vertices) == len(local_rest):
                        obj.data.vertices.foreach_set("co", local_rest.ravel())
                        obj.data.update()
                    clear_torn_faces_on_object(obj)
        self.entries.clear()
        self._scene_id = None
        self._coupled_group = None
        self.colliders.reset()
        self._timeline_cursor = None
        self.total_steps = 0
        self.last_frame_ms = 0.0

    def seek_timeline(self, context: bpy.types.Context) -> None:
        """Rebuild from the start on rewinds and integrate each intermediate frame on jumps."""
        if self.is_live_playing or self.is_baking or self._seeking_timeline:
            return
        scene = context.scene
        target = scene.frame_current
        start = scene.frame_start
        timeline = (scene.as_pointer(), start)
        unbaked_names = {
            obj.name for obj in self._active_sim_objects(scene)
            if not self._is_baked(obj)
        }
        cursor = self._timeline_cursor
        if cursor is not None and (cursor[:2] != timeline or self.entries.keys() != unbaked_names):
            cursor = None
        if cursor == (*timeline, target):
            return
        self._timeline_cursor = None
        if not unbaked_names:
            return

        self._seeking_timeline = True
        subframe = scene.frame_subframe
        try:
            # A sequential seek continues the existing state. A rewind replays
            # from rest so velocities, pin targets and collision history agree.
            if cursor is not None and start < cursor[2] < target:
                last_frame = cursor[2]
            else:
                self.reset(scene)
                if target <= start:
                    return
                scene.frame_set(start)
                if not self.initialize(scene, context.evaluated_depsgraph_get(), unbaked_only=True):
                    return
                last_frame = start

            for frame in range(last_frame + 1, target + 1):
                if scene.frame_current != frame or scene.frame_subframe:
                    scene.frame_set(frame)
                self.step_frame(context)
        finally:
            try:
                if scene.frame_current != target or scene.frame_subframe != subframe:
                    scene.frame_set(target, subframe=subframe)
            finally:
                self._seeking_timeline = False
        self._timeline_cursor = (*timeline, target)

    def _update_entry_config(
        self, scene: bpy.types.Scene, obj: bpy.types.Object, entry: ObjectSimEntry, *, has_colliders: bool,
    ) -> None:
        previous = entry.solver.config
        current = self._build_config(scene, obj, has_colliders=has_colliders)
        entry.solver.config = current
        if entry.rest_diagonals is None or (not self.is_baking and self._is_baked(obj)):
            return

        was_active = previous.enable_dat and (previous.enable_self_collision or previous.enable_joint_body_dat)
        is_active = current.enable_dat and (current.enable_self_collision or current.enable_joint_body_dat)
        if self.is_baking:
            entry.bake_triangulation |= is_active
            return
        if is_active and not was_active:
            set_collision_triangulation(obj, entry.rest_diagonals)
        elif was_active and not is_active:
            remove_collision_triangulation(obj)

    def _build_substep_control(
        self,
        entry: ObjectSimEntry,
        obj: bpy.types.Object,
        colliders: list[bpy.types.Object],
        depsgraph: bpy.types.Depsgraph,
        alpha: float,
        inv_substeps: float,
        body_mesh: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    ) -> SimControl:
        targets = entry.pin_binding.evaluate(obj, entry.local_rest, entry.model, substep_alpha=alpha)
        pin_targets = targets if entry.pin_mode == "HARD" else None
        attach_ids = entry.pin_binding.pin_indices if (entry.pin_mode == "ATTACH" and targets is not None) else None
        attach_targets = targets if entry.pin_mode == "ATTACH" else None

        cfg = entry.solver.config
        cull_radius = max(cfg.body_contact_radius * 6.0, 0.05)
        if colliders and entry.role == "SOFTBODY" and cfg.body_contact_stiffness > 0.0:
            # Find contact planes before a fast cage node can step through them.
            max_speed = float(np.linalg.norm(entry.state.velocity, axis=1).max())
            travel = (max_speed + cfg.gravity * cfg.dt) * cfg.dt
            cull_radius = max(cull_radius, travel + cfg.body_contact_radius)
        b_pts, b_disp, b_nrm = self.colliders.query(
            entry.state.positions,
            colliders,
            depsgraph=depsgraph,
            cull_radius=cull_radius,
            substep_alpha=alpha,
            inv_substeps=inv_substeps,
        )
        return SimControl(
            pin_targets=pin_targets,
            body_points=b_pts,
            body_disp=b_disp,
            body_normals=b_nrm,
            attachment_ids=attach_ids,
            attachment_targets=attach_targets,
            body_mesh_prev_verts=(body_mesh[0] if body_mesh is not None else None),
            body_mesh_verts=(body_mesh[1] if body_mesh is not None else None),
            body_mesh_faces=(body_mesh[2] if body_mesh is not None else None),
        )

    def _finalize_frame(
        self, scene: bpy.types.Scene, active_names: list[str], t0: float
    ) -> float:
        for name in active_names:
            entry = self.entries.get(name)
            obj = scene.objects.get(name)
            if entry is None or obj is None or obj.type != "MESH" or obj.session_uid != entry.obj_uid:
                continue
            if not self.is_baking and obj.data.users > 1:
                # A preview must not write simulated coordinates into another object's mesh.
                obj.data = obj.data.copy()
                obj.data.use_fake_user = False
            apply_positions_to_object(
                obj, entry.state.positions, entry.model,
                preview_rest=None if self.is_baking else entry.local_rest,
            )
            if (
                entry.role == "CLOTH"
                and entry.solver.config.enable_tearing
                and entry.state.active_faces is not None
                and entry.tri_to_poly is not None
            ):
                torn_n = int(np.count_nonzero(~entry.state.active_faces))
                if torn_n > 0 or torn_n != entry.last_torn_count:
                    sync_torn_faces_to_object(
                        obj, entry.state.active_faces, entry.tri_to_poly, face_perm=entry.model.face_perm
                    )
                    entry.last_torn_count = torn_n
        self.last_backend = " / ".join(dict.fromkeys(e.solver.backend_name for e in self.entries.values()))

        self.total_steps += 1
        if not self._seeking_timeline:
            self._timeline_cursor = None
        self.last_frame_ms = (time.perf_counter() - t0) * 1000.0
        return self.last_frame_ms

    def begin_frame_async(self, context: bpy.types.Context) -> bool:
        """Prepare a frame on the main thread and submit substep 0 to the background worker."""
        if self._inflight_future is not None:
            if not self._inflight_future.done():
                return False
            try:
                self._inflight_future.result()
            except Exception:
                pass
            self._inflight_future = None

        scene = context.scene
        depsgraph = context.evaluated_depsgraph_get()
        if not self.has_active_scene(scene):
            count = self.initialize(scene, depsgraph=depsgraph)
            if count == 0:
                return False

        colliders = self._active_colliders(scene)
        s_props = scene.nedo_scene
        substeps = max(1, int(s_props.substeps))
        inv_substeps = 1.0 / substeps

        t0 = time.perf_counter()
        self.colliders.begin_frame(colliders, depsgraph)

        net = self._get_network(scene.nedo_scene)
        active_items: list[tuple[ObjectSimEntry, bpy.types.Object]] = []
        for entry in list(self.entries.values()):
            obj = scene.objects.get(entry.obj_name)
            if obj is None or obj.type != "MESH" or obj.session_uid != entry.obj_uid:
                continue
            entry.solver.network = net
            self._update_entry_config(scene, obj, entry, has_colliders=bool(colliders))
            entry.pin_binding.begin_frame(scene, depsgraph)
            active_items.append((entry, obj))

        if not active_items:
            return False

        use_coupled = (
            self._coupled_group is not None
            and s_props.enable_self_collision
            and len(active_items) == len(self._coupled_group.solvers)
            and len(active_items) >= 2
        )
        scene_cfg = active_items[0][0].solver.config if use_coupled else None
        self._frame_plan = AsyncFramePlan(
            active_names=[entry.obj_name for entry, _ in active_items],
            collider_names=[c.name for c in colliders],
            substeps=substeps,
            current_substep=0,
            inv_substeps=inv_substeps,
            use_coupled=use_coupled,
            scene_cfg=scene_cfg,
            frame_t0=t0,
        )
        self._cancel_requested = False
        return self._submit_next_substep(context)

    def _submit_next_substep(self, context: bpy.types.Context) -> bool:
        plan = self._frame_plan
        if plan is None or self._cancel_requested:
            return False

        scene = context.scene
        depsgraph = context.evaluated_depsgraph_get()
        colliders = [
            o for o in (scene.objects.get(n) for n in plan.collider_names)
            if o is not None and o.type == "MESH" and not o.hide_viewport
        ]
        items: list[tuple[ObjectSimEntry, bpy.types.Object]] = []
        for name in plan.active_names:
            entry = self.entries.get(name)
            obj = scene.objects.get(name)
            if entry is not None and obj is not None and obj.type == "MESH" and obj.session_uid == entry.obj_uid:
                items.append((entry, obj))

        if not items:
            self._frame_plan = None
            self.async_status = ""
            return False

        s = plan.current_substep
        prev_alpha = s * plan.inv_substeps
        alpha = (s + 1) * plan.inv_substeps

        if (
            plan.use_coupled
            and self._coupled_group is not None
            and plan.scene_cfg is not None
            and len(items) == len(self._coupled_group.solvers)
        ):
            states = [entry.state for entry, _ in items]
            controls = [
                self._build_substep_control(entry, obj, colliders, depsgraph, alpha, plan.inv_substeps, None)
                for entry, obj in items
            ]
            group = self._coupled_group
            scene_cfg = plan.scene_cfg
            body_mesh = (
                self.colliders.combined_mesh_substep(prev_alpha, alpha)
                if all(entry.solver.config.enable_joint_body_dat for entry, _ in items)
                else None
            )

            def _run_coupled() -> None:
                group.step(states, controls, scene_cfg, body_mesh=body_mesh)

            self.async_status = f"Substep {s + 1}/{plan.substeps}"
            self._inflight_future = self._get_executor().submit(_run_coupled)
        else:
            jobs = []
            for entry, obj in items:
                body_mesh = (
                    self.colliders.combined_mesh_substep(prev_alpha, alpha)
                    if entry.solver.config.enable_joint_body_dat
                    else None
                )
                ctrl = self._build_substep_control(
                    entry, obj, colliders, depsgraph, alpha, plan.inv_substeps, body_mesh
                )
                jobs.append((entry.solver, entry.state, ctrl))

            def _run_uncoupled() -> None:
                for slv, st, ct in jobs:
                    slv.step(st, ct)

            self.async_status = f"Substep {s + 1}/{plan.substeps}"
            self._inflight_future = self._get_executor().submit(_run_uncoupled)

        return True

    def poll_frame_async(self, context: bpy.types.Context) -> tuple[str, float]:
        """Poll background substep worker. Returns (status, frame_ms).

        Status is one of: 'IDLE', 'RUNNING', 'SUBSTEP_DONE', 'FRAME_DONE', 'CANCELLED'.
        """
        if self._frame_plan is not None and self._scene_id != context.scene.as_pointer():
            self.cancel_async(wait=True)
            return "IDLE", 0.0
        if self._inflight_future is None:
            if self._cancel_requested:
                self._cancel_requested = False
                self._frame_plan = None
                self.async_status = ""
                return "CANCELLED", 0.0
            return "IDLE", 0.0

        if not self._inflight_future.done():
            return "RUNNING", 0.0

        fut = self._inflight_future
        self._inflight_future = None
        fut.result()  # Re-raise worker exception on main thread if any

        if self._cancel_requested or self._frame_plan is None:
            self._cancel_requested = False
            self._frame_plan = None
            self.async_status = ""
            return "CANCELLED", 0.0

        plan = self._frame_plan
        plan.current_substep += 1
        if plan.current_substep < plan.substeps:
            if self._submit_next_substep(context):
                return "SUBSTEP_DONE", 0.0
            self._frame_plan = None
            self.async_status = ""
            return "CANCELLED", 0.0

        ms = self._finalize_frame(context.scene, plan.active_names, plan.frame_t0)
        self._frame_plan = None
        self.async_status = ""
        return "FRAME_DONE", ms

    def step_frame(self, context: bpy.types.Context) -> float:
        """Advance all simulated objects by one Blender frame (N substeps)."""
        if self.is_async_busy:
            self.cancel_async(wait=True)
        scene = context.scene
        depsgraph = context.evaluated_depsgraph_get()
        if not self.has_active_scene(scene):
            count = self.initialize(scene, depsgraph=depsgraph)
            if count == 0:
                return 0.0

        colliders = self._active_colliders(scene)
        s_props = scene.nedo_scene
        substeps = max(1, int(s_props.substeps))
        inv_substeps = 1.0 / substeps

        t0 = time.perf_counter()
        self.colliders.begin_frame(colliders, depsgraph)

        net = self._get_network(scene.nedo_scene)
        active_items: list[tuple[ObjectSimEntry, bpy.types.Object]] = []
        for entry in list(self.entries.values()):
            obj = scene.objects.get(entry.obj_name)
            if obj is None or obj.type != "MESH" or obj.session_uid != entry.obj_uid:
                continue
            entry.solver.network = net
            self._update_entry_config(scene, obj, entry, has_colliders=bool(colliders))
            entry.pin_binding.begin_frame(scene, depsgraph)
            active_items.append((entry, obj))

        if not active_items:
            return 0.0

        use_coupled = (
            self._coupled_group is not None
            and s_props.enable_self_collision
            and len(active_items) == len(self._coupled_group.solvers)
            and len(active_items) >= 2
        )

        if use_coupled:
            scene_cfg = active_items[0][0].solver.config
            states = [entry.state for entry, _ in active_items]
            use_body_dat = all(entry.solver.config.enable_joint_body_dat for entry, _ in active_items)
            for s in range(substeps):
                prev_alpha = s * inv_substeps
                alpha = (s + 1) * inv_substeps
                controls = [
                    self._build_substep_control(entry, obj, colliders, depsgraph, alpha, inv_substeps, None)
                    for entry, obj in active_items
                ]
                body_mesh = self.colliders.combined_mesh_substep(prev_alpha, alpha) if use_body_dat else None
                self._coupled_group.step(states, controls, scene_cfg, body_mesh=body_mesh)
        else:
            for entry, obj in active_items:
                for s in range(substeps):
                    prev_alpha = s * inv_substeps
                    alpha = (s + 1) * inv_substeps
                    body_mesh = (
                        self.colliders.combined_mesh_substep(prev_alpha, alpha)
                        if entry.solver.config.enable_joint_body_dat
                        else None
                    )
                    ctrl = self._build_substep_control(
                        entry, obj, colliders, depsgraph, alpha, inv_substeps, body_mesh
                    )
                    entry.solver.step(entry.state, ctrl)

        return self._finalize_frame(scene, [entry.obj_name for entry, _ in active_items], t0)

    @staticmethod
    def _resolve_cache_dir(scene: bpy.types.Scene) -> Path:
        raw = scene.nedo_scene.cache_dir.strip()
        if raw:
            return Path(bpy.path.abspath(raw))
        if bpy.data.filepath:
            return Path(bpy.data.filepath).parent / "nedo_cache"
        return Path(tempfile.gettempdir()) / "nedo_cache"

    def begin_bake(
        self, context: bpy.types.Context, frame_start: int, frame_end: int, mode: str | None = None
    ) -> BakeSession | None:
        if self.is_baking or frame_end < frame_start:
            return None
        scene = context.scene
        bake_ctx = BakeSession(
            mode=mode or scene.nedo_scene.bake_mode,
            frame_start=frame_start,
            frame_end=frame_end,
            orig_frame=scene.frame_current,
            orig_subframe=scene.frame_subframe,
            t0=time.perf_counter(),
        )
        self.is_live_playing = False
        self.is_baking = True
        try:
            self.reset(scene)
            scene.frame_set(frame_start)
            for obj in self._active_sim_objects(scene):
                if obj.data.users > 1:
                    original = obj.data
                    private = original.copy()
                    private.use_fake_user = False
                    bake_ctx.original_shared_meshes.append((obj, original, private))
                    obj.data = private
                # PinBinding reads evaluated targets, including other simulated meshes.
                for name in ("NeDO_Cache", "NeDO_BakedTearMask", "NeDO_BakedCollisionTriangulation"):
                    modifier = obj.modifiers.get(name)
                    if modifier:
                        bake_ctx.suspended.append((modifier, "show_viewport", modifier.show_viewport))
                for name, _, _ in self._baked_shape_keys(obj, include_ambiguous=True):
                    key = obj.data.shape_keys.key_blocks[name]
                    bake_ctx.suspended.append((key, "mute", key.mute))
            bake_ctx.set_playback()
            if not self.initialize(scene, context.evaluated_depsgraph_get()):
                self.finish_bake(context, bake_ctx)
                return None
            self._prepare_bake_targets(scene, bake_ctx)
        except Exception:
            if self.is_baking:
                self.finish_bake(context, bake_ctx, keep_output=False)
            raise
        return bake_ctx

    def _prepare_bake_targets(self, scene: bpy.types.Scene, bake_ctx: BakeSession) -> None:
        member_objs = [obj for obj, _ in self._iter_member_objects(scene)]
        bake_ctx.objects = {obj.name: (obj, obj.data) for obj in member_objs}
        for obj in member_objs:
            clear_torn_faces_on_object(obj)

        if bake_ctx.mode == "POINT_CACHE":
            cache_dir = self._resolve_cache_dir(scene)
            cache_dir.mkdir(parents=True, exist_ok=True)
            bake_ctx.cache_stage = tempfile.TemporaryDirectory(prefix=".nedo-", dir=cache_dir)
            for obj in member_objs:
                safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", obj.name).strip("_") or "nedo_mesh"
                digest = hashlib.sha256(obj.name.encode("utf-8")).hexdigest()[:24]
                pc2_path = cache_dir / f"{safe}-{digest}.pc2"
                staged_path = Path(bake_ctx.cache_stage.name) / f"{len(bake_ctx.writers)}.pc2"
                writer = PC2Writer(staged_path, len(obj.data.vertices), start_frame=float(bake_ctx.frame_start))
                bake_ctx.writers[obj.name] = writer
                writer.open()
                bake_ctx.cache_paths[obj.name] = pc2_path
        else:
            for obj in member_objs:
                if not obj.data.shape_keys:
                    obj.shape_key_add(name="Basis", from_mix=False)
                    bake_ctx.added_shape_bases.add(obj.name)

    def record_baked_frame(self, context: bpy.types.Context, bake_ctx: BakeSession, frame: int) -> None:
        """Write current simulated state for `frame` into the active bake target."""
        for name in bake_ctx.objects:
            obj = bake_ctx.target(name)
            entry = self.entries.get(name)
            if obj is None or entry is None:
                continue
            if bake_ctx.mode == "POINT_CACHE":
                local_z = positions_to_local_z_up(obj, entry.state.positions, entry.model)
                bake_ctx.writers[name].write_frame(local_z)
            else:
                kb = obj.shape_key_add(name=f".nedo_stage_{frame}", from_mix=False)
                bake_ctx.staged_keys.setdefault(name, []).append((kb.name, frame))
                n_v = len(obj.data.vertices)
                coords = np.empty(n_v * 3, dtype=np.float32)
                obj.data.vertices.foreach_get("co", coords)
                kb.data.foreach_set("co", coords)

            active_faces = entry.state.active_faces
            if (
                not isinstance(entry.model, ClothModel)
                or entry.tri_to_poly is None
                or active_faces is None
                or np.all(active_faces)
            ):
                continue
            torn = torn_polygon_mask(
                len(obj.data.polygons), active_faces, entry.tri_to_poly, entry.model.face_perm
            )
            if torn is None:
                continue
            tear_frames = bake_ctx.tear_frames.get(name)
            if tear_frames is None:
                tear_frames = np.full(len(torn), NO_TEAR_FRAME, dtype=np.int32)
                bake_ctx.tear_frames[name] = tear_frames
            tear_frames[torn & (tear_frames == NO_TEAR_FRAME)] = frame
        bake_ctx.frames_baked += 1

    def step_bake_frame(self, context: bpy.types.Context, bake_ctx: BakeSession, frame: int) -> None:
        scene = context.scene
        scene.frame_set(frame)
        if frame > bake_ctx.frame_start:
            bake_ctx.set_playback()
            self.step_frame(context)
        self.record_baked_frame(context, bake_ctx, frame)

    def finish_bake(
        self, context: bpy.types.Context, bake_ctx: BakeSession, restore: bool = True, *, keep_output: bool = True
    ) -> tuple[int, float]:
        scene = context.scene
        published = False
        publish = False
        with ExitStack() as cleanup:
            cleanup.callback(setattr, self, "is_baking", False)
            cleanup.callback(scene.frame_set, bake_ctx.orig_frame, subframe=bake_ctx.orig_subframe)
            if bake_ctx.cache_stage is not None:
                cleanup.callback(bake_ctx.cache_stage.cleanup)
            try:
                try:
                    bake_ctx.set_playback(restore=True)
                    publish = keep_output and bake_ctx.ready_to_publish()
                    with ExitStack() as writers:
                        for writer in bake_ctx.writers.values():
                            writers.callback(writer.close)
                    if publish:
                        for name in bake_ctx.objects:
                            obj = bake_ctx.target(name)
                            if obj is not None:
                                remove_mesh_cache_modifier(obj)
                                remove_baked_tear_mask(obj)
                                entry = self.entries[name]
                                if entry.bake_triangulation and entry.rest_diagonals is not None:
                                    set_collision_triangulation(obj, entry.rest_diagonals)
                                    mark_baked_collision_triangulation(obj)
                                else:
                                    remove_collision_triangulation(obj, baked=True)
                finally:
                    self.reset(scene, restore_meshes=restore)

                if publish and bake_ctx.mode == "POINT_CACHE":
                    for name, pc2_path in bake_ctx.cache_paths.items():
                        obj = bake_ctx.target(name)
                        if obj is not None:
                            bake_ctx.writers[name].path.replace(pc2_path)
                            attach_mesh_cache_modifier(obj, pc2_path, frame_start=bake_ctx.frame_start)

                if publish:
                    for name, tear_frames in bake_ctx.tear_frames.items():
                        obj = bake_ctx.target(name)
                        if obj is not None and obj.type == "MESH" and len(obj.data.polygons) == len(tear_frames):
                            attach_baked_tear_mask(obj, tear_frames)
                    for name in bake_ctx.objects:
                        obj = bake_ctx.target(name)
                        if obj is None:
                            continue
                        self.clear_baked_shape_keys(obj, inserting=bake_ctx.mode == "SHAPE_KEYS")
                        for staged_name, frame in bake_ctx.staged_keys.get(name, []):
                            kb = obj.data.shape_keys.key_blocks[staged_name]
                            kb.name = f"NeDO_F{frame:04d}"
                            if frame > bake_ctx.frame_start:
                                kb.value = 0.0
                                kb.keyframe_insert("value", frame=frame - 1, group="NeDO Bake")
                            kb.value = 1.0
                            kb.keyframe_insert("value", frame=frame, group="NeDO Bake")
                            if frame < bake_ctx.frame_end:
                                kb.value = 0.0
                                kb.keyframe_insert("value", frame=frame + 1, group="NeDO Bake")
                    published = True
            finally:
                if not published:
                    try:
                        self._discard_bake_output(bake_ctx)
                    finally:
                        for obj, original, private in bake_ctx.original_shared_meshes:
                            try:
                                if obj.data == private:
                                    obj.data = original
                            except ReferenceError:
                                # The user can delete a target during a modal bake.
                                pass
                            try:
                                if private.users == 0:
                                    bpy.data.meshes.remove(private)
                            except ReferenceError:
                                pass
        frames = bake_ctx.frames_baked if published or not keep_output else 0
        return frames, (time.perf_counter() - bake_ctx.t0)

    def _discard_bake_output(self, bake_ctx: BakeSession) -> None:
        for name in bake_ctx.objects:
            obj = bake_ctx.target(name)
            if obj is not None and obj.type == "MESH":
                if obj.data.shape_keys is None:
                    continue
                for staged_name, _ in bake_ctx.staged_keys.get(name, []):
                    key = obj.data.shape_keys.key_blocks.get(staged_name)
                    if key is not None:
                        obj.shape_key_remove(key)
                if name in bake_ctx.added_shape_bases and obj.data.shape_keys is not None:
                    if len(obj.data.shape_keys.key_blocks) == 1:
                        obj.shape_key_clear()

    def bake_to_shape_keys(
        self, context: bpy.types.Context, frame_start: int, frame_end: int
    ) -> tuple[int, float]:
        """Bake frames [frame_start..frame_end] into animated Blender Shape Keys."""
        return self.bake_timeline(context, frame_start, frame_end, mode="SHAPE_KEYS")

    def bake_to_point_cache(
        self, context: bpy.types.Context, frame_start: int, frame_end: int
    ) -> tuple[int, float]:
        """Bake frames [frame_start..frame_end] into .pc2 Point Cache + MESH_CACHE modifiers."""
        return self.bake_timeline(context, frame_start, frame_end, mode="POINT_CACHE")

    def bake_timeline(
        self, context: bpy.types.Context, frame_start: int, frame_end: int, mode: str | None = None
    ) -> tuple[int, float]:
        bake_ctx = self.begin_bake(context, frame_start, frame_end, mode=mode)
        if bake_ctx is None:
            return 0, 0.0
        try:
            for f in range(frame_start, frame_end + 1):
                self.step_bake_frame(context, bake_ctx, f)
        except Exception:
            self.finish_bake(context, bake_ctx, keep_output=False)
            raise
        return self.finish_bake(context, bake_ctx, restore=True)


_SESSION = SimulationSession()


def get_session() -> SimulationSession:
    return _SESSION

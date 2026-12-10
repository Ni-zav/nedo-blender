"""Operators for 1-click setup, live viewport playback, baking, demo scenes, and native build."""
from __future__ import annotations

import bpy
from bpy.props import EnumProperty

from .bridge import get_session
from .bridge.blender_mesh import remove_baked_tear_mask, remove_collision_triangulation
from .bridge.point_cache import remove_mesh_cache_modifier
from .core.native_bridge import compile_native_library, get_native_backend


def _tag_view3d_redraw(ctx) -> None:
    wm = getattr(ctx, "window_manager", None)
    if wm is None:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _live_timer_callback():
    session = get_session()
    if not session.is_live_playing:
        return None
    ctx = bpy.context
    if ctx is None or ctx.scene is None:
        session.is_live_playing = False
        session.cancel_async(wait=False)
        return None
    try:
        status, ms = session.poll_frame_async(ctx)
        if status in ("RUNNING", "SUBSTEP_DONE"):
            _tag_view3d_redraw(ctx)
            return 0.016
        if status == "FRAME_DONE":
            _tag_view3d_redraw(ctx)
            fps = max(float(ctx.scene.render.fps), 1.0)
            remaining = max((1.0 / fps) - (ms / 1000.0), 0.008)
            if remaining <= 0.012:
                if not session.begin_frame_async(ctx):
                    session.is_live_playing = False
                    return None
                return 0.016
            return remaining
        if status == "IDLE":
            if not session.begin_frame_async(ctx):
                session.is_live_playing = False
                return None
            return 0.016
        # CANCELLED
        session.is_live_playing = False
        return None
    except Exception as exc:
        print(f"[NeDO] Live step error: {exc}")
        session.is_live_playing = False
        session.cancel_async(wait=False)
        return None


class NEDO_OT_set_role(bpy.types.Operator):
    bl_idname = "nedo.set_role"
    bl_label = "Set NeDO Role"
    bl_description = "Assign the selected mesh object(s) a NeDO simulation role"
    bl_options = {"REGISTER", "UNDO"}

    role: EnumProperty(
        items=[
            ("NONE", "Remove", ""),
            ("CLOTH", "Cloth", ""),
            ("SOFTBODY", "Soft Body", ""),
            ("COLLIDER", "Collider", ""),
        ],
        default="CLOTH",
    )

    def execute(self, context):
        meshes = [o for o in context.selected_objects if o.type == "MESH"]
        if not meshes and context.active_object and context.active_object.type == "MESH":
            meshes = [context.active_object]
        if not meshes:
            self.report({"WARNING"}, "Select at least one Mesh object first")
            return {"CANCELLED"}

        for obj in meshes:
            obj.nedo_obj.role = self.role
            if self.role == "CLOTH":
                obj.nedo_obj.cloth_preset = obj.nedo_obj.cloth_preset
            elif self.role == "SOFTBODY":
                obj.nedo_obj.softbody_preset = obj.nedo_obj.softbody_preset

        get_session().reset(context.scene, restore_meshes=False)
        self.report({"INFO"}, f"Set {len(meshes)} object(s) to NeDO {self.role.title()}")
        return {"FINISHED"}


class NEDO_OT_play_live(bpy.types.Operator):
    bl_idname = "nedo.play_live"
    bl_label = "Play Live"
    bl_description = "Toggle real-time interactive NeDO simulation directly in the viewport"

    def execute(self, context):
        session = get_session()
        if session.is_baking:
            self.report({"WARNING"}, "A NeDO bake is in progress")
            return {"CANCELLED"}
        if session.is_live_playing:
            session.is_live_playing = False
            session.cancel_async(wait=False)
            self.report({"INFO"}, "NeDO live simulation paused")
            return {"FINISHED"}

        if session.is_async_busy:
            session.cancel_async(wait=True)
        if not session.entries:
            count = session.initialize(context.scene)
            if count == 0:
                self.report({"WARNING"}, "No NeDO Cloth or Soft Body objects in scene")
                return {"CANCELLED"}

        session.is_live_playing = True
        if not bpy.app.timers.is_registered(_live_timer_callback):
            bpy.app.timers.register(_live_timer_callback, first_interval=0.005)
        self.report({"INFO"}, f"NeDO live simulation started ({session.last_backend})")
        return {"FINISHED"}


class NEDO_OT_step_once(bpy.types.Operator):
    bl_idname = "nedo.step_once"
    bl_label = "Step 1 Frame"
    bl_description = "Advance the NeDO simulation by one frame"

    def execute(self, context):
        session = get_session()
        if session.is_baking:
            self.report({"WARNING"}, "A NeDO bake is in progress")
            return {"CANCELLED"}
        ms = session.step_frame(context)
        if not session.entries:
            self.report({"WARNING"}, "No NeDO Cloth or Soft Body objects in scene")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Stepped NeDO ({ms:.1f} ms)")
        return {"FINISHED"}


class NEDO_OT_reset_sim(bpy.types.Operator):
    bl_idname = "nedo.reset_sim"
    bl_label = "Reset"
    bl_description = "Stop live simulation and restore all meshes to their rest pose"

    def execute(self, context):
        session = get_session()
        if session.is_baking:
            self.report({"WARNING"}, "A NeDO bake is in progress")
            return {"CANCELLED"}
        session.is_live_playing = False
        session.reset(context.scene, restore_meshes=True)
        self.report({"INFO"}, "NeDO simulation reset to rest pose")
        return {"FINISHED"}


class NEDO_OT_bake_timeline(bpy.types.Operator):
    bl_idname = "nedo.bake_timeline"
    bl_label = "Bake Timeline"
    bl_description = "Bake the NeDO simulation across the frame range into Point Cache (.pc2) or Shape Keys (ESC to cancel)"

    _timer = None
    _bake_ctx = None
    _cur_frame: int = 0
    _total_frames: int = 1
    _frame_started: bool = False

    def _cleanup_modal(self, context):
        wm = context.window_manager
        if self._timer is not None:
            wm.event_timer_remove(self._timer)
            self._timer = None
        wm.progress_end()

    def invoke(self, context, event):
        if context.window is None:
            return self.execute(context)
        session = get_session()
        if session.is_baking:
            self.report({"WARNING"}, "A NeDO bake is already in progress")
            return {"CANCELLED"}
        s = context.scene.nedo_scene
        f_start = min(s.bake_start, s.bake_end)
        f_end = max(s.bake_start, s.bake_end)
        self._bake_ctx = session.begin_bake(context, f_start, f_end)
        if self._bake_ctx is None:
            self.report({"WARNING"}, "No NeDO Cloth or Soft Body objects to bake")
            return {"CANCELLED"}
        self._cur_frame = f_start
        self._total_frames = max(1, f_end - f_start + 1)
        self._frame_started = False
        wm = context.window_manager
        wm.progress_begin(0, self._total_frames)
        self._timer = wm.event_timer_add(0.016, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        session = get_session()
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self._cleanup_modal(context)
            session.cancel_async(wait=True)
            frames, secs = session.finish_bake(context, self._bake_ctx, restore=True)
            self._bake_ctx = None
            self._frame_started = False
            self.report({"WARNING"}, f"Bake cancelled after {frames} frame(s) ({secs:.2f}s)")
            return {"CANCELLED"}

        if event.type == "TIMER":
            ctx = self._bake_ctx
            if ctx is None:
                self._cleanup_modal(context)
                return {"CANCELLED"}
            if self._cur_frame <= ctx.frame_end:
                try:
                    if self._cur_frame == ctx.frame_start:
                        context.scene.frame_set(self._cur_frame)
                        session.record_baked_frame(context, ctx, self._cur_frame)
                        context.window_manager.progress_update(1)
                        self._cur_frame += 1
                        self._frame_started = False
                        return {"RUNNING_MODAL"}

                    if not self._frame_started:
                        context.scene.frame_set(self._cur_frame)
                        if not session.begin_frame_async(context):
                            self._cleanup_modal(context)
                            session.finish_bake(context, ctx, keep_output=False)
                            self._bake_ctx = None
                            self.report({"ERROR"}, f"Bake stopped: no active simulation objects at frame {self._cur_frame}")
                            return {"CANCELLED"}
                        self._frame_started = True
                        return {"RUNNING_MODAL"}

                    status, _ = session.poll_frame_async(context)
                    if status == "FRAME_DONE":
                        session.record_baked_frame(context, ctx, self._cur_frame)
                        done = self._cur_frame - ctx.frame_start + 1
                        context.window_manager.progress_update(done)
                        self._cur_frame += 1
                        self._frame_started = False
                    elif status == "CANCELLED":
                        self._cleanup_modal(context)
                        frames, secs = session.finish_bake(context, ctx, restore=True)
                        self._bake_ctx = None
                        self._frame_started = False
                        self.report({"WARNING"}, f"Bake cancelled after {frames} frame(s) ({secs:.2f}s)")
                        return {"CANCELLED"}
                    return {"RUNNING_MODAL"}
                except Exception as exc:
                    self._cleanup_modal(context)
                    session.cancel_async(wait=True)
                    session.finish_bake(context, ctx, keep_output=False)
                    self._bake_ctx = None
                    self._frame_started = False
                    self.report({"ERROR"}, f"Bake failed at frame {self._cur_frame}: {exc}")
                    return {"CANCELLED"}

            self._cleanup_modal(context)
            frames, secs = session.finish_bake(context, ctx, restore=True)
            self._bake_ctx = None
            self._frame_started = False
            self.report(
                {"INFO"},
                f"Baked {frames} frames ({ctx.mode.replace('_', ' ').title()}) in {secs:.2f}s "
                f"({frames / max(secs, 1e-4):.1f} fps)",
            )
            return {"FINISHED"}

        return {"PASS_THROUGH"}

    def execute(self, context):
        session = get_session()
        if session.is_baking:
            self.report({"WARNING"}, "A NeDO bake is already in progress")
            return {"CANCELLED"}
        s = context.scene.nedo_scene
        f_start = min(s.bake_start, s.bake_end)
        f_end = max(s.bake_start, s.bake_end)
        frames, secs = session.bake_timeline(context, f_start, f_end)
        if frames == 0:
            self.report({"WARNING"}, "No NeDO Cloth or Soft Body objects to bake")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Baked {frames} frames in {secs:.2f}s ({frames / max(secs, 1e-4):.1f} fps)")
        return {"FINISHED"}


class NEDO_OT_clear_bake(bpy.types.Operator):
    bl_idname = "nedo.clear_bake"
    bl_label = "Clear Bake"
    bl_description = "Remove baked NeDO Point Cache modifiers, Shape Keys, and tear masks"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if get_session().is_baking:
            self.report({"WARNING"}, "A NeDO bake is in progress")
            return {"CANCELLED"}
        removed = 0
        for obj in context.scene.objects:
            if obj.type != "MESH":
                continue
            if remove_mesh_cache_modifier(obj):
                removed += 1
            if remove_baked_tear_mask(obj):
                removed += 1
            if remove_collision_triangulation(obj, baked=True):
                removed += 1
            if obj.data.shape_keys:
                for kb in list(obj.data.shape_keys.key_blocks):
                    if kb.name.startswith("NeDO_F"):
                        obj.shape_key_remove(kb)
                        removed += 1
        self.report({"INFO"}, f"Cleared {removed} baked NeDO item(s)")
        return {"FINISHED"}


class NEDO_OT_create_demo(bpy.types.Operator):
    bl_idname = "nedo.create_demo"
    bl_label = "Create Demo Scene"
    bl_description = "Create a ready-to-play NeDO physics demo scene in one click"
    bl_options = {"REGISTER", "UNDO"}

    demo_type: EnumProperty(
        name="Demo",
        items=[
            ("CLOTH_SPHERE", "Cloth Drop on Sphere", "Subdivided cloth draping over a smooth sphere"),
            ("MULTI_LAYER", "Multi-Layer Cloth", "Two stacked cloth sheets draping over a sphere"),
            ("SQUISHY_BALL", "Squishy Soft Body", "Volumetric Neo-Hookean soft body dropping onto a floor"),
        ],
        default="CLOTH_SPHERE",
    )

    def execute(self, context):
        session = get_session()
        session.is_live_playing = False
        session.reset(context.scene, restore_meshes=False)

        if self.demo_type in ("CLOTH_SPHERE", "MULTI_LAYER"):
            # Collider sphere
            bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=0.35, location=(0.0, 0.0, 0.35))
            sphere = context.active_object
            sphere.name = "NeDO_Collider_Sphere"
            bpy.ops.object.shade_smooth()
            sphere.nedo_obj.role = "COLLIDER"

            # Floor plane
            bpy.ops.mesh.primitive_plane_add(size=3.0, location=(0.0, 0.0, 0.0))
            floor = context.active_object
            floor.name = "NeDO_Collider_Floor"
            floor.nedo_obj.role = "COLLIDER"

            # Cloth sheet(s)
            layers = 2 if self.demo_type == "MULTI_LAYER" else 1
            for i in range(layers):
                bpy.ops.mesh.primitive_grid_add(
                    x_subdivisions=28, y_subdivisions=28, size=1.1,
                    location=(0.0, 0.0, 0.85 + i * 0.04),
                )
                cloth = context.active_object
                cloth.name = f"NeDO_Cloth_{i + 1}"
                bpy.ops.object.shade_smooth()
                sub_mod = cloth.modifiers.new(name="NeDO_Smooth", type="SUBSURF")
                sub_mod.levels = 2
                sub_mod.render_levels = 2
                cloth.nedo_obj.role = "CLOTH"
                cloth.nedo_obj.cloth_preset = "SILK" if i == 1 else "COTTON"

            context.scene.nedo_scene.enable_self_collision = (layers > 1)
            context.scene.nedo_scene.iterations = 6
            context.scene.nedo_scene.substeps = 4

        elif self.demo_type == "SQUISHY_BALL":
            bpy.ops.mesh.primitive_plane_add(size=3.0, location=(0.0, 0.0, 0.0))
            floor = context.active_object
            floor.name = "NeDO_Collider_Floor"
            floor.nedo_obj.role = "COLLIDER"

            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=0.25, location=(0.0, 0.0, 0.85))
            ball = context.active_object
            ball.name = "NeDO_Squishy_Ball"
            bpy.ops.object.shade_smooth()
            ball.nedo_obj.role = "SOFTBODY"
            ball.nedo_obj.softbody_preset = "RUBBER"
            ball.nedo_obj.tet_resolution = 4

            context.scene.nedo_scene.enable_self_collision = False
            context.scene.nedo_scene.iterations = 10
            context.scene.nedo_scene.substeps = 4

        self.report({"INFO"}, f"Created NeDO demo: {self.demo_type}. Click 'Play Live' or 'Bake'!")
        return {"FINISHED"}


class NEDO_OT_build_native(bpy.types.Operator):
    bl_idname = "nedo.build_native"
    bl_label = "Compile Native Accelerator"
    bl_description = "Compile the C99 / Apple Accelerate native kernel for 3-10x faster simulation"

    def execute(self, context):
        ok, msg = compile_native_library()
        if ok:
            backend = get_native_backend(force_reload=True)
            get_session().reset(context.scene, restore_meshes=False)
            self.report({"INFO"}, f"Success: {msg} ({backend.name if backend else 'loaded'})")
            return {"FINISHED"}
        self.report({"WARNING"}, msg)
        return {"CANCELLED"}


CLASSES = (
    NEDO_OT_set_role,
    NEDO_OT_play_live,
    NEDO_OT_step_once,
    NEDO_OT_reset_sim,
    NEDO_OT_bake_timeline,
    NEDO_OT_clear_bake,
    NEDO_OT_create_demo,
    NEDO_OT_build_native,
)

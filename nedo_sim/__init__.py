"""NeDO Neural Physics — Fast Neural Deformable Optimizer Addon for Blender 4.2–5.2+ LTS."""
from __future__ import annotations

bl_info = {
    "name": "NeDO Neural Physics",
    "author": "NeDO Blender Integration (based on Zhou et al. / NVIDIA & DUT)",
    "version": (1, 5, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar (N) > NeDO",
    "description": "Fast, penetration-free neural cloth & volumetric soft-body simulator (113K-param NeDO)",
    "category": "Physics",
}

try:
    import bpy
    from bpy.app.handlers import persistent
    from bpy.props import PointerProperty
    _HAS_BPY = True
except ImportError:
    _HAS_BPY = False

if _HAS_BPY:
    from . import operators, properties, ui
    from .bridge import get_session
    from .core.native_bridge import get_active_backend_status, get_native_load_error

    class NedoAddonPreferences(bpy.types.AddonPreferences):
        bl_idname = __package__

        def draw(self, context):
            layout = self.layout
            label, is_native, warn = get_active_backend_status()
            box = layout.box()
            box.label(text="NeDO Compute Accelerator", icon="PREFERENCES")
            if is_native:
                box.label(text=f"Active Native Kernel: {label}", icon="CHECKMARK")
            else:
                box.label(text=f"Fallback Backend: {label}", icon="ERROR" if warn else "INFO")
                err = get_native_load_error()
                if err:
                    box.label(text=err, icon="INFO")
                if warn:
                    box.label(text="Install GitHub Release ZIP (nedo_sim-*.zip) or compile native C99 below.", icon="INFO")
            box.operator("nedo.build_native", text="Compile / Rebuild Native C99 Accelerator", icon="PLAY")

    @persistent
    def _on_load_pre(_dummy):
        session = get_session()
        session.is_live_playing = False
        session.cancel_async(wait=True)
        session.entries.clear()
        session.colliders.reset()

    def _on_frame_change_post(scene: bpy.types.Scene, depsgraph=None):
        if not hasattr(scene, "nedo_scene") or not scene.nedo_scene.sync_timeline:
            return
        session = get_session()
        if session.is_live_playing:
            return
        if scene.frame_current <= scene.frame_start:
            session.reset(scene, restore_meshes=True)
            return
        ctx = bpy.context
        if ctx is not None:
            session.step_frame(ctx)

    _ALL_CLASSES = (
        *properties.CLASSES,
        *operators.CLASSES,
        *ui.CLASSES,
        NedoAddonPreferences,
    )

    def register():
        for cls in _ALL_CLASSES:
            bpy.utils.register_class(cls)
        bpy.types.Object.nedo_obj = PointerProperty(type=properties.NedoObjectProperties)
        bpy.types.Scene.nedo_scene = PointerProperty(type=properties.NedoSceneProperties)
        if _on_frame_change_post not in bpy.app.handlers.frame_change_post:
            bpy.app.handlers.frame_change_post.append(_on_frame_change_post)
        if _on_load_pre not in bpy.app.handlers.load_pre:
            bpy.app.handlers.load_pre.append(_on_load_pre)

    def unregister():
        session = get_session()
        session.is_live_playing = False
        session.shutdown_executor()
        if _on_load_pre in bpy.app.handlers.load_pre:
            bpy.app.handlers.load_pre.remove(_on_load_pre)
        if _on_frame_change_post in bpy.app.handlers.frame_change_post:
            bpy.app.handlers.frame_change_post.remove(_on_frame_change_post)
        del bpy.types.Scene.nedo_scene
        del bpy.types.Object.nedo_obj
        for cls in reversed(_ALL_CLASSES):
            bpy.utils.unregister_class(cls)

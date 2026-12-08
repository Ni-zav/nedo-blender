"""NeDO Neural Physics — Fast Neural Deformable Optimizer Addon for Blender 4.2–5.2+ LTS."""
from __future__ import annotations

bl_info = {
    "name": "NeDO Neural Physics",
    "author": "NeDO Blender Integration (based on Zhou et al. / NVIDIA & DUT)",
    "version": (1, 3, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar (N) > NeDO",
    "description": "Fast, penetration-free neural cloth & volumetric soft-body simulator (113K-param NeDO)",
    "category": "Physics",
}

try:
    import bpy
    from bpy.props import PointerProperty
    _HAS_BPY = True
except ImportError:
    _HAS_BPY = False

if _HAS_BPY:
    from . import operators, properties, ui
    from .bridge import get_session
    from .core.native_bridge import get_native_backend

    class NedoAddonPreferences(bpy.types.AddonPreferences):
        bl_idname = __package__

        def draw(self, context):
            layout = self.layout
            native = get_native_backend()
            box = layout.box()
            box.label(text="NeDO Compute Accelerator", icon="PREFERENCES")
            if native is not None:
                box.label(text=f"Active Native Kernel: {native.name}", icon="CHECKMARK")
            else:
                box.label(text="Running Pure NumPy fallback (no native library built yet).", icon="INFO")
            box.operator("nedo.build_native", text="Compile / Rebuild Native C99 Accelerator", icon="PLAY")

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

    def unregister():
        session = get_session()
        session.is_live_playing = False
        if _on_frame_change_post in bpy.app.handlers.frame_change_post:
            bpy.app.handlers.frame_change_post.remove(_on_frame_change_post)
        del bpy.types.Scene.nedo_scene
        del bpy.types.Object.nedo_obj
        for cls in reversed(_ALL_CLASSES):
            bpy.utils.unregister_class(cls)

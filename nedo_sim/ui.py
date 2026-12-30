"""Clean, Easy-First N-Panel UI with full complexity tucked neatly inside 'Advanced'."""
from __future__ import annotations

import bpy

from .bridge import get_session
from .core.native_bridge import (
    get_active_backend_status,
    get_native_backend,
    get_native_load_error,
    numpy_has_blas,
)


class VIEW3D_PT_nedo_main(bpy.types.Panel):
    bl_label = "NeDO Neural Physics"
    bl_idname = "VIEW3D_PT_nedo_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "NeDO"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        s_props = scene.nedo_scene
        obj = context.active_object
        session = get_session()
        session_active = session.has_active_scene(scene)

        # =====================================================================
        # EASY MODE: 1-Click Role Setup
        # =====================================================================
        box = layout.box()
        row = box.row(align=True)
        row.label(text="Selected Object", icon="OBJECT_DATA")
        if obj and obj.type == "MESH" and obj.nedo_obj.role != "NONE":
            op = row.operator("nedo.set_role", text="", icon="X")
            op.role = "NONE"

        if obj and obj.type == "MESH":
            o_props = obj.nedo_obj
            row = box.row(align=True)
            for role_id, label, icon in (
                ("CLOTH", "Cloth", "MOD_CLOTH"),
                ("SOFTBODY", "Soft Body", "MOD_SOFT"),
                ("COLLIDER", "Collider", "MOD_PHYSICS"),
            ):
                op = row.operator(
                    "nedo.set_role",
                    text=label,
                    icon=icon,
                    depress=(o_props.role == role_id),
                )
                op.role = role_id

            # Easy preset & pin group selector
            if o_props.role == "CLOTH":
                box.prop(o_props, "cloth_preset", text="Preset")
                box.prop(o_props, "fabric_gsm")
                shell = next((m for m in obj.modifiers if m.type == "SOLIDIFY"), None)
                if shell:
                    box.prop(shell, "thickness", text="Visual thickness")
                if sum(o.type == "MESH" and o.nedo_obj.role == "CLOTH" for o in context.scene.objects) > 1:
                    box.prop(s_props, "enable_self_collision", text="Collide cloth layers")
                box.prop_search(o_props, "pin_group", obj, "vertex_groups", text="Pin Group")
            elif o_props.role == "SOFTBODY":
                box.prop(o_props, "softbody_preset", text="Preset")
                box.prop_search(o_props, "pin_group", obj, "vertex_groups", text="Pin Group")
        else:
            box.label(text="Select a Mesh to assign Cloth / Soft Body / Collider", icon="INFO")

        # =====================================================================
        # EASY MODE: Simulation Controls
        # =====================================================================
        sim_box = layout.box()
        sim_box.prop(s_props, "quality_preset", text="Quality")
        row = sim_box.row(align=True)
        row.scale_y = 1.35
        if session.is_live_playing:
            row.operator("nedo.play_live", text="Stop Live", icon="PAUSE", depress=True)
        else:
            row.operator("nedo.play_live", text="Play Live", icon="PLAY")
        row.operator("nedo.step_once", text="", icon="FRAME_NEXT")
        row.operator("nedo.reset_sim", text="", icon="LOOP_BACK")

        # Bake row
        sim_box.prop(s_props, "bake_mode", text="Bake")
        row = sim_box.row(align=True)
        row.prop(s_props, "bake_start", text="Start")
        row.prop(s_props, "bake_end", text="End")
        row = sim_box.row(align=True)
        row.operator("nedo.bake_timeline", text="Bake Timeline", icon="REC")
        row.operator("nedo.clear_bake", text="", icon="TRASH")

        # Quick Demo Scene buttons
        demo_row = layout.row(align=True)
        demo_row.label(text="Demo:", icon="SHADERFX")
        op1 = demo_row.operator("nedo.create_demo", text="Cloth")
        op1.demo_type = "CLOTH_SPHERE"
        op2 = demo_row.operator("nedo.create_demo", text="2-Layer")
        op2.demo_type = "MULTI_LAYER"
        op3 = demo_row.operator("nedo.create_demo", text="Soft Body")
        op3.demo_type = "SQUISHY_BALL"

        active_label, is_native, _warn = get_active_backend_status(use_native=(s_props.backend != "NUMPY"))

        # Status pill & missing-BLAS safeguard
        if session_active and session.is_async_busy:
            layout.label(
                text=f"Simulating ({session.async_status or 'working'})...",
                icon="SORTTIME",
            )
        elif session_active and session.last_frame_ms > 0.0:
            fps_eff = 1000.0 / max(session.last_frame_ms, 1e-3)
            layout.label(
                text=f"{session.last_frame_ms:.1f} ms/frame ({fps_eff:.0f} fps) · {session.last_backend}",
                icon="TIME",
            )
        if s_props.backend == "AUTO" and not is_native and not numpy_has_blas():
            warn_box = layout.box()
            warn_box.label(text="Blender NumPy has no BLAS", icon="INFO")
            warn_box.label(text="Use a native ZIP if available for your platform")
            warn_box.label(text="Otherwise, use the -numpy.zip build")
        if session_active and session.last_frame_ms > 1500.0:
            layout.label(text="Tip: Use Bake Timeline (.pc2) for heavy scenes", icon="INFO")

        # =====================================================================
        # ADVANCED SECTION (Hidden / Collapsed by Default!)
        # =====================================================================
        layout.separator()
        adv_row = layout.row()
        adv_icon = "TRIA_DOWN" if s_props.show_advanced else "TRIA_RIGHT"
        adv_row.prop(s_props, "show_advanced", text="Advanced", icon=adv_icon, emboss=False)

        if not s_props.show_advanced:
            return

        # 1. Material & Elasticity
        if obj and obj.type == "MESH" and obj.nedo_obj.role in ("CLOTH", "SOFTBODY"):
            o_props = obj.nedo_obj
            m_box = layout.box()
            m_box.prop(
                s_props, "adv_material",
                icon="TRIA_DOWN" if s_props.adv_material else "TRIA_RIGHT",
                emboss=False,
            )
            if s_props.adv_material:
                col = m_box.column(align=True)
                if o_props.role == "CLOTH":
                    col.prop(o_props, "density")
                    col.prop(o_props, "tri_ke")
                    col.prop(o_props, "tri_ka")
                    col.prop(o_props, "edge_ke")
                    col.prop(o_props, "preserve_rest_angles")
                    col.separator()
                    col.prop(o_props, "friction")
                    col.prop(o_props, "cloth_friction")
                else:
                    col.prop(o_props, "tet_resolution")
                    col.prop(o_props, "tet_density")
                    col.prop(o_props, "young_modulus")
                    col.prop(o_props, "poisson_ratio")
                    col.prop(o_props, "friction")
                col.separator()
                col.prop(o_props, "pin_target_object")
                col.prop(o_props, "pin_mode")
                if o_props.pin_mode == "ATTACH":
                    col.prop(o_props, "attachment_stiffness")
                col.separator()
                col.prop_search(o_props, "stiffness_group", obj, "vertex_groups")
                col.prop_search(o_props, "density_group", obj, "vertex_groups")
                if o_props.role == "CLOTH":
                    col.prop_search(o_props, "bending_group", obj, "vertex_groups")
                if o_props.stiffness_group or o_props.density_group or o_props.bending_group:
                    col.prop(o_props, "weight_min_scale")

        # 2. Physics & Wind
        p_box = layout.box()
        p_box.prop(
            s_props, "adv_physics",
            icon="TRIA_DOWN" if s_props.adv_physics else "TRIA_RIGHT",
            emboss=False,
        )
        if s_props.adv_physics:
            col = p_box.column(align=True)
            col.prop(s_props, "sync_timeline")
            col.prop(s_props, "substeps")
            col.prop(s_props, "gravity")
            col.prop(s_props, "damping_rate")
            col.separator()
            col.prop(s_props, "wind_strength")
            if s_props.wind_strength > 0.0:
                col.prop(s_props, "wind_dir", text="")

        # 3. Collision & DAT
        c_box = layout.box()
        c_box.prop(
            s_props, "adv_collision",
            icon="TRIA_DOWN" if s_props.adv_collision else "TRIA_RIGHT",
            emboss=False,
        )
        if s_props.adv_collision:
            col = c_box.column(align=True)
            col.prop(s_props, "body_contact_radius")
            col.prop(s_props, "body_contact_stiffness")
            col.separator()
            col.prop(s_props, "enable_self_collision")
            self_contact = col.column(align=True)
            self_contact.enabled = s_props.enable_self_collision
            self_contact.prop(s_props, "cloth_contact_radius")
            self_contact.prop(s_props, "cloth_contact_stiffness")
            col.separator()
            col.prop(s_props, "enable_dat")
            joint_contact = col.row(align=True)
            joint_contact.enabled = s_props.enable_dat
            joint_contact.prop(s_props, "enable_joint_body_dat")
            sub = col.column(align=True)
            sub.enabled = s_props.enable_self_collision or (
                s_props.enable_dat and s_props.enable_joint_body_dat
            )
            sub.prop(s_props, "query_radius")
            sub.prop(s_props, "dat_gamma")
            sub.prop(s_props, "filter_rings")
            sub.prop(s_props, "reuse_contacts")
            col.separator()
            col.prop(s_props, "friction_eps")
            if s_props.bake_mode == "POINT_CACHE":
                col.prop(s_props, "cache_dir")

        # 4. Stitching, Plasticity & Tearing
        if obj and obj.type == "MESH" and obj.nedo_obj.role in ("CLOTH", "SOFTBODY"):
            o_props = obj.nedo_obj
            pl_box = layout.box()
            pl_box.prop(
                s_props, "adv_plasticity",
                icon="TRIA_DOWN" if s_props.adv_plasticity else "TRIA_RIGHT",
                emboss=False,
            )
            if s_props.adv_plasticity:
                col = pl_box.column(align=True)
                if o_props.role == "CLOTH":
                    col.prop(o_props, "stitch_stiffness")
                    col.separator()
                    col.prop(o_props, "enable_tearing")
                    if o_props.enable_tearing:
                        col.prop(o_props, "tear_threshold")
                    col.separator()
                col.prop(o_props, "enable_plasticity")
                if o_props.enable_plasticity:
                    col.prop(o_props, "plastic_yield")
                    col.prop(o_props, "plastic_rate")

        # 5. Neural Solver & Engine
        n_box = layout.box()
        n_box.prop(
            s_props, "adv_solver",
            icon="TRIA_DOWN" if s_props.adv_solver else "TRIA_RIGHT",
            emboss=False,
        )
        if s_props.adv_solver:
            col = n_box.column(align=True)
            col.prop(s_props, "iterations")
            col.prop(s_props, "initialization")
            col.prop(s_props, "scale_scope")
            col.prop(s_props, "gradient_clip")
            col.prop(s_props, "backend")
            model = col.row()
            model.enabled = not s_props.weights_path.strip()
            model.prop(s_props, "checkpoint")
            col.prop(s_props, "weights_path")
            for warning in dict.fromkeys(e.solver.device_warning for e in session.entries.values()):
                if warning:
                    col.label(text=warning, icon="ERROR")
            native = get_native_backend()
            if native is None:
                col.label(text="Native accelerator unavailable", icon="INFO")
            else:
                col.label(text=f"Native: {native.name}", icon="CHECKMARK")

        # 6. Diagnostics
        d_box = layout.box()
        d_box.prop(
            s_props, "adv_diagnostics",
            icon="TRIA_DOWN" if s_props.adv_diagnostics else "TRIA_RIGHT",
            emboss=False,
        )
        if s_props.adv_diagnostics:
            col = d_box.column(align=True)
            engine_label = session.last_backend if session_active else active_label
            col.label(text=f"Engine: {engine_label}")
            if session_active:
                col.label(text=f"Session: Active ({len(session.entries)} obj)")
            else:
                configured_count = sum(
                    1 for o in scene.objects
                    if o.type == "MESH" and o.nedo_obj.role in ("CLOTH", "SOFTBODY")
                )
                col.label(text=f"Session: Ready ({configured_count} assigned — click Play Live)")
            if s_props.backend == "AUTO" and not is_native:
                err = get_native_load_error()
                if err:
                    col.label(text=f"Load info: {err}")
            if not session_active:
                return
            for name, entry in session.entries.items():
                n_v = len(entry.model.rest)
                n_e = len(entry.model.tets) if entry.model.is_volumetric else len(entry.model.faces)
                kind = "tets" if entry.model.is_volumetric else "tris"
                col.label(
                    text=f"• {name}: {n_v}v / {n_e} {kind} | stretch {entry.state.max_edge_ratio:.2f}x"
                )


CLASSES = (
    VIEW3D_PT_nedo_main,
)

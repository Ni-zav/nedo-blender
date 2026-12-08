"""Blender-to-NeDO bridge: mesh extraction, BVH colliders, tetrahedralizer, and live session."""
from .point_cache import PC2Writer, read_pc2

try:
    import bpy as _bpy  # noqa: F401
    _HAS_BPY = True
except ImportError:
    _HAS_BPY = False

if _HAS_BPY:
    from .blender_mesh import (
        blender_to_nedo,
        nedo_to_blender,
        extract_cloth_from_object,
        extract_merged_cloth_from_objects,
        extract_softbody_from_object,
        apply_positions_to_object,
        ColliderManager,
    )
    from .session import SimulationSession, get_session

    __all__ = [
        "PC2Writer",
        "read_pc2",
        "blender_to_nedo",
        "nedo_to_blender",
        "extract_cloth_from_object",
        "extract_softbody_from_object",
        "apply_positions_to_object",
        "ColliderManager",
        "SimulationSession",
        "get_session",
    ]
else:
    __all__ = ["PC2Writer", "read_pc2"]

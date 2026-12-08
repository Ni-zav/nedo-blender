"""Core NeDO (Neural Deformable Optimizer) simulation engine.

Zero-dependency (NumPy-only) implementation of the 113K-parameter NeDO neural solver,
with optional native C99/Accelerate acceleration for real-time viewport performance.
"""
from .weights import default_weights_path, load_weights
from .network import LearnedOptimizer, MeshGraph, History
from .geometry import ClothModel, TetModel, build_cloth_model, build_tet_model
from .solver import CoupledSolverGroup, NedoSolver, SimConfig, SimState, SimControl

__all__ = [
    "default_weights_path",
    "load_weights",
    "LearnedOptimizer",
    "MeshGraph",
    "History",
    "ClothModel",
    "TetModel",
    "build_cloth_model",
    "build_tet_model",
    "CoupledSolverGroup",
    "NedoSolver",
    "SimConfig",
    "SimState",
    "SimControl",
]

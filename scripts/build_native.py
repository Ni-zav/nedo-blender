#!/usr/bin/env python3
"""Build the optional native C99 / Apple Accelerate shared library for NeDO Blender Addon."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nedo_sim.core.native_bridge import compile_native_library, get_native_backend

ok, msg = compile_native_library()
print(msg)
if not ok:
    sys.exit(1)
backend = get_native_backend(force_reload=True)
print("Loaded backend:", backend.name if backend else "FAILED")

"""Build the stable-ABI NeDO accelerator wheel outside Blender."""
import sys
import tomllib
from pathlib import Path

from setuptools import Extension, setup


ROOT = Path(__file__).resolve().parent
NATIVE = "nedo_sim/core/native"
version = tomllib.loads((ROOT / "nedo_sim/blender_manifest.toml").read_text())["version"]
if sys.platform == "darwin":
    compile_args = ["-O3", "-ffast-math", "-fblocks", "-fobjc-arc"]
    link_args = ["-framework", "Accelerate", "-framework", "Metal",
                 "-framework", "MetalPerformanceShaders", "-framework", "Foundation"]
elif sys.platform == "win32":
    compile_args = ["/O2", "/std:c11"]
    link_args = []
else:
    compile_args = ["-O3", "-ffast-math", "-pthread"]
    link_args = ["-pthread", "-lm"]

setup(
    version=version,
    ext_modules=[
        Extension(
            "_nedo_blender_native",
            sources=["packaging/native/metal.m" if sys.platform == "darwin" else "packaging/native/module.c"],
            include_dirs=[NATIVE],
            depends=[f"{NATIVE}/nedo_core.c", "packaging/native/module.c"],
            define_macros=[("Py_LIMITED_API", "0x030B0000")],
            py_limited_api=True,
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )
    ],
    options={"bdist_wheel": {"py_limited_api": "cp311"}},
)

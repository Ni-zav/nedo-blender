#!/usr/bin/env python3
"""Reproducible benchmark harness for NeDO Blender core solver.

Outputs:
  - benchmarks/results.json (machine-readable)
  - docs/BENCHMARKS.md      (human-readable report)
"""
from __future__ import annotations

import argparse
import ctypes
import json
import platform
try:
    import resource
except ImportError:
    resource = None
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nedo_sim.core.weights import BUNDLED_CHECKSUMS
from nedo_sim.core import (
    LearnedOptimizer,
    NedoSolver,
    SimConfig,
    SimControl,
    build_cloth_model,
    load_weights,
)
from tests.test_core_parity import make_grid


def _cpu_brand() -> str:
    try:
        if platform.system() == "Darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if platform.system() == "Windows":
            import winreg
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if val:
                    return str(val).strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def _peak_rss_mb() -> float:
    if resource is not None:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes; Linux reports kilobytes
        if platform.system() == "Darwin":
            return rss / (1024.0 * 1024.0)
        return rss / 1024.0
    if platform.system() == "Windows":
        try:
            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_uint32),
                    ("PageFaultCount", ctypes.c_uint32),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            hproc = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
                return pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
        except Exception:
            pass
    return 0.0


def run_case(
    net: LearnedOptimizer,
    *,
    name: str,
    n_side: int,
    layers: int = 1,
    use_native: bool = True,
    device: str = "CPU",
    self_collision: bool = False,
    dat: bool = True,
    iterations: int = 5,
    dt: float = 1.0 / 240.0,
    steps: int = 10,
) -> dict[str, Any]:
    t_init0 = time.perf_counter()
    v_parts, f_parts = [], []
    offset = 0
    for l in range(layers):
        v, f = make_grid(n_side, n_side, size=1.0)
        v[:, 1] += l * 0.015
        v_parts.append(v)
        f_parts.append(f + offset)
        offset += len(v)
    verts = np.concatenate(v_parts, axis=0)
    faces = np.concatenate(f_parts, axis=0)

    pinned = np.zeros(len(verts), dtype=bool)
    pinned[0] = True
    pinned[n_side - 1] = True

    model = build_cloth_model(
        verts, faces, pinned=pinned, filter_rings=1 if self_collision else 0
    )
    cfg = SimConfig(
        dt=dt,
        iterations=iterations,
        enable_self_collision=self_collision,
        enable_dat=dat,
        query_radius=0.015,
        use_native=use_native,
        inference_device=device,
    )
    solver = NedoSolver(model, net, cfg)
    state = solver.create_state()
    ctrl = SimControl(pin_targets=verts[pinned].copy())
    init_ms = (time.perf_counter() - t_init0) * 1000.0

    # Keep shader compilation and Auto calibration separate from steady state.
    warmup_start = time.perf_counter()
    solver.step(state, ctrl)
    warmup_ms = (time.perf_counter() - warmup_start) * 1000.0
    if solver._native is not None:
        solver._native.last_overflow_events = 0

    times_ms: list[float] = []
    max_edge_ratio = float(state.max_edge_ratio)
    all_finite = bool(np.isfinite(state.positions).all() and np.isfinite(state.velocity).all())
    for _ in range(steps):
        t0 = time.perf_counter()
        solver.step(state, ctrl)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        max_edge_ratio = max(max_edge_ratio, float(state.max_edge_ratio))
        all_finite &= bool(np.isfinite(state.positions).all() and np.isfinite(state.velocity).all())

    arr = np.array(times_ms, dtype=np.float64)
    vt_cnt = len(state.collision_snapshot.contacts.vertex_ids) if state.collision_snapshot else 0
    ee_cnt = len(state.collision_snapshot.contacts.edge_a) if state.collision_snapshot else 0
    overflows = solver._native.last_overflow_events if solver._native is not None else 0

    return {
        "name": name,
        "backend": solver.backend_name,
        "device_warning": solver.device_warning,
        "vertices": int(len(verts)),
        "triangles": int(len(faces)),
        "layers": layers,
        "self_collision": self_collision,
        "dat": dat if self_collision else False,
        "iterations": iterations,
        "dt": dt,
        "steps": steps,
        "init_ms": round(init_ms, 2),
        "warmup_ms": round(warmup_ms, 2),
        "mean_ms": round(float(arr.mean()), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "substeps_per_sec": round(1000.0 / max(float(arr.mean()), 1e-6), 1),
        "vt_candidates": vt_cnt,
        "ee_candidates": ee_cnt,
        "overflow_events": overflows,
        "max_edge_ratio": round(max_edge_ratio, 4),
        "all_finite": all_finite,
        "peak_rss_mb": round(_peak_rss_mb(), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible benchmark harness for NeDO Blender core solver")
    parser.add_argument(
        "--output-json",
        default=str(ROOT / "benchmarks" / "results.json"),
        help="Path to write JSON benchmark results",
    )
    parser.add_argument(
        "--no-write-md",
        action="store_true",
        help="Skip overwriting docs/BENCHMARKS.md",
    )
    parser.add_argument("--compare", choices=["AUTO", "METAL", "CUDA"],
                        help="Compare native CPU with requested inference device")
    parser.add_argument("--checkpoint", choices=sorted(BUNDLED_CHECKSUMS), default="2026-12-05")
    args = parser.parse_args()

    weights, cfg = load_weights(checkpoint=args.checkpoint)
    net = LearnedOptimizer(weights, cfg)

    cases = [
        # Scaling sweep (Native C99 + Accelerate + GCD, 5 iters, self-collision OFF)
        dict(name="1K_native",      n_side=32,  use_native=True,  self_collision=False, steps=15),
        dict(name="1K_numpy",       n_side=32,  use_native=False, self_collision=False, steps=10),
        dict(name="5K_native",      n_side=71,  use_native=True,  self_collision=False, steps=10),
        dict(name="5K_numpy",       n_side=71,  use_native=False, self_collision=False, steps=5),
        dict(name="10K_native",     n_side=100, use_native=True,  self_collision=False, steps=8),
        dict(name="25K_native",     n_side=158, use_native=True,  self_collision=False, steps=5),
        dict(name="50K_native",     n_side=224, use_native=True,  self_collision=False, steps=3),
        # Self-collision + DAT cases
        dict(name="1K_selfcol_dat", n_side=32,  use_native=True,  self_collision=True, dat=True,  steps=10),
        dict(name="1K_selfcol_nodat", n_side=32, use_native=True, self_collision=True, dat=False, steps=10),
        dict(name="2layer_1K_dat",  n_side=24,  layers=2, use_native=True, self_collision=True, dat=True, steps=10),
        # Sustained 60-substep thermal/stability run on 5K verts
        dict(name="5K_sustained_60", n_side=71, use_native=True,  self_collision=False, steps=60),
    ]

    if args.compare:
        cases = [dict(name=f"{side**2}_{device}", n_side=side, device=device, steps=10)
                 for side in (32, 71, 100, 158, 224) for device in ("CPU", args.compare)]
    results = []
    for spec in cases:
        res = run_case(net, **spec)
        results.append(res)
        if res["device_warning"]:
            print(res["device_warning"])
        print(
            f"{res['name']:18s} | {res['vertices']:6d}v {res['triangles']:6d}t | "
            f"{res['mean_ms']:7.2f} ms (p95={res['p95_ms']:6.2f}) | "
            f"vt={res['vt_candidates']:5d} ee={res['ee_candidates']:5d} | "
            f"stretch={res['max_edge_ratio']:.3f} | ok={res['all_finite']} | {res['backend']}"
        )

    payload = {
        "checkpoint": args.checkpoint,
        "environment": {
            "os": platform.platform(),
            "cpu": _cpu_brand(),
            "arch": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "results": results,
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2))

    if args.no_write_md or args.compare:
        print(f"\nWrote {out_json}")
        return

    # Generate docs/BENCHMARKS.md
    lines = [
        "# NeDO Blender — Reproducible Benchmarks",
        "",
        f"- **Hardware**: {payload['environment']['cpu']} ({payload['environment']['arch']})",
        f"- **OS**: {payload['environment']['os']}",
        f"- **Python / NumPy**: Python {payload['environment']['python']} / NumPy {payload['environment']['numpy']}",
        "- **Command**: `uv run --with numpy python3 scripts/benchmark.py`",
        "- **Note**: These are core solver substep benchmarks (`dt = 1/240`, `iterations = 5`), separated from Blender viewport/Eevee rendering overhead.",
        "",
        "| Case | Backend | Verts | Tris | Self-Col / DAT | Init (ms) | Mean (ms) | Median (ms) | P95 (ms) | Substeps/s | Max Stretch | Finite |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in results:
        sc = ("ON + DAT" if r["dat"] else "ON (no DAT)") if r["self_collision"] else "OFF"
        lines.append(
            f"| `{r['name']}` | {r['backend']} | {r['vertices']:,} | {r['triangles']:,} | {sc} | "
            f"{r['init_ms']:.1f} | **{r['mean_ms']:.2f}** | {r['median_ms']:.2f} | {r['p95_ms']:.2f} | "
            f"{r['substeps_per_sec']:.1f} | {r['max_edge_ratio']:.3f} | {'Yes' if r['all_finite'] else 'NO'} |"
        )
    lines.append("")
    (ROOT / "docs" / "BENCHMARKS.md").write_text("\n".join(lines))
    print(f"\nWrote {out_json} and docs/BENCHMARKS.md")


if __name__ == "__main__":
    main()

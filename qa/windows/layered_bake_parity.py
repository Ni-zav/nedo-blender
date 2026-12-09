"""Compare synchronous and modal bakes inside the same Windows Blender process."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stress as qa

bpy = qa.bpy
qa.nedo_sim.register()


def run():
    (qa.OUT / "viewport.started").touch()
    source = qa.OUT / "layered-bake-parity.blend"
    qa.setup("layered", "NUMPY")
    scene = bpy.context.scene
    scene.nedo_scene.bake_mode = "SHAPE_KEYS"
    scene.nedo_scene.bake_end = 12
    scene.frame_end = 12
    qa.save(source)
    assert bpy.ops.nedo.bake_timeline("EXEC_DEFAULT") == {"FINISHED"}
    synchronous = {f: qa.sample_at(f) for f in range(1, 13)}
    qa.reopen(source)
    yield 0.02
    yield from qa.bake()
    modal = {f: qa.sample_at(f) for f in range(1, 13)}
    first = qa.first_diff(synchronous, modal)
    evidence = {"environment": qa.META, "backend": qa.SESSION.last_backend,
                "first_difference": first}
    (qa.OUT / "modal-bake-parity.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence), flush=True)
    (qa.OUT / "viewport.done").touch()


test = run()


def advance():
    window = bpy.data.window_managers[0].windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(r for r in area.regions if r.type == "WINDOW")
    with bpy.context.temp_override(window=window, area=area, region=region):
        try:
            return next(test)
        except StopIteration:
            bpy.ops.wm.quit_blender()
            return None


bpy.app.timers.register(advance, first_interval=0.1, persistent=True)

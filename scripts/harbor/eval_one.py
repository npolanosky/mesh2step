"""Convert ONE mesh with a given source tree and write a metrics JSON.

Runs INSIDE the mesh2step image (FreeCAD + pymeshlab present), launched by
``eval_batch.py``. The tree under test must be first on sys.path — the image
also has an installed mesh2step, and importing that by accident silently tests
the old code (this bit us once). We assert the import location.

    python3 eval_one.py --repo /repo --input /corpus/x.stl --out /out/x \
        [--options '{"full_closed": true}']

Writes <out>/result.json, <out>/progress.log and the STEP output(s).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

DEFAULT_OPTIONS = {"source_units": "mm", "detect_cylinders": True, "faceted": False,
                   "repair_mesh": True, "full_closed": True}


def _tessellate(step_path: str):
    """Read a STEP and return (N,3,3) triangles + face stats (FreeCAD)."""
    import numpy as np
    sys.path.insert(0, "/usr/lib/freecad-python3/lib")
    import FreeCAD  # noqa: F401
    import Part

    s = Part.Shape()
    s.read(step_path)
    types: dict[str, int] = {}
    for f in s.Faces:
        n = type(f.Surface).__name__
        types[n] = types.get(n, 0) + 1
    pts, tris = s.tessellate(0.02)
    P = np.array([[p.x, p.y, p.z] for p in pts], dtype=float)
    T = P[np.array(tris, dtype=int)] if len(tris) else np.zeros((0, 3, 3))
    info = {"solids": len(s.Solids), "shells": len(s.Shells), "faces": len(s.Faces),
            "valid": bool(s.isValid()), "step_volume": float(s.Volume) if s.Solids else None,
            "surface_types": types}
    return T, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--options", default=None)
    ap.add_argument("--threshold", type=float, default=0.3)
    a = ap.parse_args()

    # The live service puts its provisioned prep deps (manifold3d, pymeshlab...)
    # on the path; without them the self-intersection union is silently skipped
    # and results diverge from production. Mirror that.
    import glob
    for d in sorted(glob.glob("/opt/mesh2step-state/mesh2step/pydeps/*")):
        if d not in sys.path:
            sys.path.append(d)
    sys.path.insert(0, os.path.join(a.repo, "src"))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import mesh2step
    assert Path(mesh2step.__file__).resolve().is_relative_to(Path(a.repo).resolve()), (
        f"imported the wrong mesh2step: {mesh2step.__file__}")
    from mesh2step.pipeline import convert
    from mesh2step.worker import _config_from

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    opts = dict(DEFAULT_OPTIONS, **(json.loads(a.options) if a.options else {}))
    try:
        import manifold3d  # noqa: F401
        have_manifold = True
    except Exception:  # noqa: BLE001
        have_manifold = False
    result = {"input": a.input, "options": opts, "mesh2step": mesh2step.__file__,
              "manifold3d": have_manifold}
    t0 = time.time()
    log = open(out / "progress.log", "w", buffering=1)

    def emit(msg):
        log.write(f"{time.time() - t0:8.1f}  {msg}\n")

    try:
        res = convert(a.input, str(out / "out.step"), _config_from(opts), on_progress=emit)
        result["seconds"] = round(time.time() - t0, 1)
        result["method"] = res.method
        st = res.stats or {}
        result["quality"] = {k: st.get(k) for k in ("rtaf", "quality", "is_solid", "warnings",
                                                    "warnings_extra", "artifact_free")
                             if k in st}
        outputs = [str(p) for p in (getattr(res, "outputs", None) or [res.output_path]) if p]
        result["outputs"] = outputs
        import meshdev
        inp = meshdev.load_stl(a.input)
        if st.get("scale_to_mm") not in (None, 1.0):
            inp = inp * float(st["scale_to_mm"])
        result["per_output"] = {}
        for p in outputs:
            T, info = _tessellate(p)
            m = meshdev.compare(inp, T, a.threshold) if len(T) else {}
            result["per_output"][Path(p).name] = {**info, **m}
        result["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        result["seconds"] = round(time.time() - t0, 1)
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()[-4000:]
    (out / "result.json").write_text(json.dumps(result, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

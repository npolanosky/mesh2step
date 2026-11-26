"""Out-of-process pymeshlab decimation runner (never imports FreeCAD).

pymeshlab bundles its own **Qt 5.15**; FreeCAD 1.1 loads **Qt 6.8**. Importing
both into one process on macOS triggers an Objective-C duplicate-class abort
(SIGTRAP, exit 133) — see meshprep. So decimation must run in a *separate*
process that has pymeshlab but never touches FreeCAD.

This module is that process. It is invoked as::

    <freecad-python> -m mesh2step.meshprep_runner <in.npz> <out.npz> <params.json>

with **only the pydeps dir on PYTHONPATH** (NOT FreeCAD's lib dir), so the Qt
collision can never happen. It reads welded ``(vertices, faces)`` from the input
``.npz``, runs the planar-preserving quadric edge-collapse, and writes the
decimated ``(vertices, faces)`` plus a JSON stats blob back out.

It deliberately imports nothing from mesh2step that pulls in FreeCAD (only numpy
+ pymeshlab), so ``python -m mesh2step.meshprep_runner`` stays FreeCAD-free even
though it lives inside the package.
"""

from __future__ import annotations

import json
import sys

import numpy as np


def decimate(
    verts: np.ndarray, faces: np.ndarray, params: dict
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Planar-preserving quadric decimation via pymeshlab (in-process here).

    Mirrors the filter chain the pipeline relied on when pymeshlab ran in-process
    (cleanup → quadric edge-collapse with planarquadric → non-manifold repair).
    Returns ``(verts, faces, stats)``.
    """
    import pymeshlab as ml

    target_faces = int(params["target_faces"])
    stats = {"before_facets": int(len(faces)), "target": target_faces}

    v_in = np.asarray(verts, dtype=np.float64)
    f_in = np.asarray(faces, dtype=np.int32)
    diag = float(np.linalg.norm(v_in.max(axis=0) - v_in.min(axis=0))) if len(v_in) else 0.0
    # Quadric collapse takes a face COUNT, not an error bound: on a gently
    # curved wall (curvature below the planar quadric's notice) it can flatten
    # the surface by millimetres (Deckelhalter: 4.6 mm on a bulged side wall),
    # and everything downstream faithfully reproduces the decimated mesh.
    # Measure the two-sided Hausdorff distance and re-run with a higher face
    # budget until it is within tolerance.
    max_dev = float(params.get("max_deviation") or max(0.3, 0.002 * diag))
    target = target_faces
    attempts = []
    open_in = open_edges(f_in)
    stats["open_edges_in"] = list(open_in)
    preclean = True
    while True:
        ms = _decimate_once(ml, v_in, f_in, target, params, preclean=preclean)
        out_f = np.asarray(ms.current_mesh().face_matrix())
        open_out = open_edges(out_f)
        if preclean and sum(open_out) > sum(open_in):
            # The pre-clean opened the mesh: redo this budget without it.
            ms2 = _decimate_once(ml, v_in, f_in, target, params, preclean=False)
            open2 = open_edges(np.asarray(ms2.current_mesh().face_matrix()))
            if sum(open2) < sum(open_out):
                ms, open_out, preclean = ms2, open2, False
                stats["preclean"] = "skipped (it opened the mesh)"
        stats["open_edges_out"] = list(open_out)
        dev = _hausdorff(ms)
        attempts.append({"target": int(target), "max_dev": dev})
        # At most ONE retry at twice the budget: the downstream booleans scale
        # with face count, and an unbounded ladder took a messy 638-body mesh
        # to 68k faces, where the boolean tier never finished (sw belt cover:
        # >45 min). Past that, accept the best attempt; the pipeline's own
        # rung ladder and the bbox/RTAF gates still apply.
        if dev is None or dev <= max_dev or target * 2 >= len(f_in) or len(attempts) >= 2:
            break
        target *= 2
    stats["max_deviation_tol"] = max_dev
    stats["attempts"] = attempts
    if dev is not None and dev > max_dev and target * 2 >= len(f_in) and len(attempts) < 2:
        # Even ~half the input's faces is not faithful: keep the original mesh.
        stats["after_facets"] = int(len(faces))
        stats["kept_original"] = True
        return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64), stats
    m = ms.current_mesh()
    out_v = np.asarray(m.vertex_matrix(), dtype=np.float64)
    out_f = np.asarray(m.face_matrix(), dtype=np.int64)
    stats["after_facets"] = int(len(out_f))
    return out_v, out_f, stats


def open_edges(faces) -> tuple[int, int]:
    """(boundary, non-manifold) edge counts of a triangle mesh (numpy only)."""
    f = np.asarray(faces, dtype=np.int64)
    if f.size == 0:
        return 0, 0
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return int(np.sum(counts == 1)), int(np.sum(counts > 2))


def _decimate_once(ml, v_in, f_in, target_faces, params, preclean: bool = True):
    """One cleanup + planar-quadric collapse pass. Returns a MeshSet whose mesh 0
    is the original and whose current mesh (1) is the decimated copy.

    ``preclean=False`` skips the two cleanup filters that can OPEN a closed mesh:
    removing zero-area faces leaves holes where they bridged a T-junction, and
    merging duplicate vertices re-joins sheets manifold3d deliberately kept
    apart (non-manifold edges the post-repair then deletes) — XBOX Skadis mount:
    every decimated rung came out with 78 boundary edges."""
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(vertex_matrix=v_in, face_matrix=f_in))
    # Cleanup that pymeshlab's file loader would do implicitly but add_mesh
    # skips — without it the decimated mesh can be left non-watertight, which
    # breaks the boolean base solid.
    filters = ("meshing_remove_duplicate_vertices", "meshing_remove_duplicate_faces",
               "meshing_remove_unreferenced_vertices", "meshing_remove_null_faces")
    if not preclean:
        filters = ("meshing_remove_duplicate_faces", "meshing_remove_unreferenced_vertices")
    for filt in filters:
        try:
            ms.apply_filter(filt)
        except Exception:  # noqa: BLE001 - filter names vary by version
            pass
    m0 = ms.current_mesh()  # mesh 1: an explicit copy that we decimate
    ms.add_mesh(ml.Mesh(vertex_matrix=np.asarray(m0.vertex_matrix(), dtype=np.float64),
                        face_matrix=np.asarray(m0.face_matrix(), dtype=np.int32)))
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=int(target_faces),
        qualitythr=float(params.get("qualitythr", 0.4)),
        preserveboundary=True,
        boundaryweight=float(params.get("boundaryweight", 2.0)),
        preservenormal=True,
        preservetopology=True,
        planarquadric=True,
        autoclean=True,
    )
    for filt in (
        "meshing_repair_non_manifold_edges",
        "meshing_repair_non_manifold_vertices",
        "meshing_re_orient_faces_coherently",
    ):
        try:
            ms.apply_filter(filt)
        except Exception:  # noqa: BLE001
            pass
    return ms


def _hausdorff(ms) -> float | None:
    """Two-sided max distance between mesh 0 (original) and mesh 1 (decimated),
    sampled at vertices + face samples. None if pymeshlab cannot compute it."""
    worst = 0.0
    try:
        for a, b in ((0, 1), (1, 0)):
            r = ms.get_hausdorff_distance(sampledmesh=a, targetmesh=b,
                                          samplevert=True, sampleface=True,
                                          samplenum=200000)
            worst = max(worst, float(r["max"]))
        ms.set_current_mesh(1)
        return worst
    except Exception:  # noqa: BLE001 - metric is best-effort
        try:
            ms.set_current_mesh(1)
        except Exception:  # noqa: BLE001
            pass
        return None


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 3:
        print("usage: meshprep_runner <in.npz> <out.npz> <params.json>",
              file=sys.stderr)
        return 2
    in_path, out_path, params_path = args

    with np.load(in_path) as data:
        verts = data["vertices"]
        faces = data["faces"]
    with open(params_path, encoding="utf-8") as fh:
        params = json.load(fh)

    try:
        out_v, out_f, stats = decimate(verts, faces, params)
    except Exception as exc:  # noqa: BLE001 - report as stats, exit nonzero
        np.savez(out_path, vertices=verts, faces=faces)
        stats = {"before_facets": int(len(faces)),
                 "after_facets": int(len(faces)), "error": str(exc)}
        with open(out_path + ".json", "w", encoding="utf-8") as fh:
            json.dump(stats, fh)
        return 1

    np.savez(out_path, vertices=out_v.astype(np.float64),
             faces=out_f.astype(np.int64))
    with open(out_path + ".json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

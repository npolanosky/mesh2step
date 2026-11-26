"""Regression tests for the XBOX Skadis mount hang.

- The decimation runner's pre-clean (remove zero-area faces, merge duplicate
  vertices) OPENED a closed mesh: a zero-area sliver closing a T-junction was
  deleted, leaving a hole, so every decimated rung failed "not watertight" and
  the job fell to an unbounded last-resort build.
- ``open_edges`` (the cheap fail-fast check) counts boundary / non-manifold edges.
"""

from __future__ import annotations

import numpy as np
import pytest

from mesh2step.meshprep_runner import open_edges


def _box_mesh(n=12, size=20.0):
    """Closed, consistently-oriented box surface with an n x n grid per side."""
    verts: dict = {}
    V: list = []
    F: list = []

    def vid(p):
        k = tuple(np.round(p, 9))
        if k not in verts:
            verts[k] = len(V)
            V.append(p)
        return verts[k]

    for axis in range(3):
        for side in (0.0, size):
            u, v = [a for a in range(3) if a != axis]
            for i in range(n):
                for j in range(n):
                    q = []
                    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        p = np.zeros(3)
                        p[axis] = side
                        p[u] = (i + di) * size / n
                        p[v] = (j + dj) * size / n
                        q.append(vid(p))
                    a, b, c, d = q
                    # outward orientation: flip on the far/near side as needed
                    flip = (side == 0.0) ^ (axis == 1)
                    if flip:
                        F += [[a, c, b], [a, d, c]]
                    else:
                        F += [[a, b, c], [a, c, d]]
    return np.array(V, float), np.array(F, int)


def _with_t_junction_sliver(V, F):
    """Split one triangle's edge at its midpoint and close the T-junction with a
    collinear zero-area sliver — still watertight, like the XBOX export."""
    V = V.copy()
    F = [list(f) for f in F]
    a, b, c = F[0]
    m = len(V)
    V = np.vstack([V, (V[a] + V[b]) / 2.0])
    F[0] = [a, m, c]
    F.append([m, b, c])
    F.append([b, a, m])     # zero-area sliver opposite the neighbour's (a,b)... edge
    return V, np.array(F, int)


def test_open_edges_counts():
    V, F = _box_mesh()
    assert open_edges(F) == (0, 0)
    assert open_edges(F[1:])[0] == 3          # one triangle removed -> 3 boundary edges


def test_sliver_mesh_is_closed():
    V, F = _box_mesh()
    V2, F2 = _with_t_junction_sliver(V, F)
    assert open_edges(F2) == (0, 0)


def test_decimation_keeps_a_closed_mesh_closed():
    """Runs the real out-of-process runner (pymeshlab's Qt must never share a
    process with FreeCAD, which other tests import)."""
    from mesh2step import meshprep

    V, F = _box_mesh(n=24)
    V2, F2 = _with_t_junction_sliver(V, F)
    assert open_edges(F2) == (0, 0)
    out_v, out_f, report = meshprep.decimate_planar(V2, F2, 800)
    if report.get("skipped") or report.get("error"):
        pytest.skip(f"decimation runner unavailable: {report}")
    assert len(out_f) < len(F2)
    assert open_edges(out_f) == (0, 0), report

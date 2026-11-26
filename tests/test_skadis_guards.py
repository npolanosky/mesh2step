"""Regression tests for the Skadis cable channel fixes.

- A swept profile merges walls of different lengths; each arc must use its OWN
  axial range (from its facets), not the profile's, or the lens fills a notch
  where the arc doesn't exist (Skadis: a 5 mm D-shaped fin / "upstand").
- The local deviation guard must measure the EXACT distance to the mesh
  surface; nearest-vertex distance over-reads next to big flat triangles and
  wrongly reverted correct sphere caps.
- A sphere cap must not push the part's outline out (the relative 2% bbox
  guard let a 0.6 mm bulge through on a 40 mm part).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from mesh2step import builder
from mesh2step.fitting import ProfileSegment, SweptProfile
from mesh2step.segmentation import face_normals_and_areas


def _quarter_cylinder_mesh(R=4.5, z0=5.0, z1=40.0, n_arc=12, n_z=8):
    """Outward-facing quarter cylinder (axis +z, centre origin) over [z0, z1]."""
    angs = np.linspace(0.0, math.pi / 2, n_arc + 1)
    zs = np.linspace(z0, z1, n_z + 1)
    V = np.array([[R * math.cos(a), R * math.sin(a), z] for z in zs for a in angs])
    F = []
    w = n_arc + 1
    for j in range(n_z):
        for i in range(n_arc):
            a, b = j * w + i, j * w + i + 1
            c, d = a + w, b + w
            F += [[a, b, d], [a, d, c]]   # CCW seen from outside -> outward normals
    return V, np.array(F)


def _profile(extent=40.0):
    seg = ProfileSegment(kind="arc", p0=np.array([4.5, 0.0]), p1=np.array([0.0, 4.5]),
                         center=np.array([0.0, 0.0]), radius=4.5, ccw=True)
    prof = SweptProfile(axis=np.array([0.0, 0.0, 1.0]), origin=np.zeros(3),
                        e1=np.array([1.0, 0.0, 0.0]), e2=np.array([0.0, 1.0, 0.0]),
                        segments=[seg], axial_min=0.0, axial_max=extent, closed=False,
                        rms=0.0, face_indices=[])
    return prof, seg


def test_arc_gets_its_own_axial_range():
    """The arc's facets cover only z 5..40 of a 0..40 profile: the annotated range
    must be 5..40 (not 0..40) and the arc counts as covered over THAT range."""
    V, F = _quarter_cylinder_mesh(z0=5.0, z1=40.0)
    prof, seg = _profile(extent=40.0)
    prof.face_indices = list(range(len(F)))
    normals, areas = face_normals_and_areas(V, F)
    builder._annotate_profile(V, F, prof, normals, areas)
    assert seg.outward is True
    assert seg.ax_lo == pytest.approx(5.0, abs=1e-6)
    assert seg.ax_hi == pytest.approx(40.0, abs=1e-6)
    assert builder._seg_extent(prof, seg) == pytest.approx(35.0)
    assert seg.covered


def test_seg_range_defaults_to_profile_extent():
    prof, seg = _profile(extent=12.0)
    assert builder._seg_range(prof, seg) == (0.0, 12.0)


def test_exact_mesh_distance_not_nearest_vertex():
    """A point 0.35 mm above the middle of one big triangle is 0.35 mm from the
    surface, though ~10 mm from the nearest vertex."""
    pytest.importorskip("scipy")
    V = np.array([[0, 0, 0], [30, 0, 0], [0, 30, 0], [30, 30, 0]], float)
    F = np.array([[0, 1, 2], [1, 3, 2]])
    idx = builder._mesh_kdtree(V, F)
    d, _ = idx.query(np.array([[15.0, 15.0, 0.35], [29.0, 1.0, 0.0], [40.0, 15.0, 0.0]]))
    assert d == pytest.approx([0.35, 0.0, 10.0], abs=1e-6)


try:  # pragma: no cover - environment probe
    from mesh2step.freecad_env import ensure_freecad

    ensure_freecad(None)
    import FreeCAD as App  # type: ignore
    import Part  # type: ignore

    HAVE_FREECAD = True
except Exception:  # noqa: BLE001
    HAVE_FREECAD = False


@pytest.mark.skipif(not HAVE_FREECAD, reason="FreeCAD not importable")
def test_lens_tool_spans_only_the_arcs_range():
    prof, seg = _profile(extent=40.0)
    seg.ax_lo, seg.ax_hi = 5.0, 40.0
    tool = builder._swept_arc_lens_tool(prof, seg, Part, pad=0.0)
    bb = tool.BoundBox
    assert bb.ZMin == pytest.approx(5.0, abs=1e-6)
    assert bb.ZMax == pytest.approx(40.0, abs=1e-6)
    cyl = builder._swept_arc_cylinder_tool(prof, seg, Part, pad=0.0)
    assert cyl.BoundBox.ZMin == pytest.approx(5.0, abs=1e-6)


@pytest.mark.skipif(not HAVE_FREECAD, reason="FreeCAD not importable")
def test_bbox_side_growth_reports_outward_bulge():
    box = Part.makeBox(40, 20, 10)
    bump = box.fuse(Part.makeSphere(1.0, App.Vector(20, 10, 9.6)))   # pokes 0.6 out of the top
    assert builder._bbox_side_growth(box, bump) == pytest.approx(0.6, abs=1e-6)
    inner = box.cut(Part.makeSphere(1.0, App.Vector(20, 10, 10)))
    assert builder._bbox_side_growth(box, inner) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.skipif(not HAVE_FREECAD, reason="FreeCAD not importable")
def test_new_face_guard_accepts_real_hole_rejects_misfit():
    """dock: 'holes' fitted onto concave patches of a freeform shell were cut as
    full cylinders. The new-face guard measures the planted cylinder against the
    input mesh: a correctly-fitted hole passes, a wrong-radius one does not."""
    from mesh2step.config import ConversionConfig

    plate = Part.makeBox(40, 40, 10)
    truth = plate.cut(Part.makeCylinder(5.0, 10, App.Vector(20, 20, 0)))
    pts, tris = truth.tessellate(0.05)
    V = np.array([[p.x, p.y, p.z] for p in pts], float)
    F = np.array(tris, int)
    ref = builder._mesh_kdtree(V, F)
    cfg = ConversionConfig()

    good = plate.cut(Part.makeCylinder(5.0, 10, App.Vector(20, 20, 0)))
    ok, dev, _tol = builder._new_face_check(plate, good, ref, ("Cylinder",), 5.0,
                                            (20, 20, 5), 20.0, cfg, feature_edge=1.5)
    assert ok and dev < 0.1

    bad = plate.cut(Part.makeCylinder(6.5, 10, App.Vector(20, 20, 0)))
    ok, dev, _tol = builder._new_face_check(plate, bad, ref, ("Cylinder",), 6.5,
                                            (20, 20, 5), 20.0, cfg, feature_edge=1.5)
    assert not ok and dev > 1.0

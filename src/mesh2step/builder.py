"""FreeCAD/OpenCASCADE geometry construction and STEP export.

This is the only module that imports FreeCAD. It rebuilds the mesh as real CAD
geometry — planar facets merged into single faces, and detected cylindrical
regions rebuilt as analytic cylinder faces with true circular edges — then sews
everything into a solid. A faceted fallback always yields a watertight result.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .boundary import FaceLoops, extract_face_loops
from .config import ConversionConfig
from .fitting import (
    Cylinder,
    FreeformSheet,
    KnurlBand,
    Sphere,
    SweptProfile,
    Thread,
    _connected_components,
    detect_cones,
    detect_cylinders,
    detect_fillets_straight,
    detect_knurling,
    detect_spheres,
    detect_swept_walls,
    detect_threads,
    fit_freeform_sheets,
    sphere_consensus_regions,
)
from .segmentation import (
    _axis_basis,
    build_edge_adjacency,
    face_normals_and_areas,
    mesh_resolution,
    sample_freeform_grid,
    segment_organic_regions,
    segment_planar,
    segment_smooth_bands,
    segment_swept_walls,
)


def _vec(p):
    import FreeCAD  # type: ignore  # local import; module only runs under FreeCAD

    return FreeCAD.Vector(float(p[0]), float(p[1]), float(p[2]))


def _loop_degenerate(points3d, tol: float = 1e-6) -> str | None:
    """Pre-validate a boundary loop before it reaches an OCC wire/face constructor.

    Some degenerate loops make OCC's polygon/plane/face constructors raise a
    *native* ``Standard_ConstructionError`` that abort()s the process instead of
    surfacing as a catchable Python exception — no ``except Exception:`` around
    the constructor can save the worker. The only safe fix is to reject the bad
    loop in pure Python *before* calling into OCC.

    Returns a short reason string if the loop is degenerate (caller skips it and
    logs), or ``None`` if it is safe to build. Rejects:
      * fewer than 3 points, or fewer than 3 *distinct* points (within ``tol``);
      * consecutive duplicate points (zero-length edges);
      * a near-zero coordinate span (all points coincide);
      * a collinear loop (zero enclosed area / rank < 2) — this is the case that
        aborts ``Part.Face``/``Part.Plane`` on a smooth wall misclassified into
        thin strips, since a line has no plane to build a face on.
    """
    pts = np.asarray(points3d, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 3:
        return "fewer than 3 points"
    span = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    if span < tol:
        return "zero coordinate span"
    # Consecutive duplicates (including wrap-around) -> zero-length edges.
    edges = pts - np.roll(pts, -1, axis=0)
    if float(np.linalg.norm(edges, axis=1).min()) < tol:
        return "consecutive duplicate points"
    # Distinct-point count (rounded to tol grid).
    scale = max(span, 1.0)
    quant = np.round(pts / (tol * scale)).astype(np.int64)
    if len({tuple(row) for row in quant}) < 3:
        return "fewer than 3 distinct points"
    # Collinearity / zero enclosed area: SVD rank of the centred points. A loop
    # whose points all lie on one line has a single dominant singular value; OCC
    # cannot infer a plane and aborts. Compare the 2nd singular value to the 1st.
    centred = pts - pts.mean(axis=0)
    try:
        sv = np.linalg.svd(centred, compute_uv=False)
    except np.linalg.LinAlgError:
        return "SVD failed (degenerate loop)"
    if sv.size < 2 or sv[0] <= tol or sv[1] < 1e-6 * sv[0]:
        return "collinear loop (zero area)"
    return None


def _wire_from_points(points3d: np.ndarray, Part):
    """Build a closed polygonal wire from ordered 3D points."""
    vectors = [_vec(p) for p in points3d]
    vectors.append(vectors[0])  # close the loop
    return Part.makePolygon(vectors)


def _circle_wire(center, normal, radius: float, Part):
    """Build a true circular wire (one analytic edge)."""
    circle = Part.Circle(_vec(center), _vec(normal), float(radius))
    return Part.Wire([circle.toShape()])


def _analytic_circles(cylinders, cones):
    """End-circles of every analytic face, as (center, axis, radius) tuples.

    Planar boundary loops that match one of these get replaced by the exact
    circle so their edges coincide with the analytic faces and sew cleanly.
    """
    circles = []
    for cyl in cylinders:
        for za in (cyl.axial_min, cyl.axial_max):
            circles.append((cyl.axis_point + za * cyl.axis_dir, cyl.axis_dir, cyl.radius))
    for cone in cones:
        circles.append((cone.axis_point + cone.axial_min * cone.axis_dir, cone.axis_dir, cone.r_base))
        circles.append((cone.axis_point + cone.axial_max * cone.axis_dir, cone.axis_dir, cone.r_top))
    return [(c, a, r) for (c, a, r) in circles if r > 1e-6]


def _match_loop_to_circle(loop: np.ndarray, plane_normal: np.ndarray, circles):
    """If a boundary loop is a faceted circle matching an analytic end-circle,
    return the exact (center, normal, radius) to replace it with; else None."""
    centroid = loop.mean(axis=0)
    mean_radius = float(np.linalg.norm(loop - centroid, axis=1).mean())
    for center0, axis, radius in circles:
        if abs(float(plane_normal @ axis)) < 0.99:  # plane must be ⊥ axis
            continue
        if abs(mean_radius - radius) > 0.05 * radius + 0.1:
            continue
        rel = centroid - center0
        off_axis = np.linalg.norm(rel - (rel @ axis) * axis)
        if off_axis > 0.05 * radius + 0.1:  # loop centred on the axis line
            continue
        denom = float(axis @ plane_normal)
        if abs(denom) < 1e-9:
            continue
        # Slide center0 along the axis onto the loop's plane (axis ∩ plane).
        s = float((centroid - center0) @ plane_normal) / denom
        center = center0 + s * axis
        return center, plane_normal, radius
    return None


def _planar_face(loops: FaceLoops, circles, Part):
    """Build a planar face, swapping any faceted-circle loop for a true circle.

    Hole loops are wound opposite to the outer loop so OCC subtracts them; when
    a loop is replaced by an exact circle we flip its axis to match.

    ``segment_planar`` admits facets within ``dist_tol`` (0.01 mm) of the fitted
    plane, so a region's boundary-loop vertices can sit a few microns off any
    single plane. ``Part.Face(wires)`` *infers* the plane from the wire and
    rejects those loops with ``OCCError: Not planar`` even though they are
    genuinely planar to well under a micron of design intent (measured max
    deviation 0.0074 mm on the corpus). That single failure used to drop the
    whole region to faceted gap-fill — ~20% of all residual facets, and enough
    open regions to stop the sew tier ever closing on grille/slot parts.

    Fix: when the inference path fails, rebuild the face on the *explicit* fitted
    plane (``Part.Face(plane, wires)``) — OCC no longer has to infer planarity,
    it just projects the wire onto the given surface. Crucially this keeps the
    original 3-D wire vertices (shared with neighbouring faces at the sew tier),
    so **no vertex moves** and the sewing gaps that plain projection would open
    (deviation up to ``dist_tol`` 0.01 mm > ``sew_tolerance`` 0.001 mm) never
    appear. The explicit-plane face reads ``isValid()==False`` at OCC's default
    1e-7 tolerance (the wire sits microns off the surface), so ``.fix()`` widens
    only the face/edge *tolerance* to absorb that deviation — it still moves no
    vertices — making the face valid for sewing.
    """
    normal = loops.normal

    def wire_for(loop, is_hole):
        match = _match_loop_to_circle(loop, normal, circles)
        if match is not None:
            center, n, radius = match
            return _circle_wire(center, -n if is_hole else n, radius, Part)
        return _wire_from_points(loop, Part)

    # Degenerate-loop guard (see _loop_degenerate): a collinear/zero-area outer
    # loop makes Part.Face/Part.Plane abort() natively — uncatchable from Python.
    # Reject it here as an ordinary exception so the caller drops the region to
    # gap-fill instead of the whole worker crashing. Circle-matched loops are
    # exact analytic circles and safe regardless.
    if _match_loop_to_circle(loops.outer, normal, circles) is None:
        reason = _loop_degenerate(loops.outer)
        if reason is not None:
            raise RuntimeError(f"degenerate outer loop ({reason})")

    wires = [wire_for(loops.outer, is_hole=False)]
    for hole in loops.holes:
        if len(hole) < 3:
            continue
        if _match_loop_to_circle(hole, normal, circles) is None \
                and _loop_degenerate(hole) is not None:
            continue  # skip a degenerate hole loop rather than abort in OCC
        wires.append(wire_for(hole, is_hole=True))

    try:
        # Fast path: OCC infers the plane from the wire. Works for the vast
        # majority of regions (loops that lie on one plane to ~1e-7).
        face = Part.Face(wires)
        if face.isValid() and face.Area > 1e-9:
            return face
    except Exception:  # noqa: BLE001 - OCCError: Not planar (and friends)
        pass

    # Robust path: build on the explicit fitted plane, then widen the face
    # tolerance so OCC accepts the wire that sits a few microns off it. Vertices
    # are untouched, so sewing with neighbours is unaffected.
    n = np.asarray(normal, float)
    n = n / (np.linalg.norm(n) or 1.0)
    centroid = np.asarray(loops.outer, float).mean(axis=0)
    plane = Part.Plane(_vec(centroid), _vec(n))
    face = Part.Face(plane, wires)
    if not face.isValid():
        # Absorb the sub-dist_tol wire-vs-surface deviation into the face/edge
        # tolerance (does not move vertices); sew_tolerance still bridges the
        # shared edges between faces.
        face = face.copy()
        try:
            face.fix(1e-3, 1e-3, 1e-3)
        except Exception:  # noqa: BLE001 - fix is best-effort validation
            pass
    if face.Area <= 1e-9:
        raise RuntimeError("planar face built with zero area")
    return face


def _cylinder_face(cyl: Cylinder, Part):
    """Build an analytic cylindrical face trimmed to the region's axial span.

    A boss keeps the surface's natural outward normal; a hole is reversed so the
    solid's outward normal points into the material (out of the bore). A fillet
    is a partial arc: only its ``[u_start, u_start+u_span]`` angular sector is
    built (a full cylinder uses the whole 0..2pi range).
    """
    surf = Part.Cylinder()
    surf.Center = _vec(cyl.axis_point)
    surf.Axis = _vec(cyl.axis_dir)
    surf.Radius = float(cyl.radius)
    if cyl.is_fillet:
        u0 = float(cyl.u_start)
        u1 = u0 + float(cyl.u_span)
    else:
        u0, u1 = 0.0, 2.0 * math.pi
    face = surf.toShape(u0, u1, cyl.axial_min, cyl.axial_max)
    return face if cyl.outward else face.reversed()


def _faceted_faces(all_points: list, tri_faces: np.ndarray, Part):
    """Build merged faces for one local patch of facets.

    Wraps the patch as a raw mesh shape, then ``removeSplitter`` coalesces
    adjacent coplanar triangles within the patch into single faces — so a flat
    region inside an otherwise-unmergeable pocket still collapses to one face,
    and only genuine curvature stays faceted. ``all_points`` is the full
    pre-built FreeCAD Vector list for the mesh (shared across patches so it is
    only built once); ``tri_faces`` indexes into it.
    """
    topo = [(int(a), int(b), int(c)) for a, b, c in tri_faces]
    shape = Part.Shape()
    shape.makeShapeFromMesh((all_points, topo), 0.1)
    try:
        shape = shape.removeSplitter()
    except Exception:  # noqa: BLE001 - merge is an optimization, not required
        pass
    return list(shape.Faces)


def _cone_face(cone, Part):
    """Build an analytic conical face (countersink) from makeCone's lateral face."""
    base = cone.axis_point + cone.axial_min * cone.axis_dir
    height = cone.axial_max - cone.axial_min
    solid = Part.makeCone(float(cone.r_base), float(cone.r_top), float(height),
                          _vec(base), _vec(cone.axis_dir))
    lateral = [f for f in solid.Faces if f.Surface.TypeId == "Part::GeomCone"][0]
    return lateral if cone.outward else lateral.reversed()


# --------------------------------------------------------------------------- #
# Swept / extruded curved walls (Milestone 4). Each fitted profile segment
# becomes one extruded face: a line extrudes to a plane, an arc to an analytic
# cylinder sector, a spline to an extruded-B-spline surface — replacing the fan
# of thin planar strips the tessellation shipped.
# --------------------------------------------------------------------------- #


def _arc_mid_point2(seg) -> np.ndarray:
    """2D midpoint ON the fitted arc, halfway along its traversal direction."""
    c, r = seg.center, seg.radius
    a0 = math.atan2(seg.p0[1] - c[1], seg.p0[0] - c[0])
    a1 = math.atan2(seg.p1[1] - c[1], seg.p1[0] - c[0])
    if seg.ccw:
        while a1 <= a0:
            a1 += 2.0 * math.pi
    else:
        while a1 >= a0:
            a1 -= 2.0 * math.pi
    am = 0.5 * (a0 + a1)
    return np.array([c[0] + r * math.cos(am), c[1] + r * math.sin(am)])


def _apply_sphere_ball_ops(solid, spheres, Part, progress, *, bbox_guard,
                           config: ConversionConfig | None = None,
                           mesh_tree=None, resolution=None) -> tuple:
    """Apply the analytic-sphere cut/fuse ops with a cost budget + per-op revert.

    Shared by both tiers. Each op is a boolean against ``solid`` (cost
    ~O(base_faces)); on a DENSE base a single op — plus its deep BOP re-check —
    can grind for tens of seconds, so the whole M3 pass can appear to hang
    ("spheres cleaned 7/8" stalling). When ``spheres × base_faces`` exceeds
    ``config.sphere_op_budget`` the batch is SKIPPED wholesale (caps stay
    faceted) — a graceful per-feature degradation that never costs the watertight
    solid or the other analytic features. Otherwise every op goes through
    ``_try_boolean_step`` so a bad/slow-to-fail sphere reverts JUST itself and the
    rest of the reconstruction is kept analytic. Returns ``(solid, built)``.
    """
    if not spheres:
        return solid, 0
    budget = config.sphere_op_budget if config is not None else None
    if budget is not None:
        try:
            base_faces = len(solid.Faces)
        except Exception:  # noqa: BLE001
            base_faces = 0
        cost = len(spheres) * base_faces
        if base_faces and cost > budget:
            progress(f"  sphere ops skipped: cost {len(spheres)} spheres × "
                     f"{base_faces} faces = {cost:,} exceeds budget {budget:,} "
                     f"(domes/blends left faceted)")
            return solid, 0
    built = 0
    # RTAF-regression gate (task §2): a sphere op that makes the residual
    # tessellation WORSE — a mis-detected / bulging cap that the relaxed
    # shallow-cap volume guard now lets through, which fractures the surface into
    # more chains — is rolled back. Note this is a REGRESSION gate, not an
    # improvement gate: a legitimate low-coverage dome/dish (RMS-tight, tangent to
    # its flats) that trues up a small cap may leave the aggregate RTAF flat
    # (its area is tiny beside a part's dominant surface) yet is still correct
    # geometry to adopt. Requiring strict improvement wrongly reverted 4/5 real
    # port_cover caps; requiring only "no regression" keeps them. The per-op
    # validity + bbox guards remain the primary false-positive net.
    rtaf_gate = config is not None and getattr(config, "sphere_rtaf_gate", True)
    rtaf_before = None
    if rtaf_gate:
        try:
            rtaf_before = compute_rtaf(solid, config).get("rtaf")
        except Exception:  # noqa: BLE001
            rtaf_before = None
    for sph in spheres:
        candidate, ok = _try_boolean_step(
            solid, lambda s, sp=sph: _boolean_clean_sphere(s, sp, Part),
            max_bbox_growth=bbox_guard)
        if not ok:
            continue
        # Silhouette guard: a correct cap trues up a rounded corner or dome that
        # lies INSIDE the part's outline, so it can only move a bounding-box side
        # by its chordal sagitta (sub-0.1 mm). The relative 2% bbox guard admits
        # a 0.6 mm outward bulge on a 40 mm part (Skadis hook tip: +0.62 mm on
        # three sides at once), so also bound each side's growth absolutely.
        grow = _bbox_side_growth(solid, candidate)
        if grow > 0.1:
            # Allow the chordal sagitta of a coarse dome whose apex is no vertex.
            edge0 = None
            if resolution is not None:
                try:
                    edge0 = resolution.edge_for(sph.face_indices)
                except Exception:  # noqa: BLE001
                    edge0 = None
            sag = (edge0 * edge0) / (8.0 * float(sph.radius)) if edge0 else 0.0
            if grow > max(0.1, 2.0 * sag):
                progress(f"  sphere reverted: cap @ R={sph.radius:.1f} pushes the "
                         f"part outline out by {grow:.2f} mm")
                continue
        if mesh_tree is not None and config is not None:
            ok_f, dev, tol = _new_face_check(
                solid, candidate, mesh_tree, ("Sphere",), float(sph.radius),
                sph.center, 2.0 * float(sph.radius) + 2.0, config,
                feature_edge=(resolution.edge_for(sph.face_indices)
                              if resolution is not None else None))
            if not ok_f:
                progress(f"  sphere reverted: cap @ R={sph.radius:.1f} surface is "
                         f"{dev:.2f} mm off the input (> {tol:.2f})")
                continue
        # Local deviation guard (task §3): a bulging cap next to a fillet — the
        # exact port_cover/patton artifact — barely moves the global RTAF but
        # plants a surface mm off the mesh right at the cap. Revert any op whose
        # cap surface deviates from the input mesh more than the region did
        # before. The cap's affected ball is (center, ~radius); use a generous
        # pad so the whole cap + its rim is sampled.
        if mesh_tree is not None and config is not None:
            edge = None
            if resolution is not None:
                try:
                    edge = resolution.edge_for(sph.face_indices)
                except Exception:  # noqa: BLE001
                    edge = None
            reg_r = float(sph.radius) * 1.2 + (edge or 0.0)
            if not _local_deviation_ok(solid, candidate, mesh_tree, sph.center,
                                       reg_r, Part, config, edge=edge,
                                       feature_radius=float(sph.radius)):
                progress(f"  sphere reverted: local deviation worsened near "
                         f"cap @ R={sph.radius:.1f} (artifact guard)")
                continue
        if rtaf_gate and rtaf_before is not None:
            try:
                rtaf_after = compute_rtaf(candidate, config).get("rtaf")
            except Exception:  # noqa: BLE001
                rtaf_after = None
            if rtaf_after is not None and rtaf_after > rtaf_before + 1e-3:
                progress(f"  sphere reverted: RTAF {rtaf_before:.3f} -> "
                         f"{rtaf_after:.3f} (regressed)")
                continue
            if rtaf_after is not None:
                rtaf_before = rtaf_after
        solid = candidate
        built += 1
    return solid, built


def _apply_swept_lens_ops(solid, profiles: list[SweptProfile], Part, progress,
                          max_ops: int = 200, config: ConversionConfig | None = None,
                          mesh_tree=None, resolution=None) -> tuple:
    """Apply one boolean lens op per fitted swept-arc segment to a valid solid.

    Shared by both tiers: the sew tier runs it on the closed reconstructed
    solid, the boolean tier on the faceted base. Cut for concave walls, guarded
    fuse for convex; every op goes through ``_try_boolean_step`` so a bad lens
    reverts and can never cost watertightness. Wide arcs are skipped (their
    chord<->arc lens grows fat enough to reach unrelated geometry), as is
    anything beyond the op budget on pathological meshes.

    Cost budget (M4 gear regression): each op is a boolean against the current
    solid, cost ~O(faces); the whole batch is O(distinct_arcs × faces). When that
    product exceeds ``config.swept_op_budget`` the batch is SKIPPED wholesale
    (walls stay faceted) rather than grinding for minutes — the repeated-arc
    guard already drops gear-tooth profiles, this catches any residual blow-up.

    Returns ``(solid, arc_ops_attempted, arc_ops_succeeded, walls_built)`` —
    ``walls_built`` is the number of distinct swept-wall PROFILES that had at
    least one arc lens op succeed, so it is commensurable with the detected wall
    count (one wall can span several arc ops; the arc-success count is not).
    """
    try:
        bb0 = solid.BoundBox
        bounds0 = (bb0.XMin, bb0.YMin, bb0.ZMin, bb0.XMax, bb0.YMax, bb0.ZMax)
    except Exception:  # noqa: BLE001
        bounds0 = None

    def guarded(s, p, g, deep):
        candidate = _boolean_clean_swept(s, p, g, Part)
        # Bounding-box guard: a lens op trues an existing wall, so it can never
        # legitimately grow the part beyond the chord-sagitta scale. A fuse
        # whose material-side classification was wrong bulges outward instead —
        # a valid solid the volume guard alone can miss on fat lenses.
        if bounds0 is not None:
            bb = candidate.BoundBox
            grow = max(bounds0[0] - bb.XMin, bounds0[1] - bb.YMin,
                       bounds0[2] - bb.ZMin, bb.XMax - bounds0[3],
                       bb.YMax - bounds0[4], bb.ZMax - bounds0[5])
            if grow > 0.2:
                raise ValueError(f"swept lens op rejected: bbox grew {grow:.2f} mm")
        # New-face guard: the arc surface this lens planted must lie on the input
        # mesh (a mis-fit / mis-classified arc keeps the solid valid and inside
        # the bbox). Judged on the op's OWN face, not the region, so existing
        # error nearby can neither hide a bad arc nor veto a good one.
        if mesh_tree is not None and config is not None:
            lo, hi = _seg_range(p, g)
            ctr = p.point3d(_arc_mid_point2(g)) + 0.5 * (lo + hi) * p.axis
            reach = float(g.radius) + 0.5 * (hi - lo) + 5.0
            ok_f, dev, tol = _new_face_check(
                s, candidate, mesh_tree, ("Cylinder", "SurfaceOfExtrusion"),
                float(g.radius), ctr, reach, config,
                feature_edge=(resolution.edge_for(p.face_indices)
                              if resolution is not None else None))
            if not ok_f:
                progress(f"  swept arc reverted: R={g.radius:.2f} surface is {dev:.2f} mm "
                         f"off the input (> {tol:.2f})")
                raise ValueError("swept lens op rejected: new-face guard")
        if deep:
            _check_no_self_intersection(candidate)
        return candidate

    # Distinct arc ops (duplicate rails — the min/max copies of the same wall
    # profile — fit identical arcs; one op per distinct arc suffices).
    todo: list[tuple] = []
    seen: set[tuple] = set()
    for prof in profiles:
        for seg in prof.segments:
            if seg.kind != "arc" or seg.outward is None:
                continue
            c3 = prof.point3d(seg.center)
            key = (tuple(np.round(c3, 2)), tuple(np.round(prof.axis, 2)),
                   round(float(seg.radius), 2),
                   round(math.degrees(_arc_span_rad(seg)), 0), bool(seg.outward))
            if key in seen:
                continue
            seen.add(key)
            todo.append((prof, seg))
    todo = todo[:max_ops]
    if not todo:
        return solid, 0, 0, 0

    # Cost budget: distinct_arcs × base_faces. Skip the whole batch when it would
    # grind (a gear's hundreds of tooth arcs on a dense base). The repeated-arc
    # guard in detect_swept_walls already drops the classic gear profile; this is
    # the belt-and-braces ceiling for any residual blow-up.
    budget = config.swept_op_budget if config is not None else None
    if budget is not None:
        try:
            base_faces = len(solid.Faces)
        except Exception:  # noqa: BLE001
            base_faces = 0
        cost = len(todo) * base_faces
        if base_faces and cost > budget:
            progress(f"  swept lens ops skipped: cost {len(todo)} arcs × "
                     f"{base_faces} faces = {cost:,} exceeds budget {budget:,} "
                     f"(walls left faceted)")
            return solid, len(todo), 0, 0

    def run(start_solid, deep):
        s = start_solid
        n_ok = 0
        walls_ok: set[int] = set()   # distinct profiles with >= 1 arc built
        for prof, seg in todo:
            s, ok = _try_boolean_step(
                s, lambda cur, p=prof, g=seg: guarded(cur, p, g, deep))
            n_ok += ok
            if ok:
                walls_ok.add(id(prof))
        return s, n_ok, walls_ok

    # Fast pass with cheap per-op guards, then ONE deep BOP self-intersection
    # check of the final result: OCC booleans occasionally produce a shape that
    # passes isValid() in memory yet re-reads invalid from the exported STEP
    # (seen on a convex lens fuse). The deep check catches those, but at ~1 s a
    # call it must not run per op in the common case — so it runs per-op only
    # in the retry pass, and only when the fast pass's result fails it.
    baseline = solid.copy()
    # The deep gate is only informative when the BASE passes it: some meshes
    # arrive with (benign, tolerated) self-intersections that every candidate
    # would inherit, and rejecting on those would veto all ops. For such parts
    # the per-op isValid/bbox/volume guards plus the pipeline's export
    # re-validation remain the safety net.
    try:
        _check_no_self_intersection(baseline)
        base_clean = True
    except Exception:  # noqa: BLE001
        base_clean = False
    result, ok_count, walls_ok = run(solid, deep=False)
    if ok_count and base_clean:
        try:
            _check_no_self_intersection(result)
        except Exception:  # noqa: BLE001 - retry, filtering the offending op(s)
            progress("  swept result failed deep check; retrying with per-op checks")
            result, ok_count, walls_ok = run(baseline, deep=True)
    progress(f"  swept-wall arcs cleaned {ok_count}/{len(todo)}")
    # Return distinct WALLS built (not arc ops) as the success count, so the
    # reported ``swept_walls_built`` is commensurable with ``swept_walls_detected``
    # (a wall can span several arc lens ops; counting arcs made built > detected).
    return result, len(todo), ok_count, len(walls_ok)


def _check_no_self_intersection(shape) -> None:
    """Raise if OCC's BOP check reports a self-intersection.

    ``shape.check(True)`` reports several error classes; benign ones
    (TooSmallEdge, InvalidCurveOnSurface) occur even on solids that export and
    re-read perfectly, but a BOPAlgo SelfIntersect passes ``isValid()`` in
    memory and then re-reads INVALID from the exported STEP. Only the fatal
    class rejects.
    """
    try:
        shape.check(True)
    except Exception as exc:  # noqa: BLE001 - inspect the error classes
        if "SelfIntersect" in str(exc):
            raise ValueError("BOP check: self-intersection") from exc


def _arc_span_rad(seg) -> float:
    """Angular span (rad, positive) of a fitted arc segment."""
    c = seg.center
    a0 = math.atan2(seg.p0[1] - c[1], seg.p0[0] - c[0])
    a1 = math.atan2(seg.p1[1] - c[1], seg.p1[0] - c[0])
    if seg.ccw:
        while a1 <= a0:
            a1 += 2.0 * math.pi
        return a1 - a0
    while a1 >= a0:
        a1 -= 2.0 * math.pi
    return a0 - a1


def _annotate_profile(vertices, faces_sub, profile: SweptProfile, normals, areas) -> None:
    """Annotate each arc segment with its material side + facet coverage.

    ``outward``: the member facets' normals point away from the arc centre —
    a convex wall whose inscribed facets stop short of the true surface (fuse
    the sliver); ``False`` is a concave wall whose chords overshoot (cut).
    ``covered``: the segment's parametric rectangle (arc span x axial extent)
    is essentially fully covered by facet area; ``False`` means cutouts pierce
    the wall there and a fuse would bridge them (only cuts stay safe).
    """
    idx = np.asarray(profile.face_indices, dtype=int)
    if idx.size == 0:
        return
    cent = vertices[faces_sub[idx]].mean(axis=1)
    rel = cent - profile.origin
    c2 = np.column_stack((rel @ profile.e1, rel @ profile.e2))
    n2 = np.column_stack((normals[idx] @ profile.e1, normals[idx] @ profile.e2))
    n2n = np.linalg.norm(n2, axis=1)
    n2u = n2 / (n2n[:, None] + 1e-12)
    ar = areas[idx]
    extent = profile.axial_max - profile.axial_min
    # Axial coordinate of every facet vertex (0 at the min-axial rail).
    vax = (vertices[faces_sub[idx]] - profile.origin) @ profile.axis   # (n, 3)
    for seg in profile.segments:
        if seg.kind != "arc" or seg.radius <= 1e-9:
            continue
        c = seg.center
        span = _arc_span_rad(seg)
        a0 = math.atan2(seg.p0[1] - c[1], seg.p0[0] - c[0])
        d = c2 - c
        rho = np.linalg.norm(d, axis=1)
        ang = np.arctan2(d[:, 1], d[:, 0])
        off = (ang - a0) if seg.ccw else (a0 - ang)
        off = np.mod(off, 2.0 * math.pi)
        # Radial band capped by half the radius: a thin panel's two opposite
        # surfaces both project near the profile curve, and a loose band would
        # mix their (opposite) normals into a coin-flip classification.
        band = min(1.5, max(0.3, 0.5 * seg.radius))
        in_zone = (off <= span) & (np.abs(rho - seg.radius) <= band)
        radial = d / (rho[:, None] + 1e-12)
        align = np.sum(n2u * radial, axis=1)
        # An arc-band facet's normal is radial about the arc centre; tangent
        # wall facets near the join and opposite-side panel facets are not.
        mask = in_zone & (np.abs(align) > 0.8) & (n2n > 0.3)
        if mask.sum() < 1:
            seg.outward = None
            continue
        mean_align = float(np.mean(align[mask]))
        if abs(mean_align) < 0.6:
            # Mixed population (both material sides in the band): unsafe.
            seg.outward = None
            continue
        seg.outward = bool(mean_align > 0)
        # The arc's own axial range, from its facets (see ProfileSegment.ax_lo).
        zone_ax = vax[in_zone]
        lo = max(0.0, float(zone_ax.min()))
        hi = min(extent, float(zone_ax.max()))
        if hi - lo > 1e-6:
            seg.ax_lo, seg.ax_hi = lo, hi
        seg_extent = _seg_extent(profile, seg)
        expected = span * seg.radius * seg_extent
        seg.covered = bool(expected > 1e-9
                           and float(ar[in_zone].sum()) >= 0.8 * expected)


def _seg_range(profile: SweptProfile, seg) -> tuple[float, float]:
    """The segment's axial range (profile coordinate), defaulting to the profile."""
    lo = getattr(seg, "ax_lo", None)
    hi = getattr(seg, "ax_hi", None)
    if lo is None or hi is None:
        return 0.0, float(profile.axial_max - profile.axial_min)
    return float(lo), float(hi)


def _seg_extent(profile: SweptProfile, seg) -> float:
    lo, hi = _seg_range(profile, seg)
    return hi - lo


def _detect_gears(vertices, faces, config: ConversionConfig, progress):
    """Detect gear / whole-outline extrusion profiles on the FULL mesh (M5.3).

    Runs swept detection on the whole (un-claimed) mesh so the gear's outer tooth
    ring is found as ONE region — the ladder's claimed-subset swept pass fragments
    it (removing the coaxial hub cylinders/cones breaks the outline's smooth
    chain). Returns only ``whole_extrusion``-flagged profiles (a repeated-arc
    region wrapping the axis). Best-effort; [] on any failure."""
    if not (config.detect_swept_walls and getattr(config, "reconstruct_gears", True)):
        return []
    try:
        resolution = mesh_resolution(vertices, faces, config)
        regions = segment_planar(vertices, faces, config)
        sweeps = segment_swept_walls(vertices, faces, set(), regions, config)
        profiles = detect_swept_walls(vertices, faces, sweeps, config, resolution)
    except Exception as exc:  # noqa: BLE001 - gear detection is best-effort
        progress(f"Gear detection skipped ({exc})")
        return []
    gears = [p for p in profiles if getattr(p, "whole_extrusion", False)]
    if gears:
        progress(f"Found {len(gears)} gear/whole-outline profile(s) "
                 f"({', '.join(str(len(p.segments)) + ' segs' for p in gears)})")
    return gears


def _fit_swepts(vertices, faces_sub, regions, config: ConversionConfig, progress):
    """Detect + fit + annotate swept walls on an (unclaimed) face subset.

    Best-effort: any failure returns no profiles and leaves the strips faceted.
    """
    if not config.detect_swept_walls:
        return []
    try:
        resolution = mesh_resolution(vertices, faces_sub, config)
        sweeps = segment_swept_walls(vertices, faces_sub, set(), regions, config)
        profiles = detect_swept_walls(vertices, faces_sub, sweeps, config, resolution)
        normals, areas = face_normals_and_areas(vertices, faces_sub)
        for pr in profiles:
            _annotate_profile(vertices, faces_sub, pr, normals, areas)
    except Exception as exc:  # noqa: BLE001 - swept detection is best-effort
        progress(f"Swept-wall detection skipped ({exc})")
        return []
    if profiles:
        snaps = sum(p.tangency_snaps for p in profiles)
        arcs = sum(p.n_arcs for p in profiles)
        progress(f"Found {len(profiles)} swept wall(s) "
                 f"({arcs} arc segment(s), {snaps} tangency-snapped joins)")
    return profiles


def _swept_arc_lens_tool(profile: SweptProfile, seg, Part, pad: float):
    """Boolean tool for one swept arc segment: the chord<->arc lens, extruded.

    The lens is the 2D region between the arc (pushed out by a cut-eps so the
    surface clears the on-circle vertices instead of pinching them) and its full
    chord, lifted to 3D and extruded along the sweep axis over the wall's axial
    extent (+/- ``pad``). Material-side logic (design §4 boolean pattern):

    - Convex wall (facets inscribed): material stops at the chords; FUSING the
      lens adds the sliver up to the true curve. The part of the lens between
      the big chord and the faceted surface already overlaps material — a fuse
      is idempotent there.
    - Concave wall (chords overshoot): the sliver between the faceted surface
      and the true curve is excess material; CUTTING the lens removes exactly
      it. The rest of the lens is void, where a cut is a no-op.
    """
    R = float(seg.radius)
    eps = _clean_cut_eps(R)
    scale = (R + eps) / R
    c2 = seg.center
    p0s = c2 + (seg.p0 - c2) * scale
    p1s = c2 + (seg.p1 - c2) * scale
    pms = c2 + (_arc_mid_point2(seg) - c2) * scale
    axis = profile.axis
    lo, hi = _seg_range(profile, seg)
    shift = (lo - pad) * axis
    P0 = profile.point3d(p0s) + shift
    P1 = profile.point3d(p1s) + shift
    Pm = profile.point3d(pms) + shift
    chord = Part.makeLine(_vec(P0), _vec(P1))
    arc = Part.Arc(_vec(P1), _vec(Pm), _vec(P0)).toShape()
    wire = Part.Wire([chord, arc])
    face = Part.Face(wire)
    return face.extrude(_vec(axis * ((hi - lo) + 2.0 * pad)))


def _guarded_cut(solid, tool, max_removed_frac: float = 0.5):
    """Cut a tool, but refuse if it would remove a large share of the tool.

    A correct swept-lens cut removes only the thin sagitta sliver between the
    faceted wall and the true curve — a small fraction of the lens volume. A
    mis-fitted lens that lands inside solid material would remove ~its whole
    volume; that would silently carve the part while staying a valid solid, so
    validity checks alone cannot catch it.
    """
    cut = solid.cut(tool)
    removed = solid.Volume - cut.Volume
    if removed > max_removed_frac * tool.Volume:
        raise ValueError(
            f"swept lens cut rejected: would remove {removed:.2f} of the tool's "
            f"{tool.Volume:.2f} volume (mis-fitted profile)")
    # Collapse guard: a local cut can only remove a bounded share of the tool, so
    # it must never carve away most of the WHOLE part. A degenerate boolean can
    # return a valid-but-tiny fragment (seen on gridfinity_base_lid: a cap op left
    # a 6mm cube from a 210mm plate) whose small `removed` slips past the check
    # above. Reject any cut that removes more than 30% of the solid's volume.
    if removed > 0.30 * solid.Volume:
        raise ValueError(
            f"cut rejected: would remove {removed:.2f} of the part's "
            f"{solid.Volume:.2f} volume (degenerate boolean / part collapse)")
    return cut


def _swept_arc_cylinder_tool(profile: SweptProfile, seg, Part, pad: float):
    """Boolean tool for a wide (>178 deg) swept arc: the full cylinder.

    A wall-end bead (rounded free edge of a thin wall) or a rounded groove
    wraps more than half the circle, so the chord<->arc lens degenerates; the
    full cylinder at the fitted centre is the natural tool — exactly the
    hole/boss treatment, with the axis being the sweep direction.
    """
    R = float(seg.radius) + _clean_cut_eps(float(seg.radius))
    axis = profile.axis
    lo, hi = _seg_range(profile, seg)
    base = profile.point3d(seg.center) + (lo - pad) * axis
    return Part.makeCylinder(R, float((hi - lo) + 2.0 * pad), _vec(base), _vec(axis))


def _boolean_clean_swept(solid, profile: SweptProfile, seg, Part):
    """Replace one faceted swept-arc wall band with the analytic surface via a
    boolean op: a chord<->arc lens for partial arcs, the full cylinder for
    beads/grooves wrapping more than half the circle. Cut for concave walls,
    guarded fuse for convex."""
    wide = _arc_span_rad(seg) > math.radians(178.0)
    if seg.outward:
        if not seg.covered:
            raise ValueError("swept fuse skipped: wall pierced by cutouts")
        if wide:
            # Rounded wall-end bead: fuse the full cylinder over the exact
            # extent. Coarse beads add up to ~a third of the tool (polygon-to-
            # circle sliver), so the guard is looser than the lens's.
            tool = _swept_arc_cylinder_tool(profile, seg, Part, pad=0.0)
            return _guarded_fuse(solid, tool, max_added_frac=0.45)
        tool = _swept_arc_lens_tool(profile, seg, Part, pad=0.0)
        # A correct fuse adds only the sagitta sliver (~4-15% of the lens even
        # on coarse 3-chord arcs); a mis-classified convex wall would add most
        # of the lens, so the cap is deliberately tight.
        return _guarded_fuse(solid, tool, max_added_frac=0.25)
    pad = _cut_pad(profile.axial_max - profile.axial_min)
    if wide:
        # Rounded groove / slot end: cut the full cylinder, like a bore.
        tool = _swept_arc_cylinder_tool(profile, seg, Part, pad=pad)
        return _guarded_cut(solid, tool, max_removed_frac=0.6)
    tool = _swept_arc_lens_tool(profile, seg, Part, pad=pad)
    return _guarded_cut(solid, tool, max_removed_frac=0.5)


# --------------------------------------------------------------------------- #
# Gear / whole-outline extrusion (M5.3). A repeated-arc CLOSED profile centered
# on the axis (a gear cross-section, a splined shaft) is built as ONE closed
# Part.Wire from the whole outline -> Face -> extrude -> ONE guarded fuse. O(base)
# once, not O(arcs × base). The central bore is cut afterwards (ladder
# discipline). Same trusted primitive chain as the swept-wall lens ops.
# --------------------------------------------------------------------------- #


def _gear_profile_wire(profile: SweptProfile, Part, config: ConversionConfig):
    """Build the closed gear outline as one flat ``Part.Wire`` from its outline
    loop (design §2, M5.3).

    Uses ``profile.outline_loop`` — the region's outer mesh boundary as an ordered
    closed 3D polyline — flattened onto the min-axial plane (each loop vertex
    projected to a common axial height so the profile is planar) and built as one
    closed polygon wire. This is robust where the fitted 2D segments are
    fragmented by decimation: a mesh boundary loop is closed by construction.
    Returns the wire or ``None``."""
    loop = getattr(profile, "outline_loop", None)
    if loop is None or len(loop) < 8:
        return None
    axis = np.asarray(profile.axis, float)
    axis = axis / (np.linalg.norm(axis) or 1.0)
    loop = np.asarray(loop, float)
    # Flatten onto a common axial plane (the min-axial height) so the outline is
    # planar — the teeth outline weaves slightly in axial height on the mesh.
    z0 = float((loop @ axis).min())
    flat = loop - ((loop @ axis) - z0)[:, None] * axis
    # Drop consecutive near-duplicate points that break the wire builders, and
    # thin the loop: a decimated tooth boundary has ~1600 weaving vertices, which
    # (a) a B-spline over-fits into a SELF-INTERSECTING curve and (b) make the
    # boolean of the extruded polygon against the base expensive. Keep points
    # spaced by a minimum chord — enough to preserve the tooth shape while
    # bounding the vertex count (and thus the boolean cost).
    span = float(np.linalg.norm(flat.max(axis=0) - flat.min(axis=0)))
    min_chord = max(0.15, 0.01 * span)
    pts = [flat[0]]
    for p in flat[1:]:
        if float(np.linalg.norm(p - pts[-1])) > min_chord:
            pts.append(p)
    if len(pts) < 8:
        return None
    verts = [_vec(p) for p in pts]
    closed_verts = verts + [verts[0]] if (verts[0] - verts[-1]).Length > 1e-6 else verts

    def _tool_is_sane(w):
        """A wire is usable only if its extruded tool is a single clean solid —
        a self-intersecting outline extrudes to a degenerate solid that collapses
        the fuse."""
        try:
            face = Part.Face(w)
            if not face.isValid() or face.Area <= 1e-6:
                return False
            axis = np.asarray(profile.axis, float)
            axis = axis / (np.linalg.norm(axis) or 1.0)
            tool = face.extrude(_vec(axis * (profile.axial_max - profile.axial_min)))
            sols = getattr(tool, "Solids", [])
            return len(sols) == 1 and sols[0].isValid() and tool.Volume > 1e-6
        except Exception:  # noqa: BLE001
            return False

    # Prefer a smooth closed B-spline through the THINNED outline (few enough
    # points not to self-intersect) — its lateral faces are non-planar, so the
    # gear teeth stop reading as residual tessellation. Fall back to the closed
    # polygon (always watertight) if the spline's extruded tool isn't a clean
    # solid. Either way the fuse recomputes the analytic intersection.
    if getattr(config, "gear_flanks_as_spline", True) and len(verts) >= 8:
        try:
            bs = Part.BSplineCurve()
            bs.interpolate(Points=verts, PeriodicFlag=True)
            w = Part.Wire(bs.toShape())
            if w.isValid() and w.isClosed() and _tool_is_sane(w):
                return w
        except Exception:  # noqa: BLE001 - fall back to polygon
            pass
    try:
        wire = Part.makePolygon(closed_verts)
    except Exception:  # noqa: BLE001
        return None
    if not wire.isValid() or not wire.isClosed() or not _tool_is_sane(wire):
        return None
    return wire


def _boolean_clean_gear(solid, profile: SweptProfile, Part, config: ConversionConfig):
    """Build the whole gear outline as one extruded solid and fuse it (design §2).

    Closed wire from the full cross-section -> Face -> extrude along the sweep
    axis over the profile's axial extent -> ONE guarded fuse. Wire/face isValid
    prechecks and the guarded fuse (with the bbox/collapse nets in _try_boolean_
    step) revert wholesale on any doubt. The central bore is a separately-detected
    cylinder cut AFTER this fuse (ladder discipline), so it is not filled here."""
    wire = _gear_profile_wire(profile, Part, config)
    if wire is None:
        raise ValueError("gear outline wire not closed/valid")
    face = Part.Face(wire)
    if not face.isValid() or face.Area <= 0.0:
        raise ValueError("gear outline face invalid")
    extent = profile.axial_max - profile.axial_min
    if extent <= 1e-6:
        raise ValueError("gear extrusion extent degenerate")
    tool = face.extrude(_vec(np.asarray(profile.axis, float) * extent))
    if not getattr(tool, "Solids", []):
        raise ValueError("gear extrusion is not a solid")
    # The gear outline is the part's own cross-section, so fusing it mostly
    # overlaps existing material and only trues up the faceted tooth flanks; a
    # generous added-volume ceiling admits the sliver between the inscribed facet
    # polygon and the true outline without letting a mis-fit outline bulge out.
    return _guarded_fuse(solid, tool, max_added_frac=0.5)


def _apply_gear_extrusions(solid, profiles, Part, progress, *, bbox_guard, config):
    """Fuse each whole-outline (gear) profile via one guarded boolean.

    Returns ``(solid, attempted, built)``. Each op reverts on invalidity /
    bbox growth / collapse (per-feature revert discipline) AND on RTAF regression
    (a gear fuse that doesn't reduce residual tessellation — e.g. a polygon
    outline no smoother than the mesh teeth — is rolled back so the op can never
    make the part worse). A profile whose segment count exceeds the ceiling is
    skipped (left faceted)."""
    todo = [p for p in profiles if getattr(p, "whole_extrusion", False)]
    if not todo:
        return solid, 0, 0
    # Cost budget: each whole-outline fuse is a boolean against the base solid,
    # cost ~O(base_faces); attempt the FEW largest-extent outlines only, capped so
    # a many-region gear can't grind past the time budget (a fuse that doesn't
    # improve RTAF reverts anyway).
    todo = sorted(todo, key=lambda p: -(p.axial_max - p.axial_min))[:config.gear_max_ops]
    built = 0
    try:
        rtaf_before = compute_rtaf(solid, config).get("rtaf")
    except Exception:  # noqa: BLE001
        rtaf_before = None
    for prof in todo:
        if len(prof.segments) > config.gear_max_profile_segments:
            progress(f"  gear outline skipped: {len(prof.segments)} segments "
                     f"> ceiling {config.gear_max_profile_segments}")
            continue
        # Cheap pre-check: only a SMOOTH (B-spline) outline can lower RTAF — a
        # polygon outline is itself faceted, so its (expensive) fuse would revert
        # on the RTAF gate anyway. Build the wire once; if it isn't a single
        # smooth edge, skip the fuse (saves an O(base_faces) boolean per gear).
        wire = _gear_profile_wire(prof, Part, config)
        if wire is None:
            continue
        smooth = (len(wire.Edges) <= 2
                  and all("BSpline" in e.Curve.TypeId or "Circle" in e.Curve.TypeId
                          for e in wire.Edges))
        if not smooth:
            progress("  gear outline skipped: only a faceted (polygon) wire builds "
                     "— a fuse would not lower RTAF")
            continue
        candidate, ok = _try_boolean_step(
            solid, lambda s, p=prof: _boolean_clean_gear(s, p, Part, config),
            max_bbox_growth=bbox_guard)
        if not ok:
            continue
        if rtaf_before is not None:
            try:
                rtaf_after = compute_rtaf(candidate, config).get("rtaf")
            except Exception:  # noqa: BLE001
                rtaf_after = None
            if rtaf_after is not None and rtaf_after > rtaf_before + 1e-3:
                progress(f"  gear reverted: RTAF {rtaf_before:.3f} -> "
                         f"{rtaf_after:.3f} (no improvement)")
                continue
            if rtaf_after is not None:
                rtaf_before = rtaf_after
        solid = candidate
        built += 1
    progress(f"  gear whole-outline extrusions built {built}/{len(todo)}")
    return solid, len(todo), built


def _freeform_sheet_surface(sheet, Part):
    """Approximate a freeform sheet's (u,v) grid to a ``Part.BSplineSurface``.

    C1 / degree-3 with centripetal parametrisation — the robust regime: C2 /
    degree-5 explodes catastrophically on mesh-sampled (noisy) grids (poles
    blow up, deviation → millions). Tightens the tolerance progressively and
    REJECTS a fit whose pole count saturates near the grid size (a signal the
    approximation couldn't hit tolerance and merely interpolated mesh noise).
    Also rejects a fit whose max deviation to the region facets exceeds the
    sheet's resolution-scaled tolerance. Returns the surface or ``None``.
    """
    import FreeCAD  # type: ignore

    ng = sheet.grid.shape[0]
    pts = [[FreeCAD.Vector(*sheet.grid[i, j]) for j in range(sheet.grid.shape[1])]
           for i in range(ng)]
    surf = None
    for tol in (sheet.dev_tol, 2.0 * sheet.dev_tol, 4.0 * sheet.dev_tol):
        cand = Part.BSplineSurface()
        try:
            cand.approximate(Points=pts, DegMin=3, DegMax=3, Tolerance=float(tol),
                             Continuity=1, ParamType="Centripetal")
        except Exception:  # noqa: BLE001 - OCC "Surface not done" etc.
            continue
        if cand.NbUPoles >= ng - 1 or cand.NbVPoles >= ng - 1:
            continue  # pole saturation — interpolated, not approximated
        surf = cand
        break
    if surf is None:
        return None
    return surf


def _sheet_is_buildable(sheet, config, Part) -> bool:
    """True if a freeform sheet's UNDIVIDED B-spline fit lands within tolerance on
    the real facets — i.e. it will actually build (not merely claim). Used to gate
    the swept-pool pre-emption: a well-covered but high-deviation sheet must not
    steal swept facets it can't de-facet. Mirrors the build-time deviation gate in
    ``_apply_freeform_sheets`` (dev <= dev_tol * 1.5). Cheap: one B-spline
    approximate + a downsampled deviation, no boolean. Best-effort — any failure
    is treated as NOT buildable (don't claim), the conservative choice."""
    try:
        surf = _freeform_sheet_surface(sheet, Part)
        if surf is None:
            return False
        dev = _freeform_sheet_deviation(
            surf, sheet.grid, covered=getattr(sheet, "covered", None),
            sample_pts=getattr(sheet, "sample_pts", None))
        return dev is not None and dev <= sheet.dev_tol * 1.5
    except Exception:  # noqa: BLE001 - conservative: don't claim on any error
        return False


def _freeform_sheet_deviation(surf, grid, stride: int = 2, covered=None,
                              sample_pts=None) -> float:
    """Max distance from the region's real surface to the fitted B-spline sheet.

    Projects each ground-truth point onto the surface (nearest-parameter search)
    and returns the worst residual — how far the analytic sheet strays from the
    mesh it replaces.

    Ground truth priority:
    - ``sample_pts`` (the region's dense facet centroids) when supplied: the
      honest metric. The (u,v) grid — especially with an inpainted skirt —
      samples only sparse nodes and can hide a large between-node error, so a
      corner-wrapping region that is NOT a true height field fits its own grid
      nodes yet misses the real facets; scoring the dense centroids catches it.
    - else the grid cells, restricted to ``covered`` (real) cells if a mask is
      given (an inpainted cell has no ground truth to match)."""
    import FreeCAD  # type: ignore

    worst = 0.0
    if sample_pts is not None:
        for p in sample_pts:
            vp = FreeCAD.Vector(float(p[0]), float(p[1]), float(p[2]))
            try:
                u, v = surf.parameter(vp)
                q = surf.value(u, v)
                d = float((q - vp).Length)
            except Exception:  # noqa: BLE001
                continue
            if d > worst:
                worst = d
        return worst

    ng = grid.shape[0]
    for i in range(0, ng, stride):
        for j in range(0, ng, stride):
            if covered is not None and not covered[i, j]:
                continue
            p = FreeCAD.Vector(*grid[i, j])
            try:
                u, v = surf.parameter(p)
                q = surf.value(u, v)
                d = float((q - p).Length)
            except Exception:  # noqa: BLE001
                continue
            if d > worst:
                worst = d
    return worst


def _boolean_clean_freeform(solid, sheet, surf, Part, config=None):
    """Replace a faceted doubly-curved region with the analytic B-spline sheet
    via a guarded boolean, following the M4 cut/fuse pattern.

    The sheet is oversized (sampled slightly past the region footprint) so its
    boundary falls in empty space and the boolean itself clips it against the
    surrounding walls — no analytic-vs-mesh edge matching needed. The tool is
    the half-space on the +axis side of the sheet (extruded a bounding-diagonal
    along ``axis``); CUTTING it removes the faceted overshoot outside the true
    surface. A guarded fuse of the −axis half-space (clipped to the base
    footprint) would add the sliver in troughs, but the cut alone lands the
    analytic face and is the robust op; the caller adopts only if it validates
    and improves RTAF. Raises on any failure so ``_try_boolean_step`` reverts.
    """
    import FreeCAD  # type: ignore

    face = surf.toShape()
    if not face.isValid() or face.Area <= 0.0:
        raise ValueError("freeform sheet face invalid")
    bb = solid.BoundBox
    diag = math.sqrt(bb.XLength ** 2 + bb.YLength ** 2 + bb.ZLength ** 2) or 1.0
    axis = np.asarray(sheet.axis, float)
    axis = axis / (np.linalg.norm(axis) or 1.0)
    # Extrude only as deep as the faceted overshoot can be (the sheet's own sag
    # along the axis + a few deviation tolerances), never the part diagonal: a
    # full-diagonal half-space travels across open air and hollows out whatever
    # sits in the sheet's shadow (Deckelhalter: three posts 65 mm away lost 87%
    # of their cross-section to sheets on the opposite posts' end faces).
    tol_abs = float(getattr(config, "freeform_dev_tol_abs", 0.25)) if config else 0.25
    depth = min(diag, _sheet_sag(surf, axis) + max(2.0, 8.0 * tol_abs))
    tool = face.extrude(FreeCAD.Vector(*(axis * depth)))
    if not getattr(tool, "Solids", []):
        raise ValueError("freeform tool is not a solid")
    # Reject a self-intersecting / collapsed extrude tool BEFORE the (expensive)
    # cut. A sheet that curves too far under the extrude axis folds the prism onto
    # itself; the resulting tool is invalid or near-degenerate and its boolean
    # against a dense base grinds OCC for minutes (the usb_holder freeform P0
    # hang). A quick validity + prism-volume sanity check (the prism volume should
    # be ~ swept-face-area x diag; a self-intersecting collapse reads far smaller)
    # catches it cheaply so ``_try_boolean_step`` reverts instead of hanging.
    # Mirrors the identical guard in organic_region.boolean_clean_region.
    if not tool.isValid():
        raise ValueError("freeform tool self-intersects (invalid extrude)")
    expected_vol = float(face.Area) * float(depth)
    if expected_vol > 0 and tool.Volume < 0.25 * expected_vol:
        raise ValueError("freeform tool collapsed (wrapping extrude)")
    result = _maybe_isolated_cut(solid, tool, Part, config)   # timeout-guarded (P0)
    solids = getattr(result, "Solids", [])
    if len(solids) != 1 or not solids[0].isValid():
        raise ValueError("freeform cut did not yield one valid solid")
    # The cut only trims the faceted overshoot (sub-tolerance bulges) off the
    # true surface; removing more than a thin skin under the sheet means the
    # tool bit into real material.
    removed = float(solid.Volume) - float(result.Volume)
    skin = float(face.Area) * (2.0 * tol_abs + 0.5)
    if removed > skin:
        raise ValueError(f"freeform cut removed {removed:.0f} mm^3 "
                         f"(> {skin:.0f} skin allowance)")
    # The cut must actually plant the analytic sheet as B-spline face(s).
    n_before = sum(1 for f in solid.Faces if "BSpline" in f.Surface.TypeId)
    n_after = sum(1 for f in result.Faces if "BSpline" in f.Surface.TypeId)
    if n_after <= n_before:
        raise ValueError("freeform cut planted no B-spline face")
    return result


def _sheet_sag(surf, axis, n: int = 12) -> float:
    """Extent of a B-spline sheet along ``axis`` (sampled on an n x n UV grid)."""
    try:
        u0, u1, v0, v1 = surf.bounds()
        vals = []
        for i in range(n):
            for j in range(n):
                p = surf.value(u0 + (u1 - u0) * i / (n - 1), v0 + (v1 - v0) * j / (n - 1))
                vals.append(p.x * axis[0] + p.y * axis[1] + p.z * axis[2])
        return float(max(vals) - min(vals))
    except Exception:  # noqa: BLE001 - unknown sag: be generous but bounded
        return 5.0


def _refit_subsheet(vertices, faces, region, config, resolution):
    """Re-sample + wrap a split sub-region as a FreeformSheet (mirrors
    fit_freeform_sheets' per-region body). Returns the sheet or None."""
    ng = int(config.freeform_grid)
    sampled = sample_freeform_grid(vertices, faces, region, ng,
                                   inpaint=config.freeform_inpaint,
                                   return_mask=True)
    if sampled is None:
        return None
    grid, missing, covered = sampled
    if missing > config.freeform_max_missing:
        return None
    edge = resolution.edge_for(region.face_indices)
    dev_tol = max(config.freeform_dev_tol_abs, config.freeform_dev_tol_rel * edge)
    fa = np.array(region.face_indices, dtype=int)
    centroids = vertices[faces[fa]].mean(axis=1)
    if len(centroids) > 400:
        centroids = centroids[::int(np.ceil(len(centroids) / 400.0))]
    return FreeformSheet(
        grid=grid, axis=region.axis, face_indices=region.face_indices,
        area=region.area, curvature=region.curvature, foldover=region.foldover,
        missing=missing, dev_tol=dev_tol, covered=covered, sample_pts=centroids)


def _apply_freeform_sheets(solid, sheets, config, Part, progress,
                           vertices=None, faces=None, bore_guards=None):
    """Integrate freeform B-spline sheets into a valid solid, adopting each only
    when it validates, stays bbox-stable, and LOWERS the RTAF (never trades a
    faceted strip fan for something worse). Returns ``(solid, attempted, built)``.

    Every op goes through ``_try_boolean_step`` (reverts on invalidity), plus a
    per-op RTAF check: the whole point is de-faceting, so an op that doesn't
    reduce residual tessellation is rolled back. Bounded by a base-face cost
    ceiling (the boolean of a doubly-curved sheet is O(base_faces)).

    Build-time region splitting (task §1): when a sheet's fitted B-spline misses
    the real mesh (deviation gate fails), the region is bisected along its
    curvature ridge and each half re-sampled + re-fitted, up to
    ``freeform_max_split_depth`` levels. This lets a large cast surface that is
    locally — but not globally — a height field be represented by 2-4 sub-sheets
    instead of shipping faceted, using the true B-spline deviation as the trigger
    (a quadratic-residual trigger over-fires on gentle single bumps)."""
    if not sheets:
        return solid, 0, 0
    limit = config.freeform_max_base_faces
    try:
        base_faces = len(solid.Faces)
    except Exception:  # noqa: BLE001
        base_faces = 0
    if limit is not None and base_faces > limit:
        progress(f"  freeform sheets skipped: base {base_faces} faces > "
                 f"ceiling {limit} (left faceted)")
        return solid, len(sheets), 0
    can_split = (vertices is not None and faces is not None
                 and config.freeform_max_split_depth > 0)
    resolution = None
    if vertices is not None and faces is not None:
        try:
            resolution = mesh_resolution(vertices, faces, config)
        except Exception:  # noqa: BLE001
            resolution = None
    if can_split and resolution is None:
        can_split = False
    bbox_guard = config.boolean_max_bbox_growth
    built = 0
    attempted = 0
    # RTAF only changes after a *successful* op, so cache it and refresh on adopt
    # (compute_rtaf is O(faces·edges) — do not pay it per rejected attempt).
    try:
        rtaf_before = compute_rtaf(solid, config).get("rtaf")
    except Exception:  # noqa: BLE001
        rtaf_before = None
    # Work queue of (sheet, depth); largest-area first. A split pushes its two
    # sub-sheets back on at depth+1. ``freeform_max_ops`` caps the number of
    # actual BOOLEAN attempts (each is O(base_faces)) so a doomed part can't
    # grind for minutes; a split (pure numpy re-fit) does NOT consume that budget,
    # only a bounded fan-out via ``freeform_max_split_depth`` and the queue.
    boolean_ops = 0
    max_queue = config.freeform_max_ops * (2 ** config.freeform_max_split_depth + 1)
    queue = [(s, 0) for s in sorted(sheets, key=lambda s: -s.area)]
    processed = 0
    while queue and boolean_ops < config.freeform_max_ops and processed < max_queue:
        sheet, depth = queue.pop(0)
        processed += 1
        surf = _freeform_sheet_surface(sheet, Part)
        dev = None
        if surf is not None:
            dev = _freeform_sheet_deviation(
                surf, sheet.grid, covered=getattr(sheet, "covered", None),
                sample_pts=getattr(sheet, "sample_pts", None))
        if surf is None or dev > sheet.dev_tol * 1.5:
            # The single fit misses the mesh. Split the region and re-fit each
            # half (deviation-triggered, task §1) rather than shipping faceted.
            if can_split and depth < config.freeform_max_split_depth:
                from .segmentation import FreeformRegion, split_freeform_region
                region = FreeformRegion(
                    face_indices=list(sheet.face_indices), axis=sheet.axis,
                    e1=_axis_basis(sheet.axis)[0], e2=_axis_basis(sheet.axis)[1],
                    origin=np.array(vertices[faces[np.array(sheet.face_indices)]]
                                    .reshape(-1, 3).mean(axis=0)),
                    area=sheet.area, curvature=sheet.curvature,
                    foldover=sheet.foldover)
                subs = split_freeform_region(vertices, faces, region, config)
                new_sheets = [_refit_subsheet(vertices, faces, r, config, resolution)
                              for r in subs]
                new_sheets = [s for s in new_sheets if s is not None]
                if new_sheets:
                    progress(f"  freeform sheet split ({len(sheet.face_indices)} "
                             f"facets -> {len(new_sheets)} sub-sheets, dev "
                             f"{dev if dev is not None else float('nan'):.2f} mm)")
                    for s in sorted(new_sheets, key=lambda s: -s.area):
                        queue.append((s, depth + 1))
                    continue
            if dev is not None:
                progress(f"  freeform sheet rejected: deviation {dev:.2f} mm > "
                         f"tol {sheet.dev_tol:.2f} ({len(sheet.face_indices)} facets)")
            continue
        boolean_ops += 1
        attempted += 1
        candidate, ok = _try_boolean_step(
            solid,
            lambda s, sh=sheet, sf=surf: _boolean_clean_freeform(s, sh, sf, Part, config),
            max_bbox_growth=bbox_guard, bore_guards=bore_guards, Part=Part)
        if not ok:
            continue
        # RTAF-improvement gate: adopt only if the sheet actually de-facets.
        rtaf_after = None
        if rtaf_before is not None:
            try:
                rtaf_after = compute_rtaf(candidate, config).get("rtaf")
            except Exception:  # noqa: BLE001
                rtaf_after = None
            if rtaf_after is not None and rtaf_after >= rtaf_before - 1e-4:
                progress(f"  freeform sheet reverted: RTAF {rtaf_before:.3f} -> "
                         f"{rtaf_after:.3f} (no improvement)")
                continue
        # NOTE: freeform sheets are NOT re-checked by the local-deviation guard —
        # the pass already gates each fitted B-spline on its true surface-to-mesh
        # deviation (``_freeform_sheet_deviation`` vs ``sheet.dev_tol``) BEFORE the
        # boolean, so an off-mesh bulge is rejected up front. A redundant post-op
        # resample of the oversized sheet's boundary (which lands slightly past the
        # footprint by design) only produced false reverts. The guard is reserved
        # for spheres (no deviation gate) + organic regions (insurance).
        solid = candidate
        if rtaf_after is not None:
            rtaf_before = rtaf_after
        built += 1
        progress(f"  freeform sheet built ({len(sheet.face_indices)} facets, "
                 f"area {sheet.area:.0f}, dev {dev:.2f} mm)")
    return solid, attempted, built


def _apply_organic_regions(solid, vertices, faces, claimed, config, Part, progress,
                           bore_guards=None):
    """Rebuild residual organic regions as Catmull-Clark patch shells and integrate
    each by a guarded extrude+cut boolean (Candidate A, region-level).

    Runs on whatever the analytic + freeform passes left faceted: segments the
    unclaimed smooth facets into large organic regions (no height-field gate — that
    is what freeform already declined) and, for each, builds a bicubic patch shell
    and cuts it in. Adopts a region only when the boolean validates, stays
    bbox-stable, and LOWERS the RTAF (never trades a faceted region for something
    worse). Returns ``(solid, detected, built, details)``.

    Bounded by ``organic_region_max_ops`` boolean attempts and an
    ``organic_region_max_base_faces`` base-size ceiling (the boolean of a dense
    patch tool against a dense base is slow). Requires the optional remesher + OCC
    bindings; declines gracefully when unavailable (regions stay faceted)."""
    from .quadremesh import available as _remesh_available

    details: list[dict] = []
    if not config.organic_region_patches:
        return solid, 0, 0, details
    if not _remesh_available():
        progress("  organic regions: remesher unavailable — regions stay faceted")
        return solid, 0, 0, details
    try:
        base_faces = len(solid.Faces)
    except Exception:  # noqa: BLE001
        base_faces = 0
    limit = config.organic_region_max_base_faces
    if limit is not None and base_faces > limit:
        progress(f"  organic regions skipped: base {base_faces} faces > "
                 f"ceiling {limit} (left faceted)")
        return solid, 0, 0, details

    regions = segment_organic_regions(vertices, faces, claimed, config)
    if not regions:
        return solid, 0, 0, details
    progress(f"  organic regions: {len(regions)} residual region(s) "
             f"({sum(r.size for r in regions)} facets; sizes "
             f"{[r.size for r in regions[:6]]})")

    from . import organic_region as oreg

    try:
        rtaf_before = compute_rtaf(solid, config).get("rtaf")
    except Exception:  # noqa: BLE001
        rtaf_before = None
    resolution = None
    try:
        resolution = mesh_resolution(vertices, faces, config)
    except Exception:  # noqa: BLE001
        resolution = None
    bbox_guard = config.boolean_max_bbox_growth
    detected = len(regions)
    built = 0
    state = {"solid": solid, "rtaf": rtaf_before, "ops": 0}

    import time as _time
    pass_start = _time.monotonic()
    pass_budget = config.organic_pass_time_budget

    def _over_budget() -> bool:
        return (pass_budget is not None
                and _time.monotonic() - pass_start > pass_budget)

    def try_one(rg, label):
        """Build + dev-gate + boolean + RTAF-gate ONE region/chart against the
        current state. Returns ``(adopted, detail)``; mutates ``state`` on adopt.
        Shared by the single-region path and each chart of a multi-chart split."""
        surf, detail = oreg.build_region_surface(
            vertices, faces, rg, config, Part, on_progress=progress)
        if surf is None:
            return False, detail
        # Deviation gate: a surface that misses the real facets would distort the
        # part — do not pay the boolean. Tolerance is the max of an absolute floor,
        # an edge-scaled term (coarse-STL chord sagitta), and a fraction of the
        # region's diagonal (a resolution-honest ceiling on a large cast region,
        # mirroring the whole-body organic tier's 2%-of-diag gate).
        edge = (resolution.edge_for(rg.face_indices)
                if resolution is not None else 1.0)
        rdiag = detail.get("diag_mm", 0.0) or 0.0
        dev_tol = max(config.organic_region_dev_tol_abs,
                      config.organic_region_dev_tol_rel * edge,
                      config.organic_region_dev_tol_diag_frac * rdiag)
        detail["dev_tol_mm"] = round(dev_tol, 4)
        dev = detail.get("deviation_mm")
        if dev is not None and dev > dev_tol:
            detail["reason"] = (f"deviation {dev:.2f} mm > tol {dev_tol:.2f}")
            progress(f"  organic {label} rejected: deviation {dev:.2f} mm > tol "
                     f"{dev_tol:.2f} ({rg.size} facets)")
            return False, detail
        state["ops"] += 1
        candidate, ok = _try_boolean_step(
            state["solid"],
            lambda s, sf=surf, r=rg: oreg.boolean_clean_region(s, sf, r, Part, config),
            max_bbox_growth=bbox_guard, bore_guards=bore_guards, Part=Part)
        if not ok:
            detail["reason"] = "boolean invalid/bbox"
            progress(f"  organic {label} reverted: boolean invalid/bbox "
                     f"({rg.size} facets)")
            return False, detail
        rtaf_after = None
        if state["rtaf"] is not None:
            try:
                rtaf_after = compute_rtaf(candidate, config).get("rtaf")
            except Exception:  # noqa: BLE001
                rtaf_after = None
            if rtaf_after is not None and rtaf_after >= state["rtaf"] - 1e-4:
                detail["reason"] = "no RTAF improvement"
                progress(f"  organic {label} reverted: RTAF {state['rtaf']:.3f} -> "
                         f"{rtaf_after:.3f} (no improvement)")
                return False, detail
        # NOTE: organic regions already gate on the fitted surface's true
        # deviation from the mesh (the ``deviation_mm`` check above), so — like
        # freeform sheets — they are not re-checked by the local-deviation guard.
        # That guard is reserved for spheres, which have no deviation gate.
        state["solid"] = candidate
        if rtaf_after is not None:
            state["rtaf"] = rtaf_after
        detail["adopted"] = True
        detail["rtaf_after"] = rtaf_after
        progress(f"  organic {label} built ({rg.size} facets, "
                 f"{detail.get('poles')} B-spline poles, dev "
                 f"{detail.get('deviation_mm')} mm, RTAF -> {rtaf_after})")
        return True, detail

    def is_fold_decline(detail) -> bool:
        r = (detail.get("reason") or "").lower()
        return "fold" in r or "degenerate (u,v)" in r or "collapsed" in r

    for region in regions:
        if state["ops"] >= config.organic_region_max_ops:
            break
        if _over_budget():
            progress(f"  organic regions: time budget {pass_budget:g}s exceeded; "
                     "stopping (keeping current solid)")
            break
        adopted, detail = try_one(region, "region")
        if adopted:
            built += 1
            details.append(detail)
            continue
        # Multi-chart fallback: a WRAPPING region whose single-surface projection
        # folds (or squashes) is not one height field, but it decomposes into
        # connected single-sided charts that each ARE. Split it and cut each chart
        # in sequentially — the same guarded boolean, each revertable — so the
        # wrapping residual is de-faceted chart by chart instead of declining whole.
        details.append(detail)
        wrap = (config.organic_region_multichart
                and is_fold_decline(detail)
                and region.size >= config.organic_region_multichart_min_facets
                and region.foldover >= config.organic_region_multichart_min_foldover)
        if not wrap:
            if not detail.get("adopted"):
                progress(f"  organic region declined ({detail.get('reason')}, "
                         f"{region.size} facets)")
            continue
        charts = oreg.region_charts(vertices, faces, region, config)
        if not charts:
            progress(f"  organic region: no injective charts ({region.size} facets)")
            continue
        progress(f"  organic region: split into {len(charts)} chart(s) "
                 f"(sizes {[c.size for c in charts]})")
        chart_built = 0
        chart_detail: list[dict] = []
        for ci, chart in enumerate(charts):
            if state["ops"] >= config.organic_region_max_ops:
                break
            if _over_budget():
                progress(f"  organic regions: time budget {pass_budget:g}s "
                         "exceeded mid-charts; stopping")
                break
            cadopted, cdetail = try_one(chart, f"chart {ci + 1}/{len(charts)}")
            cdetail["chart_index"] = ci
            chart_detail.append(cdetail)
            if cadopted:
                chart_built += 1
        summary = {
            "region_facets": region.size,
            "reason": detail.get("reason"),
            "charts_total": len(charts),
            "charts_built": chart_built,
            "chart_detail": chart_detail,
            "adopted": chart_built > 0,
        }
        details.append(summary)
        if chart_built:
            built += 1
            progress(f"  organic region reconstructed via {chart_built}/"
                     f"{len(charts)} charts")
    return state["solid"], detected, built, details


def build_reconstructed_solid(
    vertices: np.ndarray,
    faces: np.ndarray,
    config: ConversionConfig,
    on_progress=None,
):
    """Reconstruct planar + cylindrical faces, sew them, return ``(shape, stats)``.

    Raises if no valid geometry can be built — the caller falls back to faceted.
    """
    import Part  # type: ignore

    def progress(msg: str) -> None:
        if on_progress is not None:
            on_progress(msg)

    progress("Detecting cylinders/holes")
    cylinders = detect_cylinders(vertices, faces, config)
    holes = sum(1 for c in cylinders if not c.outward)
    progress(f"Found {len(cylinders)} cylinders ({holes} holes)")
    cones = detect_cones(vertices, faces, cylinders, config)
    if cones:
        progress(f"Found {len(cones)} countersink cone(s)")
    claimed: set[int] = set()
    for cyl in cylinders:
        claimed.update(cyl.face_indices)
    for cone in cones:
        claimed.update(cone.face_indices)

    # Straight-edge fillets: partial-arc cylinder sections between two planes.
    # Detected here for reporting, but a partial-arc cylinder face does NOT sew
    # to the faceted band it replaces (its straight side edges don't coincide
    # with the neighbour planes), which would OPEN this sew-based shell. So in the
    # sew tier the fillet band is left to the normal planar/gap-fill path (its
    # arc rows build as thin planar faces, which sew). The analytic fillet
    # surface is delivered by the boolean-clean tier via cut/fuse (design §4:
    # "do NOT rely on sewing"), where a bad step reverts and stays watertight.
    fillets: list[Cylinder] = _detect_fillets(vertices, faces, claimed, config, progress)

    # Spheres (M3): domes + corner blends, after fillets and BEFORE swept walls.
    # A dome's facets are claimed here so the swept detector never fits doomed
    # lens ops to its latitude rows. The analytic sphere surface is delivered by
    # the boolean-clean tier (design §4: "do NOT rely on sewing"); in the sew
    # tier its strips build as thin planar faces (which sew), and the boolean
    # lens/ball ops below true them up on the closed solid.
    # DOME pass before swept (see the boolean tier for the dome/blend split).
    spheres: list[Sphere] = _detect_spheres(
        vertices, faces, claimed, config, progress, mode="dome")

    # Exact end-circles of the analytic faces, used to replace matching faceted
    # boundary loops so their edges coincide and sew.
    circles = _analytic_circles(cylinders, cones)

    # Segment the *remaining* facets into planar regions. Removing the cylinder
    # walls turns each hole into a clean inner boundary loop on its end faces.
    keep = [i for i in range(len(faces)) if i not in claimed]
    faces_sub = faces[keep]

    progress("Segmenting planar regions")
    regions = segment_planar(vertices, faces_sub, config)

    # Freeform B-spline sheets (Candidate B): residual doubly-curved height-field
    # regions, detected BEFORE swept walls so a doubly-curved shell's rows are
    # attributed to a sheet rather than mis-fit as constant-cross-section swept
    # strips. The double-curvature gate keeps single-curvature walls out, so this
    # never steals a legitimate sweep. Detection uses a snapshot ``claimed`` so
    # the sew tier still BUILDS + sews the strips (that closes the shell); once
    # the solid is closed and valid, the boolean sheet ops true them into one
    # analytic face — exactly how swept/sphere ops already work here. The swept
    # ops and freeform ops both run post-close, guarded and RTAF-gated, so a
    # region claimed by both simply keeps whichever op improves it and reverts
    # the other; no explicit hand-off is needed in this tier.
    # Snapshot the reliable analytic claim before the freeform/swept passes — the
    # region-level organic pass keys off it (see the boolean tier for the rationale).
    hard_claimed = set(claimed)
    freeform_sheets = []
    if config.fit_freeform_sheets:
        try:
            freeform_sheets = fit_freeform_sheets(vertices, faces, claimed, config)
        except Exception as exc:  # noqa: BLE001 - detection is best-effort
            progress(f"Freeform sheet detection skipped ({exc})")
            freeform_sheets = []
        if freeform_sheets:
            progress(f"Found {len(freeform_sheets)} freeform sheet region(s) "
                     f"({sum(len(s.face_indices) for s in freeform_sheets)} facets)")

    # Swept/extruded curved walls (M4): fit profiles for chains of thin strips
    # perpendicular to a common extrusion direction. The strips are still built
    # and sewn as before (their chordal edges are what closes the shell); once
    # the solid is closed and valid, each fitted arc segment is replaced by the
    # analytic surface via a boolean lens op below — booleans recompute the
    # intersection geometry, so no analytic-vs-chordal edge matching is needed.
    swept_profiles = _fit_swepts(vertices, faces_sub, regions, config, progress)
    # Claim swept facets (mapped to original indices), then the BLEND pass finds
    # corner blends on what's left — without stealing swept-wall corners.
    for prof in swept_profiles:
        claimed.update(keep[i] for i in prof.face_indices)
    blend_spheres = _detect_spheres(vertices, faces, claimed, config, progress,
                                    mode="blend")
    spheres = spheres + blend_spheres
    for s in blend_spheres:
        claimed.update(s.face_indices)

    progress(f"Building {len(regions):,} planar faces")
    occ_faces = []
    reconstructed = 0
    skipped = 0
    gap_rows: list[int] = []  # faces_sub rows we couldn't merge — emit faceted
    for region in regions:
        rows = region.face_indices  # rows into faces_sub
        if region.size < config.min_region_facets:
            skipped += region.size
            gap_rows.extend(rows)
            continue
        loops = extract_face_loops(vertices, faces_sub, region, config)
        if loops is None:
            skipped += region.size
            gap_rows.extend(rows)
            continue
        try:
            occ_faces.append(_planar_face(loops, circles, Part))
            reconstructed += 1
        except Exception:  # noqa: BLE001 - OCC raises bare RuntimeErrors
            skipped += region.size
            gap_rows.extend(rows)

    cyl_faces_ok = 0
    for cyl in cylinders:
        try:
            occ_faces.append(_cylinder_face(cyl, Part))
            cyl_faces_ok += 1
        except Exception:  # noqa: BLE001
            pass

    cone_faces_ok = 0
    for cone in cones:
        try:
            occ_faces.append(_cone_face(cone, Part))
            cone_faces_ok += 1
        except Exception:  # noqa: BLE001
            pass

    # Fillet faces are NOT built in the sew tier (they don't sew — see above);
    # the boolean-clean tier delivers them. Reported as detected only.
    fillet_faces_ok = 0

    # Gap-fill: patch the facets that couldn't be reconstructed so the shell has
    # no holes and sews watertight (manifold). Facets are grouped into connected
    # local patches (genuinely separate pockets stay separate — sharp edges
    # between them are preserved) and each patch is merged with removeSplitter,
    # so flat sub-regions inside a pocket still collapse to one face and only
    # real curvature stays faceted. Keeps the face count far below a fully
    # faceted solid, which is what made the naive per-triangle version hang.
    gap_faces = 0
    gap_patches = 0
    if config.fill_faceted_gaps and gap_rows:
        progress(f"Gap-filling {len(gap_rows):,} facets to close the solid")
        adjacency = build_edge_adjacency(faces_sub)
        neighbors: list[list[int]] = [[] for _ in range(len(faces_sub))]
        for incident in adjacency.values():
            for i in incident:
                for j in incident:
                    if i != j:
                        neighbors[i].append(j)
        components = _connected_components(gap_rows, neighbors)
        components.sort(key=len, reverse=True)
        sizes = [len(c) for c in components]
        progress(f"  {len(components):,} local patch(es); largest={sizes[:5]}")
        all_points = [_vec(p) for p in vertices]
        for idx, comp in enumerate(components):
            if len(comp) > 500:
                progress(f"  merging large patch {idx + 1}/{len(components)} "
                         f"({len(comp):,} facets)...")
            patch_faces = _faceted_faces(all_points, faces_sub[comp], Part)
            occ_faces.extend(patch_faces)
            gap_faces += len(patch_faces)
        gap_patches = len(components)
        progress(f"  gap patches merged to {gap_faces:,} faces "
                 f"(from {len(gap_rows):,} facets)")

    if not occ_faces:
        raise RuntimeError("no faces could be reconstructed")

    progress(f"Sewing {len(occ_faces):,} faces into a solid")
    shape, is_solid = _faces_to_solid(occ_faces, Part, config.sew_tolerance, on_progress)

    # Snapshot the freshly-sewn solid BEFORE any boolean truing ops (P0-3): the
    # ops below (swept lenses, sphere balls, freeform sheets) can leave a solid
    # that passes isValid() in memory yet re-reads invalid from the exported STEP
    # (the tweezer's sew-tier ball-fuse). If the post-op export round-trip fails,
    # we revert to this known-good pre-op solid rather than shipping an invalid
    # file — bringing the reconstructed tier to export-revalidation parity with
    # the boolean tier's back-off ladder.
    pre_ops_shape = shape.copy() if is_solid else None

    # Swept-wall lens ops (M4): on a closed, valid solid, replace each fitted
    # arc segment's chordal strip fan with the analytic surface via a boolean
    # cut/fuse. Every op reverts on invalidity, so this can only improve the
    # surface, never cost watertightness. Swept lens ops FIRST (the dominant win),
    # then sphere ball ops: a sphere fuse reshapes the wall geometry a later swept
    # lens op keys off, so doing spheres first can make the swept ops miss (seen
    # on the tweezer: 8 swept walls -> 0). Each op reverts on invalidity.
    # Hole-coverage gate (task §1b): protect round bores from chord-clipping by
    # the swept / freeform cuts below (same guard as the boolean tier).
    try:
        sew_bore_guards = _bore_guards(cylinders, Part)
    except Exception:  # noqa: BLE001
        sew_bore_guards = []
    swept_ops = 0
    swept_arcs_ok = 0
    swept_built = 0
    # Solid snapshots after each truing stage: if the final solid re-reads
    # invalid, fall back to the LATEST stage that still round-trips instead of
    # discarding every op (Deckelhalter: 68 good swept-wall arcs were thrown away
    # because a later stage broke the export).
    truing_checkpoints: list = []
    if is_solid and swept_profiles:
        shape, swept_ops, swept_arcs_ok, swept_built = _apply_swept_lens_ops(
            shape, swept_profiles, Part, progress, config=config)
        if swept_built:
            # Simplify a snapshot: the OCC call can corrupt its input in place.
            backup = shape.copy()
            simplified = _safe_remove_splitter(shape, Part)
            shape = simplified if _is_valid_solid(simplified) else backup
            shape, _slivers = _defeature_sliver_chains(shape, config, Part, progress)
            solids = getattr(shape, "Solids", [])
            is_solid = bool(solids) and solids[0].isValid()
            if is_solid:
                truing_checkpoints.append(("swept", shape.copy()))

    # Sphere ball ops carry the same bbox-growth guard as the boolean tier (P0-2):
    # a mis-fit corner-blend ball that bulges past the silhouette (the tweezer's
    # 3.7mm over-grow) is reverted here instead of shipping an off-dimension solid.
    sphere_ok = 0
    if is_solid and spheres:
        bbox_guard = config.boolean_max_bbox_growth
        sew_tree = (_mesh_kdtree(vertices, faces)
                    if getattr(config, "local_deviation_guard", True) else None)
        sew_res = None
        try:
            sew_res = mesh_resolution(vertices, faces, config)
        except Exception:  # noqa: BLE001
            sew_res = None
        shape, sphere_ok = _apply_sphere_ball_ops(
            shape, spheres, Part, progress, bbox_guard=bbox_guard, config=config,
            mesh_tree=sew_tree, resolution=sew_res)
        if sphere_ok:
            progress(f"  spheres cleaned {sphere_ok}/{len(spheres)}")
            solids = getattr(shape, "Solids", [])
            is_solid = bool(solids) and solids[0].isValid()
            if is_solid:
                truing_checkpoints.append(("spheres", shape.copy()))

    # Freeform B-spline sheets (Candidate B): last, on a valid closed solid.
    freeform_ops = 0
    freeform_ok = 0
    if is_solid and freeform_sheets:
        shape, freeform_ops, freeform_ok = _apply_freeform_sheets(
            shape, freeform_sheets, config, Part, progress,
            vertices=vertices, faces=faces, bore_guards=sew_bore_guards)
        if freeform_ok:
            backup = shape.copy()
            simplified = _safe_remove_splitter(shape, Part)
            shape = simplified if _is_valid_solid(simplified) else backup
            progress(f"  freeform sheets built {freeform_ok}/{freeform_ops}")
            solids = getattr(shape, "Solids", [])
            is_solid = bool(solids) and solids[0].isValid()
            if is_solid and config.organic_region_patches:
                truing_checkpoints.append(("freeform", shape.copy()))

    # Region-level Candidate A (see the boolean tier): rebuild the residual organic
    # region(s) the analytic + freeform passes left faceted as smooth B-spline
    # surfaces, integrated by the same guarded extrude+cut boolean. RTAF/bbox-gated,
    # strict rollback. Runs on the closed reconstructed solid.
    organic_regions_detected = 0
    organic_regions_built = 0
    organic_region_detail: list = []
    if config.organic_region_patches and is_solid:
        (shape, organic_regions_detected, organic_regions_built,
         organic_region_detail) = _apply_organic_regions(
            shape, vertices, faces, hard_claimed, config, Part, progress,
            bore_guards=sew_bore_guards)
        if organic_regions_built:
            backup = shape.copy()
            simplified = _safe_remove_splitter(shape, Part)
            shape = simplified if _is_valid_solid(simplified) else backup
            progress(f"  organic regions built {organic_regions_built}/"
                     f"{organic_regions_detected}")
            solids = getattr(shape, "Solids", [])
            is_solid = bool(solids) and solids[0].isValid()

    # Export round-trip re-validation with back-off (P0-3): if the truing ops
    # produced a solid that re-reads invalid from an exported STEP, revert to the
    # pre-op sewn solid (if it round-trips clean). This is the sew-tier analogue
    # of the boolean tier's decimation back-off ladder — a boolean op that passes
    # isValid() in memory but writes an invalid STEP (self-intersecting wires from
    # a ball fuse) must not ship. Only runs when ops actually modified the solid.
    export_revalidated = None
    ops_applied = bool(swept_built or sphere_ok or freeform_ok
                       or organic_regions_built)
    if (is_solid and ops_applied and pre_ops_shape is not None
            and config.revalidate_export):
        if not _reread_valid(shape, Part, progress):
            progress("  reconstructed solid re-reads INVALID after truing ops; "
                     "trying earlier stages")
            fallback = None
            for stage, snap in reversed(truing_checkpoints):
                if _reread_valid(snap, Part, progress):
                    fallback = (stage, snap)
                    break
            if fallback is not None:
                stage, shape = fallback
                progress(f"  kept truing ops up to the '{stage}' stage "
                         f"(later stages broke the export)")
                order = ("swept", "spheres", "freeform")
                if order.index(stage) < 2:
                    freeform_ops = freeform_ok = 0
                if order.index(stage) < 1:
                    sphere_ok = 0
                organic_regions_built = 0
                export_revalidated = True
                solids = getattr(shape, "Solids", [])
                is_solid = bool(solids) and solids[0].isValid()
            elif _reread_valid(pre_ops_shape, Part, progress):
                progress("  reverting to pre-op sewn solid")
                shape = pre_ops_shape
                swept_ops = swept_built = sphere_ok = 0
                freeform_ops = freeform_ok = 0
                export_revalidated = True
                solids = getattr(shape, "Solids", [])
                is_solid = bool(solids) and solids[0].isValid()
            else:
                # Even the pre-op solid doesn't round-trip; keep the truing result
                # (the pipeline's final revalidation will flag it) rather than
                # trading it for an equally-invalid solid with worse RTAF.
                export_revalidated = False
        else:
            export_revalidated = True

    stats = {
        "faces_in": int(len(faces)),
        "planar_faces": reconstructed,
        "cylinder_faces": cyl_faces_ok,
        "cone_faces": cone_faces_ok,
        "fillet_faces": fillet_faces_ok,
        "gap_faces": gap_faces,
        "gap_patches": gap_patches,
        "cylinders_detected": len(cylinders),
        "faces_out": reconstructed + cyl_faces_ok + cone_faces_ok
        + fillet_faces_ok + gap_faces,
        "cylinders": [c.as_dict() for c in cylinders],
        "cones_detected": len(cones),
        "cones": [c.as_dict() for c in cones],
        "fillets_detected": len(fillets),
        "fillets": [f.as_dict() for f in fillets],
        "fillet_radius_source": _radius_source_breakdown(fillets),
        "spheres_detected": len(spheres),
        "spheres_built": sphere_ok,
        "spheres": [s.as_dict() for s in spheres],
        "swept_walls_detected": len(swept_profiles),
        "swept_walls_built": swept_built,
        "swept_arc_ops": swept_ops,
        "swept_tangency_snaps": sum(p.tangency_snaps for p in swept_profiles),
        "swept_detail": [p.as_dict() for p in swept_profiles],
        "freeform_sheets_detected": len(freeform_sheets),
        "freeform_sheets_built": freeform_ok,
        "freeform_detail": [s.as_dict() for s in freeform_sheets],
        "organic_regions_detected": organic_regions_detected,
        "organic_regions_built": organic_regions_built,
        "organic_region_detail": organic_region_detail,
        "skipped_facets": skipped,
        "is_solid": is_solid,
    }
    if export_revalidated is not None:
        stats["export_revalidated"] = export_revalidated
    return shape, stats


def _radius_source_breakdown(fillets) -> dict:
    """Count of fillet radii derived from tangency vs free fit (QA reporting)."""
    out = {"tangency": 0, "fit": 0}
    for f in fillets:
        out[f.radius_source] = out.get(f.radius_source, 0) + 1
    return out


def _detect_fillets(vertices, faces, claimed: set, config: ConversionConfig, progress):
    """Detect straight-edge fillets (design §2, §3). Returns a list of fillet
    ``Cylinder`` objects; empty when ``detect_fillets`` is off or none found.

    Runs planar segmentation + smooth-band grouping on the unclaimed facets, then
    ``detect_fillets_straight`` on the ``band``-classed regions. Best-effort: any
    failure leaves the bands faceted (never raises)."""
    if not config.detect_fillets:
        return []
    try:
        resolution = mesh_resolution(vertices, faces, config)
        regions = segment_planar(vertices, faces, config)
        bands = segment_smooth_bands(vertices, faces, claimed, regions, config)
        n_band = sum(1 for b in bands if b.class_hint == "band")
        fillets = detect_fillets_straight(
            vertices, faces, bands, regions, set(claimed), config, resolution)
    except Exception as exc:  # noqa: BLE001 - fillet detection is best-effort
        progress(f"Fillet detection skipped ({exc})")
        return []
    if fillets:
        tan = sum(1 for f in fillets if f.radius_source == "tangency")
        progress(f"Found {len(fillets)} straight-edge fillet(s) "
                 f"({tan} tangency-snapped) from {n_band} band(s)")
    return fillets


def _detect_knurling(vertices, faces, cylinders, claimed: set,
                     config: ConversionConfig, progress):
    """Detect knurled bands (design §3, M5.1). Best-effort; never raises."""
    if not getattr(config, "detect_knurling", True):
        return []
    try:
        knurls = detect_knurling(vertices, faces, cylinders, claimed, config)
    except Exception as exc:  # noqa: BLE001 - knurl detection is best-effort
        progress(f"Knurl detection skipped ({exc})")
        return []
    if knurls:
        progress(f"Found {len(knurls)} knurled band(s) "
                 f"({', '.join(k.pattern for k in knurls)})")
    return knurls


def _detect_threads(vertices, faces, cylinders, claimed: set,
                    config: ConversionConfig, progress):
    """Detect threaded bands (design §1, M5.2). Best-effort; never raises."""
    if not getattr(config, "detect_threads", True):
        return []
    try:
        threads = detect_threads(vertices, faces, cylinders, claimed, config)
    except Exception as exc:  # noqa: BLE001 - thread detection is best-effort
        progress(f"Thread detection skipped ({exc})")
        return []
    if threads:
        kinds = ", ".join(("internal" if t.is_internal else "external")
                          for t in threads)
        progress(f"Found {len(threads)} thread(s) ({kinds}); "
                 f"pitch {', '.join(f'{t.pitch:.2f}' for t in threads)} mm")
    return threads


def _boolean_clean_thread(solid, thread: Thread, Part, **_):
    """Suppress a threaded band to its pitch-diameter cylinder (design §1).

    External thread (a bolt/cap-neck, material inside): FUSE a cylinder at the
    pitch radius over the band's extent to true up the crest micro-facets.
    Internal thread (a nut/cap bore, material outside): CUT a cylinder at the
    pitch radius to trim the crest ridges back to a clean bore wall. Same proven
    primitive chain as _boolean_clean_cylinder; metadata carries pitch/starts."""
    cyl = Cylinder(
        axis_point=np.asarray(thread.axis_point, float),
        axis_dir=np.asarray(thread.axis_dir, float),
        radius=float(thread.suppress_radius),
        axial_min=float(thread.axial_min),
        axial_max=float(thread.axial_max),
        rms=0.0, face_indices=list(thread.face_indices),
        outward=bool(thread.outward),
    )
    return _boolean_clean_cylinder(solid, cyl, Part)


def _boolean_clean_knurl(solid, knurl: KnurlBand, Part, **_):
    """Suppress a knurled band to its median-radius mid-surface cylinder.

    Reuses the proven cylinder cut/fuse: a grip knurl is a boss (material inside)
    so we FUSE a cylinder of the band's nominal (mid-surface) radius over its
    exact axial extent to true up the crest micro-facets into one clean wall; a
    knurled bore is a hole so we CUT. Same primitive chain as _boolean_clean_
    cylinder — the metadata (pattern/diameter) is what distinguishes it."""
    cyl = Cylinder(
        axis_point=np.asarray(knurl.axis_point, float),
        axis_dir=np.asarray(knurl.axis_dir, float),
        radius=float(knurl.suppress_radius),
        axial_min=float(knurl.axial_min),
        axial_max=float(knurl.axial_max),
        rms=0.0, face_indices=list(knurl.face_indices),
        outward=bool(knurl.outward),
    )
    return _boolean_clean_cylinder(solid, cyl, Part)


def _dedupe_spheres(spheres):
    """Merge spheres sharing a (centre, radius) — a fragmented cap found twice.

    Two spheres are the same when their centres coincide within a radius-scaled
    tolerance and their radii agree; the merged sphere keeps the union of their
    facets so its metadata (facet count / coverage) reflects the whole cap.
    """
    kept: list = []
    for s in spheres:
        merged = False
        for k in kept:
            rtol = 0.05 * max(s.radius, k.radius) + 0.2
            if (abs(s.radius - k.radius) <= rtol
                    and float(np.linalg.norm(np.asarray(s.center) - np.asarray(k.center)))
                    <= rtol):
                k.face_indices = sorted(set(k.face_indices) | set(s.face_indices))
                merged = True
                break
        if not merged:
            kept.append(s)
    return kept


def _detect_spheres(vertices, faces, claimed: set, config: ConversionConfig,
                    progress, mode: str = "all"):
    """Detect spherical caps/domes + corner blends (design §3, task §3).

    Two paths, run on the facets no cylinder/cone/fillet claimed:

    1. **Tessellated domes** (``mode`` in ``all``/``dome``) — a dome (a grille
       cap) shatters into many strips, none compact enough to read as a sphere
       alone. The cross-region sphere *consensus* clusters those strips by shared
       (centre, R) and fits one sphere to the union. Run BEFORE swept-wall fitting
       so the dome's facets are removed from the pool (otherwise M4 fits doomed
       lens ops to the latitude rows).
    2. **Compact caps/blends** (``mode`` in ``all``/``blend``) —
       ``segment_smooth_bands`` groups the residual curved strips; ``cap``/
       ``blend``-classed regions whose normals fan out fit one sphere each (corner
       blends get the tangency prior from their flats). Run AFTER swept-wall
       detection so a corner blend that is really part of a swept curved wall is
       claimed by the sweep first — otherwise the blend cannibalises the sweep's
       facets and drops swept walls (seen on drive_bay: 35 -> 28 built).

    Returns a list of ``Sphere`` objects; updates ``claimed`` in place. Best-
    effort: any failure leaves the regions faceted (never raises).
    """
    if not config.detect_spheres:
        return []
    dome_spheres: list[Sphere] = []
    try:
        resolution = mesh_resolution(vertices, faces, config)
        keep = [i for i in range(len(faces)) if i not in claimed]
        if not keep:
            return []
        faces_sub = faces[keep]
        regions = segment_planar(vertices, faces_sub, config)
        # Map sub-region facet rows back to original indices for claiming.
        def to_orig(sub_ids):
            return [keep[i] for i in sub_ids]

        spheres: list[Sphere] = []
        if mode in ("all", "dome"):
            # Dome consensus over ALL planar strips (candidate regions).
            candidate_regions = [r.face_indices for r in regions]
            dome_spheres, _dc = sphere_consensus_regions(
                vertices, faces_sub, candidate_regions, config, resolution)
            for sph in dome_spheres:
                sph.face_indices = to_orig(sph.face_indices)
                spheres.append(sph)
                claimed.update(sph.face_indices)

        if mode in ("all", "blend"):
            # Compact caps/blends over the residual strips.
            bands = segment_smooth_bands(vertices, faces_sub, set(), regions, config)
            cap_spheres = detect_spheres(
                vertices, faces_sub, bands, regions, set(), config, resolution)
            for sph in cap_spheres:
                sph.face_indices = to_orig(sph.face_indices)
                spheres.append(sph)
                claimed.update(sph.face_indices)

        # A single cap can fragment into >1 smooth band (an apex/seam split), so
        # two spheres of the same (centre, R) get built as identical redundant
        # balls. Merge them — the boolean op is idempotent but the extra op is
        # wasted time, and one analytic face reads cleaner than two.
        spheres = _dedupe_spheres(spheres)
    except Exception as exc:  # noqa: BLE001 - sphere detection is best-effort
        progress(f"Sphere detection skipped ({exc})")
        return []
    if spheres:
        domes = len(dome_spheres)
        tan = sum(1 for s in spheres if s.radius_source == "tangency")
        progress(f"Found {len(spheres)} sphere(s) "
                 f"({domes} dome(s) via consensus, {tan} tangency-snapped)")
    return spheres


def _safe_remove_splitter(shape, Part):
    """removeSplitter is an optimization (merge coplanar faces); never let a
    malformed edge/curve in a huge shell crash the whole reconstruction."""
    try:
        return shape.removeSplitter()
    except Exception:  # noqa: BLE001
        return shape


def _shell_from_faces(occ_faces, Part, progress):
    """Build a ``Part.Shell`` from a face list, flattening non-``Face`` entries.

    The fast path is a single ``Part.Shell(occ_faces)``. But if any entry is a
    ``Compound`` or ``Shell`` rather than a bare ``Face`` — one can leak from a
    gap-fill patch whose ``removeSplitter`` merged its facets into a compound —
    the bulk call throws ``TopoDS_UnCompatibleShapes`` (``TopoDS_Builder::Add``),
    which previously aborted reconstruction entirely and dropped the whole part
    to a fully-faceted fallback (double_4u: 3,262 faces, 0% analytic surfaces,
    43% RTAF — P1-1). ``TopoDS_Builder::Add`` only accepts ``Face`` shapes, so
    explode every entry into its constituent faces (a bare ``Face`` yields
    itself); that keeps ALL the geometry — no drop-and-gap-fill needed — and the
    shell builds cleanly. Genuinely unusable entries (null shapes, or ones with
    no faces) are dropped and logged.
    """
    flat = []
    exploded = 0
    dropped = 0
    for f in occ_faces:
        try:
            if f is None or f.isNull():
                dropped += 1
                continue
            if f.ShapeType == "Face":
                flat.append(f)
                continue
            member_faces = f.Faces  # Compound / Shell / Solid -> its faces
            if member_faces:
                flat.extend(member_faces)
                exploded += 1
            else:
                dropped += 1
        except Exception:  # noqa: BLE001 - a bad entry must not abort the shell
            dropped += 1
    if exploded or dropped:
        progress(f"  shell: flattened {exploded} compound/shell entr(ies), "
                 f"dropped {dropped} unusable; {len(flat)} faces")
    try:
        return Part.Shell(flat)
    except Exception as exc:  # noqa: BLE001 - fall back to the main connected group
        progress(f"  shell build still hit {exc}; keeping the largest connected group")
    # ``Part.Shell`` rejects the whole list when the faces are not ONE connected
    # group — a single orphan face (e.g. a full analytic cylinder that shares no
    # edge with its neighbours) is enough. The old fallback grew the shell one
    # face at a time in LIST order, rejecting any face whose neighbour had not
    # been accepted yet: O(n^2) re-shelling (942 s on an 8k-face part) that kept
    # an arbitrary 658/8279 faces. Instead group faces by shared edges once and
    # keep the largest group; the stragglers are reported for gap-fill/sewing.
    groups = _edge_connected_groups(flat)
    main = max(groups, key=lambda g: sum(_face_area(flat[i]) for i in g))
    members = [flat[i] for i in main]
    try:
        shell = Part.Shell(members)
        progress(f"  shell built from {len(members)}/{len(flat)} faces "
                 f"({len(flat) - len(members)} disconnected dropped, "
                 f"{len(groups) - 1} other group(s))")
        return shell
    except Exception:  # noqa: BLE001 - only the MAIN group is worth keeping
        pass
    # The main group does not shell on its own (non-manifold / mis-oriented
    # edges, or FP noise splitting edge keys): let OCC's sewing merge the whole
    # set once and take its largest shell — never fall back to a small group.
    progress("  main connected group does not shell; sewing the full face set")
    sewn = Part.Compound(flat)
    sewn.sewShape(1e-3)
    shells = list(getattr(sewn, "Shells", []))
    if not shells:
        raise RuntimeError("could not build any shell from the face set")
    best = max(shells, key=lambda s: s.Area)
    progress(f"  shell built from {len(best.Faces)}/{len(flat)} faces (sewn)")
    return best


def _face_area(face) -> float:
    try:
        return float(face.Area)
    except Exception:  # noqa: BLE001
        return 0.0


def _edge_key(edge, quantum: float = 1e-4):
    """Geometric identity of an edge, independent of which face built it.

    Faces built separately share no TopoDS edges, so match edges by their
    rounded end points (order-independent) plus rounded length — the length
    term separates a closed circle from a point and two arcs sharing ends.
    """
    def q(p):
        return (round(p.x / quantum), round(p.y / quantum), round(p.z / quantum))
    verts = edge.Vertexes
    if not verts:
        return None
    ends = tuple(sorted((q(verts[0].Point), q(verts[-1].Point))))
    return ends + (round(float(edge.Length) / (quantum * 10)),)


def _edge_connected_groups(faces) -> list[list[int]]:
    """Indices of ``faces`` grouped into edge-connected components (union-find)."""
    parent = list(range(len(faces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict = {}
    for i, f in enumerate(faces):
        try:
            edges = f.Edges
        except Exception:  # noqa: BLE001
            continue
        for e in edges:
            try:
                k = _edge_key(e)
            except Exception:  # noqa: BLE001
                continue
            if k is None:
                continue
            j = owner.setdefault(k, i)
            if j != i:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    groups: dict[int, list[int]] = {}
    for i in range(len(faces)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _faces_to_solid(occ_faces, Part, tolerance: float = 1e-3, on_progress=None):
    """Sew faces into a (hopefully) closed solid. Returns ``(shape, is_solid)``.

    ``tolerance`` (mm) lets sewing bridge faces whose shared edges are
    coordinate-identical in theory (same source vertices) but differ by FP
    noise in practice — e.g. an analytic circle vs. the mesh-derived patch
    boundary it replaced, or two independently-built local patches.
    """
    def progress(msg: str) -> None:
        if on_progress is not None:
            on_progress(msg)

    shell = _shell_from_faces(occ_faces, Part, progress)
    sewn = shell.copy()
    try:
        progress("  sewShape...")
        sewn.sewShape(tolerance)
        progress("  sewShape done")
    except Exception:  # noqa: BLE001
        progress("  sewShape failed; using un-sewn shell")
        sewn = shell

    for candidate in (sewn, shell):
        try:
            solid = Part.Solid(candidate)
        except Exception:  # noqa: BLE001
            continue
        if solid.isValid():
            progress("  solid valid; simplifying")
            return _safe_remove_splitter(solid, Part), True

    # No closed solid; hand back the sewn shell so the caller can still export.
    progress("  no valid solid; returning open shell")
    return _safe_remove_splitter(sewn, Part), False


def build_faceted_solid(vertices: np.ndarray, faces: np.ndarray):
    """Classic fallback: wrap the raw mesh as a faceted solid.

    Mirrors what existing tools do — one STEP face per triangle — but is only
    used when reconstruction fails or ``--faceted`` is requested.
    """
    import Part  # type: ignore

    # Part.Shape.makeShapeFromMesh takes a (points, facet-index) topology tuple.
    points = [_vec(p) for p in vertices]
    topo = [(int(a), int(b), int(c)) for a, b, c in faces]
    shape = Part.Shape()
    shape.makeShapeFromMesh((points, topo), 0.1)
    try:
        # Coalesce coplanar facets where possible (fails on some large/degenerate
        # meshes — it's an optimization, so skip it if OCC objects).
        shape = shape.removeSplitter()
    except Exception:  # noqa: BLE001
        pass
    try:
        solid = Part.Solid(shape)
        if solid.isValid():
            return solid
    except Exception:  # noqa: BLE001
        pass
    return shape


def _boolean_cut_tool_cylinder(center, axis, radius: float, z0: float, z1: float, Part):
    """A solid cylinder for use as a boolean cut/fuse tool.

    ``z0``/``z1`` are axial offsets from ``center`` along ``axis``; the cylinder
    spans exactly that range (``center`` need not be the cylinder's own base).
    """
    base = center + z0 * axis
    height = z1 - z0
    return Part.makeCylinder(float(radius), float(height), _vec(base), _vec(axis))


def _clean_cut_eps(radius: float) -> float:
    """Radial clearance for an exact-radius boolean cut.

    A faceted feature's vertices sit *on* the fitted radius, so a cut at exactly
    that radius runs the cut surface through them — OCC then pinches the abutting
    flat face to a point at every vertex, fragmenting it into hundreds of zero-
    width slivers. Nudging the cut out by a hair past the vertices (and any small
    fit noise) lets the boolean clear the whole faceted rim and leave one clean
    face. The clearance is a micron-scale fraction of the radius, capped so a big
    feature never grows meaningfully — 1..50 µm, far below any print tolerance,
    so diameter/axis/centre are preserved for all practical purposes.
    """
    return min(max(1e-3, 2.5e-3 * radius), 0.05)


def _cut_pad(extent: float) -> float:
    """Axial over-run for a bore cut past the feature's own extent.

    Just enough for the cut to poke through the end faces and separate cleanly,
    but deliberately small: a large pad (the old ``max(extent, 1)`` — a full
    feature length) reaches down the axis and swallows anything coaxial, so a
    wide counterbore would erase the narrow through-hole beneath it (rack-mount
    screw holes are exactly this). 0.25..0.75 mm clears a face without spanning
    the millimetre-plus gap to the next coaxial feature.
    """
    return min(max(0.25, 0.05 * extent), 0.75)


def _wall_vertex_radii(vertices, faces, axis_dir, axis_point, face_indices):
    """Radial distances of a feature's wall-facet vertices from its axis."""
    idx = np.unique(np.asarray(faces)[list(face_indices)].ravel())
    d = vertices[idx] - np.asarray(axis_point, dtype=float)
    axis = np.asarray(axis_dir, dtype=float)
    radial = d - np.outer(d @ axis, axis)
    return np.linalg.norm(radial, axis=1)


def _design_radius(vertices, faces, axis_dir, axis_point, face_indices, fit_radius):
    """The feature's *design* radius — the circle its wall vertices lie on.

    A tessellated hole/boss is a polygon whose vertices sit on the design circle
    and whose chords bulge off it, so the algebraic (Kasa) fit — which balances
    residuals across the whole wall — can land *inside* the polygon's inradius
    (seen on real parts: fit 2.10 for a wall whose vertices are all at 2.125).
    Cutting at that under-fit radius misses the material entirely. The wall
    vertices are the reliable signal: a high quantile of their radial distances
    recovers the true radius while ignoring the odd misclassified facet. Falls
    back to the fit radius if there are too few vertices to be meaningful.
    """
    r = _wall_vertex_radii(vertices, faces, axis_dir, axis_point, face_indices)
    if r.size < 3:
        return float(fit_radius)
    return float(np.quantile(r, 0.95))


def _boolean_clean_cylinder(solid, cyl: Cylinder, Part, radius: float | None = None, **_):
    """Replace a faceted hole/boss with an exact analytic cylinder via a boolean
    op, instead of trying to sew mismatched topology.

    A faceted hole is *inscribed*: its vertices sit on the true cylinder and the
    chordal facets bulge **inward**, so the solid material only ever reaches the
    true radius R (never past it). Cutting a cylinder of *exactly* R therefore
    removes every scrap of faceted rim and leaves an analytic wall at exactly R,
    with the bore's end circles landing on the part's own faces — no fill-back,
    and crucially no oversized cut ring left behind (the old oversize+shrink
    scheme left a partial wall at R+margin whenever the shrink fuse-back failed,
    which is exactly the "partial cylinder artifact" we must avoid). Diameter,
    axis and centre are all preserved because the cut *is* the fitted cylinder.

    A boss is the mirror image (material inside R), so we fuse a solid cylinder
    of exactly R over the feature's exact axial extent to true-up its wall.

    Booleans recompute the intersection geometry, so the analytic tool and the
    faceted mesh need not share matching topology — unlike sewing.
    """
    R = float(cyl.radius if radius is None else radius)
    eps = _clean_cut_eps(R)
    axis = np.asarray(cyl.axis_dir, dtype=float)
    center = np.asarray(cyl.axis_point, dtype=float)
    zmin, zmax = cyl.axial_min, cyl.axial_max
    if cyl.outward:
        # Plain (unguarded) fuse: a boss legitimately swallows any nested bore
        # (flanged_pipe's flange fills its own bore, which the bore's later cut
        # re-opens), so the added-volume guard used for cones would reject it.
        # Cylinder detection has tight guards (coverage/centroid/rms), so
        # mis-detected bosses are rare here — unlike cone fits. A low-coverage
        # boss is the exception (a partial arc fused as a FULL cylinder sticks out
        # of the part), so refuse it even if a caller bypassed the fitting gate.
        if float(getattr(cyl, "coverage", 1.0)) < 0.6:
            raise ValueError("partial boss: refusing full-cylinder fuse")
        fill = _boolean_cut_tool_cylinder(center, axis, R + eps, zmin, zmax, Part)
        return solid.fuse(fill)
    pad = _cut_pad(zmax - zmin)
    cut = _boolean_cut_tool_cylinder(center, axis, R + eps, zmin - pad, zmax + pad, Part)
    return solid.cut(cut)


def _fillet_wedge_tool(cyl: Cylinder, Part, eps: float, pad: float):
    """The exact rounded-corner solid for a *convex* straight-edge fillet.

    A convex fillet rounds an outer edge: the rounded corner solid is the
    cylinder (radius R, on the interior axis) clipped to the material wedge
    between the two tangent planes — i.e. only the sector the fillet actually
    occupies. Fusing this adds just the thin sliver between the inscribed faceted
    arc and the true arc, never the full disk (which would bulge into open air).
    The sector is taken from the fitted ``[u_start, u_span]`` plus a small angular
    pad so the tool fully clears the faceted rim.

    The tool spans EXACTLY the fillet's axial extent (no ``pad``): a convex fuse
    ADDS material, so an axial over-run would stick nubs of solid into open air
    past the part's ends. The band's axial extent already equals the edge length.
    """
    axis = np.asarray(cyl.axis_dir, dtype=float)
    center = np.asarray(cyl.axis_point, dtype=float)
    zmin, zmax = cyl.axial_min, cyl.axial_max
    R = float(cyl.radius) + eps
    height = (zmax - zmin)
    pad = 0.0
    base = center + zmin * axis
    full = Part.makeCylinder(R, height, _vec(base), _vec(axis))
    # Clip to the angular sector [u_start-dpad, u_start+u_span+dpad]. A cylinder
    # sector is the common of the solid cylinder and a prism spanning that wedge.
    u, v = _plane_basis(axis)
    dpad = math.radians(6.0)
    a0 = cyl.u_start - dpad
    a1 = cyl.u_start + cyl.u_span + dpad
    span = a1 - a0
    if span >= 2.0 * math.pi:
        return full
    # Build a wedge prism (fan of the sector) large enough to cover radius R.
    big = 2.5 * R
    steps = max(2, int(math.degrees(span) / 15) + 1)
    pts2d = [(0.0, 0.0)]
    for k in range(steps + 1):
        a = a0 + span * k / steps
        pts2d.append((big * math.cos(a), big * math.sin(a)))
    poly3d = [center + (zmin - pad) * axis + p2 * u + p2v * v
              for (p2, p2v) in pts2d]
    vfrom = [_vec(p) for p in poly3d]
    vfrom = vfrom + [vfrom[0]]
    wire = Part.makePolygon(vfrom)
    face = Part.Face(wire)
    prism = face.extrude(_vec(axis * height))
    try:
        return full.common(prism)
    except Exception:  # noqa: BLE001 - fall back to the full cylinder sector
        return full


def _plane_basis(axis):
    """Two orthonormal in-plane axes for a unit axis (builder-local copy)."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / (np.linalg.norm(axis) or 1.0)
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(axis, ref)
    u /= np.linalg.norm(u) or 1.0
    v = np.cross(axis, u)
    return u, v


def _boolean_clean_fillet(solid, cyl: Cylinder, Part, **_):
    """Replace a faceted straight-edge fillet with an exact analytic cylinder
    sector via a boolean op.

    Concave (inner corner, ``outward=False``): the faceted arc bulges toward the
    axis (into open space), so the material overshoots the true arc — CUT a solid
    cylinder of radius R on the interior axis to trim it back to the analytic
    concave wall.

    Convex (outer edge, ``outward=True``): the faceted arc is inscribed, so
    material stops short of the true arc — FUSE the exact rounded-corner sector
    (the cylinder clipped to the material wedge) to true it up. Guarded so a
    mis-fit fillet that would bulge into open air is rejected.
    """
    R = float(cyl.radius)
    eps = _clean_cut_eps(R)
    axis = np.asarray(cyl.axis_dir, dtype=float)
    center = np.asarray(cyl.axis_point, dtype=float)
    zmin, zmax = cyl.axial_min, cyl.axial_max
    pad = _cut_pad(zmax - zmin)
    if cyl.outward:
        tool = _fillet_wedge_tool(cyl, Part, eps, pad)
        return _guarded_fuse(solid, tool, max_added_frac=0.5)
    cut = _boolean_cut_tool_cylinder(center, axis, R + eps, zmin - pad, zmax + pad, Part)
    return solid.cut(cut)


def _guarded_fuse(solid, tool, max_added_frac: float = 0.30):
    """Fuse a boss tool, but refuse if it would ADD real material.

    A correct boss fuse mostly overlaps existing material — the only volume it
    adds is the sliver between the inscribed faceted polygon and the true
    circle (a few percent even for coarse tessellations). A mis-detected boss
    (wrong radius/axis/extent) sticks out into open air instead, adding a large
    share of the tool's volume; that would silently distort the part while
    remaining a perfectly valid solid, so validity checks alone can't catch it.
    """
    fused = solid.fuse(tool)
    added = fused.Volume - solid.Volume
    if added > max_added_frac * tool.Volume:
        raise ValueError(
            f"boss fuse rejected: would add {added:.2f} of the tool's "
            f"{tool.Volume:.2f} volume (mis-detected boss)")
    # Collapse guard: a fuse ADDS material, so the result can never be smaller
    # than the input. A degenerate OCC fuse can return a valid-but-tiny solid
    # (seen on gridfinity_base_lid: a cap fuse turned a 210mm plate into a 6mm
    # cube, Vol 173576 -> 119, yet `added` was hugely NEGATIVE so the check above
    # passed it). Reject any fuse that shrinks the part at all beyond FP noise.
    if fused.Volume < solid.Volume * 0.999 - 1e-6:
        raise ValueError(
            f"boss fuse rejected: shrank the part from {solid.Volume:.2f} to "
            f"{fused.Volume:.2f} (degenerate boolean / part collapse)")
    return fused


def _boolean_clean_cone(solid, cone, Part, **_):
    """Exact-cut analogue of :func:`_boolean_clean_cylinder` for a countersink
    cone. The faceted cone is inscribed the same way, so cutting the exact cone
    (extended a hair past each end along its own taper so it passes cleanly
    through the surfaces) clears the facets and leaves an analytic conical wall
    at the fitted radii — no oversize ring. A boss cone (tapered neck/chamfer,
    material inside) is the mirror image: fuse the exact solid cone over the
    feature's exact extent instead — cutting it would carve the boss off."""
    r_base = float(cone.r_base)
    r_top = float(cone.r_top)
    axis = np.asarray(cone.axis_dir, dtype=float)
    center = np.asarray(cone.axis_point, dtype=float)
    zmin, zmax = float(cone.axial_min), float(cone.axial_max)
    height = zmax - zmin
    if getattr(cone, "outward", False):
        eps = _clean_cut_eps(max(r_base, r_top))
        fill = Part.makeCone(max(r_base + eps, 1e-4), max(r_top + eps, 1e-4), height,
                             _vec(center + zmin * axis), _vec(axis))
        return _guarded_fuse(solid, fill)
    pad = _cut_pad(height)
    # Nudge the radii out a hair (as for cylinders) so the cut clears the faceted
    # vertices instead of pinching the abutting faces into slivers, then extend
    # along the taper so radii stay ~exact at the real surfaces while the tool
    # over-runs into open air at both ends (slope = dR/dz along the axis).
    eps = _clean_cut_eps(max(r_base, r_top))
    r_base += eps
    r_top += eps
    slope = (r_top - r_base) / height if height > 1e-9 else 0.0
    r0 = max(r_base - slope * pad, 1e-4)
    r1 = max(r_top + slope * pad, 1e-4)
    cut = Part.makeCone(r0, r1, height + 2 * pad,
                        _vec(center + (zmin - pad) * axis), _vec(axis))
    return solid.cut(cut)


def _boolean_clean_sphere(solid, sph, Part, **_):
    """Replace a faceted dome / corner blend with an exact analytic sphere via a
    boolean op (design §4).

    Convex cap (dome / rounded boss top, ``outward=True``): the faceted cap is
    inscribed — material stops short of the true surface — so FUSE a solid ball
    of radius R+eps to true it up. Guarded so a mis-fit sphere that would bulge
    into open air is rejected. Concave dish (``outward=False``): material
    overshoots the true sphere, so CUT the ball to trim it back.

    A ball fuse/cut is far more localised than a lens — the tool is exactly the
    fitted sphere, so booleans recompute the trim against whatever flats/fillets
    bound the cap. Uses ``Part.makeSphere`` (design §4 boolean tool).
    """
    R = float(sph.radius)
    eps = _clean_cut_eps(R)
    center = np.asarray(sph.center, dtype=float)
    # Build only the CAP (a partial-sphere solid), not the whole ball — a full
    # ball fuse would add the far hemisphere sticking out of the part, and a full
    # ball cut would gouge past the dish. ``Part.makeSphere(r, pnt, dir, a1, a2,
    # a3)`` builds the solid wedge between latitudes a1..a2 (from -90 at the south
    # pole along ``dir`` to +90 at the north). The cap of angular radius ``alpha``
    # about ``cap_axis`` is latitudes [90-alpha, 90]; pad alpha generously so the
    # detected facets (whose near-tangent rim rows are absorbed into the flat) and
    # their sagitta slivers are fully covered, capped so it stays a cap not a ball.
    tool = None
    if sph.cap_axis is not None:
        cap_axis = np.asarray(sph.cap_axis, dtype=float)
        cap_axis /= np.linalg.norm(cap_axis) or 1.0
        cov = min(0.98, max(1e-3, float(sph.coverage)))
        alpha = math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * cov))))
        alpha = min(150.0, alpha + 40.0)  # generous pad, still a cap
        lat0 = max(-89.0, 90.0 - alpha)
        try:
            tool = Part.makeSphere(R + eps, _vec(center), _vec(cap_axis),
                                   lat0, 90.0, 360.0)
        except Exception:  # noqa: BLE001 - fall back to the full ball below
            tool = None
    if tool is None:
        tool = Part.makeSphere(R + eps, _vec(center))
    if sph.outward:
        # A correct dome fuse adds only the sliver between the inscribed facets
        # and the true cap. For a DEEP cap (high solid-angle coverage) that
        # sliver is a small fraction of the tool, so the guard is tight. But a
        # legitimate SHALLOW dome/dish (low coverage — a gentle grille cap) is a
        # thin lens whose padded cap tool is mostly the sliver itself, so the
        # added fraction is naturally large; a fixed tight guard wrongly rejects
        # it (port_cover: 4/5 shallow caps failed to build). Scale the ceiling up
        # as coverage drops. The false-positive protection is preserved by the
        # tight fit gate at detection (RMS <= tol, tangency prior) plus the
        # caller's RTAF-improvement + bbox guards, not by this volume ratio alone.
        cov = max(1e-3, float(getattr(sph, "coverage", 1.0)))
        max_added = min(0.92, 0.5 + 0.45 * (1.0 - min(cov, 1.0)))
        return _guarded_fuse(solid, tool, max_added_frac=max_added)
    return _guarded_cut(solid, tool, max_removed_frac=0.6)


def _is_valid_solid(shape) -> bool:
    solids = getattr(shape, "Solids", [])
    return bool(solids) and solids[0].isValid()


def _heal_solid(shape, Part):
    """Try OCC ShapeFix (``Shape.fix``) at a couple of tolerances to turn a
    geometrically-invalid-but-closed shell into a valid solid. Returns the
    healed solid, or None if it can't be made valid. Only ever adopted when the
    result validates, so it can't make things worse."""
    for tol in (1e-3, 1e-2, 1e-1):
        try:
            s = shape.copy()
            s.fix(tol, tol, tol)
            sol = s if getattr(s, "Solids", []) else Part.Solid(s)
            if _is_valid_solid(sol):
                return sol
        except Exception:  # noqa: BLE001 - healing is best-effort
            pass
    return None


def _repair_nonmanifold(vertices: np.ndarray, faces: np.ndarray):
    """Repair non-manifold/duplicate mesh defects via FreeCAD's Mesh kernel.

    Uses only watertightness-safe ops (NOT fixSelfIntersections, which can open
    the mesh). Returns repaired ``(vertices, faces)``.
    """
    import Mesh  # type: ignore

    m = Mesh.Mesh()
    m.addFacets([(tuple(vertices[a]), tuple(vertices[b]), tuple(vertices[c]))
                 for a, b, c in faces])
    for op in ("removeDuplicatedPoints", "removeDuplicatedFacets",
               "removeNonManifolds", "removeNonManifoldPoints",
               "harmonizeNormals", "fixIndices"):
        try:
            getattr(m, op)()
        except Exception:  # noqa: BLE001
            pass
    points, facets = m.Topology
    verts = np.array([[p.x, p.y, p.z] for p in points], dtype=np.float64)
    tris = np.array(facets, dtype=np.int64) if facets else faces
    return verts, tris


def _bbox_side_growth(before, after) -> float:
    """Largest outward move (mm) of any of the six bounding-box faces
    (0.0 if either box can't be read — the guard then simply doesn't apply)."""
    try:
        b, a = before.BoundBox, after.BoundBox
        return float(max(0.0, b.XMin - a.XMin, b.YMin - a.YMin, b.ZMin - a.ZMin,
                         a.XMax - b.XMax, a.YMax - b.YMax, a.ZMax - b.ZMax))
    except Exception:  # noqa: BLE001
        return 0.0


def _bbox_dims(shape):
    """Sorted (desc) bounding-box side lengths of a shape, as a tuple."""
    b = shape.BoundBox
    return tuple(sorted((b.XLength, b.YLength, b.ZLength), reverse=True))


def _bbox_grew(before, after, rel_tol: float, abs_tol: float = 0.05) -> bool:
    """True if ``after``'s bounding box is materially larger than ``before``'s.

    A hole cut can only remove material and a fuse-back trues up a boss over its
    own extent — neither should enlarge the part's overall silhouette. A mis-fit
    feature (a spurious giant tilted cylinder, an over-radius fillet) *does* grow
    the box, so any op that expands a side beyond ``rel_tol`` (relative) and
    ``abs_tol`` (mm, to ignore FP noise on tiny parts) is rejected.
    """
    for a, b in zip(after, before):
        if a - b > abs_tol and a - b > rel_tol * b:
            return True
    return False


# Fraction below which a boolean op's result bounding box (largest side) is
# treated as a catastrophic collapse. A legitimate cut/fuse trues up a local
# feature and can trim a boundary sliver, but never shrinks the part's overall
# silhouette by a third. A degenerate OCC boolean can return a valid-but-tiny
# fragment (gridfinity_base_lid: a cap fuse left a 6mm cube from a 210mm plate);
# this catches that regardless of which op produced it or how the per-op
# volume/added guards were configured. Deliberately loose so it only ever fires
# on true collapse, never on a legitimate edge trim.
_BBOX_COLLAPSE_FRAC = 0.5


def _bbox_collapsed(before, after) -> bool:
    """True if ``after``'s largest bbox side collapsed far below ``before``'s.

    Complements ``_bbox_grew``: growth is a mis-fit feature, collapse is a
    degenerate boolean returning a tiny valid fragment. Compares the LARGEST side
    only, so a thin part whose small sides legitimately change is unaffected —
    only a wholesale collapse of the dominant dimension trips it.
    """
    if not before or not after:
        return False
    b0, a0 = before[0], after[0]
    return b0 > 1e-6 and a0 < _BBOX_COLLAPSE_FRAC * b0


def _boolean_worker_env(Part) -> dict:
    """PYTHONPATH env for the boolean worker subprocess (one-shot or server).

    The child imports FreeCAD + Part; it needs the package root AND FreeCAD's lib
    dir on its path. The parent has FreeCAD loaded already, so derive its lib dir
    from the live ``Part`` module (its .so lives there) and inject it — the parent
    may have added it via ``sys.path`` (not ``PYTHONPATH``), which the child can't
    inherit."""
    import os

    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        fc_lib = os.path.dirname(os.path.abspath(Part.__file__))
    except Exception:  # noqa: BLE001
        fc_lib = None
    env = dict(os.environ)
    parts = [p for p in (pkg_root, fc_lib, env.get("PYTHONPATH", "")) if p]
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


class _BooleanServer:
    """A warm, persistent ``boolean_runner --serve`` subprocess.

    Amortises FreeCAD's ~2-5 s cold import across every isolated cut of a run
    instead of paying it per op (a dense part does dozens of isolated cuts, which
    dominated the server's ~30 min timings). Modelled on the embedded viewer's
    render server: one long-lived worker, (re)spawned on demand, a unique id per
    request, and a per-request wall-clock timeout enforced by a reader thread —
    on timeout (or any protocol/death failure) the worker is killed so the NEXT
    request spins up a fresh one, and the caller's guard reverts the op. A single
    pathological cut is therefore still bounded and reverted, never hanging."""

    def __init__(self, Part):
        self._Part = Part
        self._proc = None
        self._req_id = 0
        import threading

        self._lock = threading.Lock()

    def _spawn(self):
        import atexit
        import subprocess
        import sys

        proc = subprocess.Popen(
            [sys.executable, "-m", "mesh2step.boolean_runner", "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
            env=_boolean_worker_env(self._Part))
        self._proc = proc
        atexit.register(self.kill)
        return proc

    def _ensure(self):
        p = self._proc
        if p is not None and p.poll() is None:
            return p
        return self._spawn()

    def kill(self):
        p = self._proc
        self._proc = None
        if p is None:
            return
        try:
            p.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            p.kill()
        except Exception:  # noqa: BLE001
            pass

    def _read_line(self, proc, timeout: float):
        """Read one stdout line under a wall-clock deadline, in a helper thread.

        Popen stdout has no timed read, and the cut is uninterruptible, so we
        block a daemon thread on ``readline`` and join it with the deadline. On
        expiry the worker is killed (unblocking the thread) and the caller sees a
        TimeoutError. Returns the line, or raises TimeoutError."""
        import threading

        box: dict = {}

        def _rd():
            try:
                box["line"] = proc.stdout.readline()
            except Exception as exc:  # noqa: BLE001
                box["err"] = exc

        t = threading.Thread(target=_rd, daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive():
            self.kill()          # frees the blocked readline thread
            raise TimeoutError("boolean server read timed out")
        if "err" in box:
            raise RuntimeError(str(box["err"]))
        return box.get("line", "")

    def cut(self, bp: str, tp: str, op: str, timeout: float):
        """Run one cut via the warm worker; raise on timeout/failure/death."""
        import json

        with self._lock:
            self._req_id += 1
            rid = self._req_id
            req = json.dumps({"base": bp, "tool": tp, "out": op, "id": rid})
            proc = self._ensure()
            try:
                proc.stdin.write(req + "\n")
                proc.stdin.flush()
            except Exception as exc:  # noqa: BLE001 - dead pipe -> respawn next call
                self.kill()
                raise RuntimeError(f"boolean server write failed: {exc}") from exc
            line = self._read_line(proc, float(timeout))
            if not line:
                self.kill()
                raise RuntimeError("boolean server closed unexpectedly")
            resp = json.loads(line)
            if not resp.get("ok"):
                raise RuntimeError(
                    f"boolean cut failed: {resp.get('error', 'unknown')}")
            return resp["out"]


# Module-level warm boolean worker, created lazily on first isolated cut and
# reused for the rest of the process (respawned internally on death/timeout).
_BOOLEAN_SERVER: _BooleanServer | None = None


def isolated_cut(base, tool, Part, timeout: float):
    """Run ``base.cut(tool)`` out-of-process under a hard ``timeout``.

    An OCC boolean cut of a B-spline tool against a faceted base can grind for
    minutes (uninterruptible ``PerformFF``); isolation is the only way to bound
    it. Serialises both shapes to BREP and dispatches the cut to a WARM,
    persistent ``boolean_runner --serve`` worker (one FreeCAD import per run, not
    per op — the fix for the ~30 min server timings). Returns the result shape,
    or raises ``TimeoutError`` on timeout / ``RuntimeError`` on worker failure so
    the caller's guard reverts. Any serialisation error falls back to an
    in-process cut (never worse than before)."""
    import os
    import tempfile

    global _BOOLEAN_SERVER

    with tempfile.TemporaryDirectory(prefix="m2s_bool_") as tmp:
        bp = os.path.join(tmp, "base.brep")
        tp = os.path.join(tmp, "tool.brep")
        op = os.path.join(tmp, "out.brep")
        try:
            base.exportBrep(bp)
            tool.exportBrep(tp)
        except Exception:  # noqa: BLE001 - can't serialise -> in-process fallback
            return base.cut(tool)
        if _BOOLEAN_SERVER is None:
            _BOOLEAN_SERVER = _BooleanServer(Part)
        _BOOLEAN_SERVER.cut(bp, tp, op, timeout)
        if not os.path.exists(op):
            raise RuntimeError("boolean cut produced no output")
        result = Part.Shape()
        result.importBrep(op)
    return result


def _maybe_isolated_cut(base, tool, Part, config):
    """``base.cut(tool)`` — isolated under a timeout only when it is worth it.

    An organic-tier B-spline-tool cut can grind for minutes on a DENSE base
    (uninterruptible OCC), so on a large base we run it in a subprocess under
    ``organic_boolean_timeout`` (a breach raises and the caller reverts). On a
    SMALL base the cut is always sub-second and isolating it would cost more (a
    FreeCAD cold-import per op) than it could ever save, so we run it in-process.
    The threshold is ``organic_boolean_isolate_min_base_faces``. When no timeout
    is configured, always in-process (the old behaviour)."""
    to = getattr(config, "organic_boolean_timeout", None) if config is not None else None
    if to is None:
        return base.cut(tool)
    min_faces = getattr(config, "organic_boolean_isolate_min_base_faces", None)
    if min_faces is not None:
        try:
            nb = len(base.Faces)
        except Exception:  # noqa: BLE001
            nb = 0
        if nb < min_faces:
            return base.cut(tool)          # small base -> always fast in-process
    return isolated_cut(base, tool, Part, to)


def _bore_guards(cylinders, Part):
    """Descriptors for the round hole bores whose walls later ops must not clip.

    A detected hole (``outward=False`` cylinder) is a round bore; a downstream
    freeform / organic / swept CUT whose tool reaches across it can slice a chord
    face through the wall, turning the round hole into a D-shape (the port_cover
    P0). We snapshot each bore as sample points ON its cylindrical wall (rings up
    the axial extent) so any op that later buries part of that wall inside solid
    material — the chord signature — is detected and reverted. Returns a list of
    ``(points (M,3), inward_normals (M,3))``; empty when there are no bores."""
    guards = []
    for cyl in cylinders:
        if getattr(cyl, "outward", False):
            continue                              # a boss, not a bore
        # Only protect near-full-circle bores — a real round hole. A partial arc
        # (a counterbore lip, a fillet section) is not a closed wall to preserve,
        # and guarding it would mis-fire (its "outward" probes legitimately sit in
        # material). coverage is the fraction of the circle the facets span.
        if float(getattr(cyl, "coverage", 1.0)) < 0.85:
            continue
        try:
            R = float(cyl.radius)
            axis = np.asarray(cyl.axis_dir, float)
            axis /= np.linalg.norm(axis) or 1.0
            ctr = np.asarray(cyl.axis_point, float)
            zmin, zmax = float(cyl.axial_min), float(cyl.axial_max)
        except Exception:  # noqa: BLE001
            continue
        if R <= 0.2 or zmax - zmin <= 1e-6:
            continue
        u, v = _plane_basis(axis)
        n_ang, n_ax = 24, 3
        pts, void_dirs = [], []
        for iz in range(n_ax):
            z = zmin + (zmax - zmin) * (iz + 0.5) / n_ax
            base = ctr + z * axis
            for ia in range(n_ang):
                a = 2.0 * math.pi * ia / n_ang
                radial = math.cos(a) * u + math.sin(a) * v
                pts.append(base + R * radial)
                # Unit direction pointing INTO THE BORE VOID (toward the axis).
                # A clean hole has empty space here; a chord cut fills it with
                # material, so a void probe landing inside the solid = clipped.
                void_dirs.append(-radial)
        if pts:
            guards.append((np.asarray(pts), np.asarray(void_dirs), R))
    return guards


def _bore_intact(candidate, guards, Part) -> bool:
    """True if every guarded bore wall is still a clean round wall in ``candidate``.

    For each bore-wall sample we step a short distance INTO THE BORE VOID (toward
    the axis) and test whether that point is inside the candidate solid. A clean
    round hole leaves the whole void empty, so no void probe is inside. A chord
    cut across the bore fills a contiguous arc of the void with solid — those void
    probes land INSIDE. If a material fraction of a bore's void probes are solid,
    that bore was clipped into a D-shape and the op is rejected."""
    if not guards:
        return True
    for pts, void_dirs, R in guards:
        step = min(0.4, 0.15 * R)
        void_pts = pts + step * void_dirs         # a hair into the bore void
        try:
            inside_hits = sum(
                1 for p in void_pts
                if candidate.isInside(_vec(p), 1e-4, True))
        except Exception:  # noqa: BLE001 - probe failure -> don't block the op
            continue
        # A round wall leaves all void probes empty. Tolerate a couple of FP hits
        # near the bore's end circles; a chord fills a large contiguous arc.
        if inside_hits > max(2, int(0.12 * len(void_pts))):
            return False
    return True


def _try_boolean_step(current_solid, fn, *, max_bbox_growth: float | None = None,
                      bore_guards=None, Part=None):
    """Apply one boolean cleanup step; revert if it breaks solid validity.

    Never lets a single bad feature corrupt or abort the whole result — later
    steps always see a known-good solid. When ``max_bbox_growth`` is given, also
    revert any op that enlarges the solid's bounding box beyond that relative
    fraction: a cut/fuse-back that grows the silhouette is a mis-detected feature
    (see _bbox_grew) and must not silently distort the part's dimensions.

    Independently of ``max_bbox_growth``, ALWAYS revert an op whose result
    collapses the bounding box (a degenerate OCC boolean returning a tiny valid
    fragment — gridfinity_base_lid's 210mm→6mm sphere fuse). Collapse is never a
    legitimate outcome, so this net applies to every op in both tiers.

    When ``bore_guards`` is given (from ``_bore_guards``), revert any op that
    clips a detected round hole's wall into a D-shape — the hole-coverage gate,
    now applied to freeform/organic/swept CUTS, not just fuses.
    """
    try:
        candidate = fn(current_solid)
    except Exception:  # noqa: BLE001
        return current_solid, False
    solids = getattr(candidate, "Solids", [])
    if len(solids) != 1 or not solids[0].isValid():
        return current_solid, False
    try:
        if _bbox_collapsed(_bbox_dims(current_solid), _bbox_dims(candidate)):
            return current_solid, False
    except Exception:  # noqa: BLE001 - bbox read must not break the step
        pass
    if max_bbox_growth is not None:
        try:
            if _bbox_grew(_bbox_dims(current_solid), _bbox_dims(candidate),
                          max_bbox_growth):
                return current_solid, False
        except Exception:  # noqa: BLE001 - bbox read must not break the step
            pass
    if bore_guards and Part is not None:
        try:
            if not _bore_intact(candidate, bore_guards, Part):
                return current_solid, False
        except Exception:  # noqa: BLE001 - bore probe must not break the step
            pass
    return candidate, True


def _closest_point_on_triangles(p, a, b, c):
    """Vectorised closest point on triangles (a,b,c) to points p (all (N,3)).
    Ericson, Real-Time Collision Detection 5.1.5."""
    ab, ac, ap = b - a, c - a, p - a
    d1 = (ab * ap).sum(1); d2 = (ac * ap).sum(1)
    bp = p - b; d3 = (ab * bp).sum(1); d4 = (ac * bp).sum(1)
    cp = p - c; d5 = (ab * cp).sum(1); d6 = (ac * cp).sum(1)
    vc = d1 * d4 - d3 * d2; vb = d5 * d2 - d1 * d6; va = d3 * d6 - d5 * d4
    den = va + vb + vc
    den = np.where(den == 0, 1e-30, den)
    res = a + ab * (vb / den)[:, None] + ac * (vc / den)[:, None]
    e = d4 - d3; f = d5 - d6
    m = (va <= 0) & (e >= 0) & (f >= 0)
    t = e / np.where(e + f == 0, 1e-30, e + f); res[m] = (b + (c - b) * t[:, None])[m]
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    t = d2 / np.where(d2 - d6 == 0, 1e-30, d2 - d6); res[m] = (a + ac * t[:, None])[m]
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    t = d1 / np.where(d1 - d3 == 0, 1e-30, d1 - d3); res[m] = (a + ab * t[:, None])[m]
    m = (d6 >= 0) & (d5 <= d6); res[m] = c[m]
    m = (d3 >= 0) & (d4 <= d3); res[m] = b[m]
    m = (d1 <= 0) & (d2 <= 0); res[m] = a[m]
    return res


def _bisect_triangles(tri: np.ndarray, max_edge: float, max_out: int = 400_000):
    """Split triangles along their longest edge until every edge <= max_edge,
    so a KD-tree over the pieces' centroids finds the truly nearest one."""
    out = []
    total = 0
    while len(tri):
        L = np.stack([np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1),
                      np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1),
                      np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)], 1)
        ok = L.max(1) <= max_edge
        out.append(tri[ok]); total += int(ok.sum())
        tri, L = tri[~ok], L[~ok]
        if not len(tri):
            break
        if total + 2 * len(tri) > max_out:     # budget: keep the rest as-is
            out.append(tri)
            break
        e = L.argmax(1)
        idx = np.stack([e % 3, (e + 1) % 3, (e + 2) % 3], 1)
        R = np.take_along_axis(tri, idx[:, :, None].repeat(3, 2), 1)
        mid = (R[:, 0] + R[:, 1]) / 2
        tri = np.concatenate([np.stack([R[:, 0], mid, R[:, 2]], 1),
                              np.stack([mid, R[:, 1], R[:, 2]], 1)])
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


class _MeshDistance:
    """Exact point-to-mesh distance with a KD-tree ``query`` interface.

    The old guard measured to the nearest mesh VERTEX/CENTROID, which reads high
    next to large flat triangles (Skadis: 1.19 mm "deviation" for a cap whose
    true distance was 0.35 mm), wrongly reverting correct sphere caps. This
    bisects the mesh into small pieces, finds candidate pieces by centroid and
    takes the exact closest point among them."""

    def __init__(self, vertices, faces, k: int = 12):
        from scipy.spatial import cKDTree
        tri = np.asarray(vertices, float)[np.asarray(faces)]
        diag = float(np.linalg.norm(tri.reshape(-1, 3).max(0) - tri.reshape(-1, 3).min(0)))
        self.T = _bisect_triangles(tri, max(1.5, 0.01 * diag))
        self.tree = cKDTree(self.T.mean(axis=1))
        self.k = min(k, len(self.T))
        # Original (un-bisected) triangles: their edge lengths tell how coarse
        # the input is near a feature (chordal sagitta allowance).
        self._T0c = cKDTree(tri.mean(axis=1))
        self._T0edge = np.max(np.stack([np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1),
                                        np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1),
                                        np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)], 1), 1)

    def local_edge(self, points) -> float:
        """Median longest-edge of the input triangles nearest ``points`` — how
        coarsely the input tessellates the surface those points lie on (big
        flat triangles elsewhere in the region must not inflate it)."""
        _, j = self._T0c.query(np.atleast_2d(np.asarray(points, float)))
        return float(np.median(self._T0edge[np.atleast_1d(j)]))

    def query(self, pts, k: int = 1):
        pts = np.asarray(pts, float)
        _, idx = self.tree.query(pts, k=self.k)
        idx = np.atleast_2d(idx).reshape(len(pts), -1)
        best = np.full(len(pts), np.inf)
        for j in range(idx.shape[1]):
            T = self.T[idx[:, j]]
            q = _closest_point_on_triangles(pts, T[:, 0], T[:, 1], T[:, 2])
            best = np.minimum(best, np.linalg.norm(q - pts, axis=1))
        return best, None


def _face_key(f):
    cm = f.CenterOfMass
    return (round(float(f.Area), 3), round(cm.x, 2), round(cm.y, 2), round(cm.z, 2))


def _new_analytic_faces(prev, result, kinds: tuple, radius: float | None,
                        center, reach: float) -> list:
    """Faces of ``result`` of a surface type in ``kinds`` (and, for curved kinds,
    ~``radius``) within ``reach`` of ``center`` that ``prev`` did not have —
    i.e. the analytic surface the op just planted."""
    try:
        before = {_face_key(f) for f in prev.Faces if type(f.Surface).__name__ in kinds}
    except Exception:  # noqa: BLE001
        before = set()
    c = np.asarray(center, float)
    out = []
    for f in result.Faces:
        try:
            su = f.Surface
            if type(su).__name__ not in kinds:
                continue
            if radius is not None and hasattr(su, "Radius") and abs(su.Radius - radius) > \
                    max(0.1, 0.05 * radius):
                continue
            if _face_key(f) in before:
                continue
            cm = f.CenterOfMass
            if np.linalg.norm(np.array([cm.x, cm.y, cm.z]) - c) > reach:
                continue
            out.append(f)
        except Exception:  # noqa: BLE001
            continue
    return out


def _facet_edge(vertices, faces, idx) -> float | None:
    """Median longest-edge of the given facets (the feature's chord length)."""
    try:
        idx = np.asarray(list(idx), dtype=int)
        if idx.size == 0:
            return None
        t = np.asarray(vertices)[np.asarray(faces)[idx]]
        e = np.max(np.stack([np.linalg.norm(t[:, 1] - t[:, 0], axis=1),
                             np.linalg.norm(t[:, 2] - t[:, 1], axis=1),
                             np.linalg.norm(t[:, 0] - t[:, 2], axis=1)], 1), 1)
        return float(np.median(e))
    except Exception:  # noqa: BLE001
        return None


def _new_face_check(prev, result, ref, kinds: tuple, radius: float | None,
                    center, reach: float, config,
                    feature_edge: float | None = None) -> tuple[bool, float | None, float]:
    """Does the analytic surface an op just planted lie on the INPUT mesh?

    Measures every new face (tessellated, vertices + triangle centroids) by exact
    distance to the full-resolution input mesh ``ref`` (a ``_MeshDistance``).
    Region before/after comparisons let a new error hide behind an existing one
    (dock: a 3.8 mm sphere passed because a wrong cylinder cut had already made
    the region 4.6 mm off); this judges the op's own geometry. Tolerance: an
    absolute floor plus the chordal sagitta the input's own triangles allow at
    this radius (a correct surface on a coarse mesh sits that far off the
    chords). Returns ``(ok, max_dev, tol)``; passes when nothing measurable.
    """
    if ref is None or config is None or not getattr(config, "new_face_guard", True):
        return True, None, 0.0
    faces = _new_analytic_faces(prev, result, kinds, radius, center, reach)
    if not faces:
        return True, None, 0.0
    pts = []
    for f in faces:
        try:
            P, tris = f.tessellate(0.02)
            if not P:
                continue
            A = np.array([[p.x, p.y, p.z] for p in P], float)
            if tris:
                A = np.vstack((A, A[np.asarray(tris, int)].mean(axis=1)))
            pts.append(A)
        except Exception:  # noqa: BLE001
            continue
    if not pts:
        return True, None, 0.0
    P = np.vstack(pts)
    d, _ = ref.query(P)
    dev = float(np.max(d))
    # Chord length of the facets this op replaces (preferred), else of the input
    # triangles nearest the new surface.
    edge = feature_edge if feature_edge else ref.local_edge(P)
    sag = (edge * edge) / (8.0 * float(radius)) if radius else 0.0
    tol = max(float(getattr(config, "new_face_max_dev", 0.35)), 1.5 * sag + 0.1)
    return dev <= tol, dev, tol


def _mesh_kdtree(vertices: np.ndarray, faces: np.ndarray):
    """Distance index over the input mesh for the local deviation guard.

    Returns an object with a KD-tree-like ``query(pts, k=1) -> (dist, _)`` that
    gives the EXACT point-to-mesh-surface distance (see ``_MeshDistance``), or
    None if scipy is absent (the guard then degrades to a pass)."""
    try:
        return _MeshDistance(vertices, faces)
    except Exception:  # noqa: BLE001 - guard degrades to a no-op without scipy
        return None


def _region_surface_points(shape, center, radius, Part, *, n: int):
    """Sample up to ``n`` points ON ``shape``'s surface within ``radius`` of
    ``center`` — i.e. on the geometry a local op just touched.

    Tessellates each face whose bbox reaches the region ball and keeps the mesh
    vertices inside the ball. Tessellating (not just ``f.Vertexes``) is essential
    for the sphere guard: an analytic cap face has only pole vertices, so vertex
    sampling would miss the very bulge we must measure. Returns an (M,3) array
    (possibly empty)."""
    c = np.asarray(center, dtype=float)
    r2 = float(radius) ** 2
    out: list = []
    try:
        faces = shape.Faces
    except Exception:  # noqa: BLE001
        return np.empty((0, 3))
    # Tessellation deflection scaled to the region so a small cap still yields
    # several sample points across its span.
    defl = max(0.05, 0.05 * float(radius))
    # Visit faces NEAREST the region first, and never stop early on a quota:
    # an early break let big neighbouring flats fill the sample before the op's
    # own new face was reached (Skadis: a 0.73 mm cap bulge read as 0.6).
    near = []
    for f in faces:
        try:
            bb = f.BoundBox
            fc = np.array([bb.Center.x, bb.Center.y, bb.Center.z])
            gap = float(np.linalg.norm(fc - c)) - 0.5 * bb.DiagonalLength
            if gap > radius:
                continue                          # face bbox nowhere near the ball
            near.append((gap, f))
        except Exception:  # noqa: BLE001
            continue
    near.sort(key=lambda t: t[0])
    for _gap, f in near:
        try:
            pts, tris = f.tessellate(defl)
            if not pts:
                continue
            P = np.array([[vp.x, vp.y, vp.z] for vp in pts], dtype=float)
            if tris:
                # Triangle centroids sample face INTERIORS, where a bulge peaks.
                P = np.vstack((P, P[np.asarray(tris, dtype=int)].mean(axis=1)))
            d2 = np.einsum("ij,ij->i", P - c, P - c)
            out.extend(P[d2 <= r2])
        except Exception:  # noqa: BLE001
            continue
        if len(out) >= 40 * n:
            break
    if not out:
        return np.empty((0, 3))
    arr = np.asarray(out, dtype=float)
    if len(arr) > 4 * n:
        arr = arr[np.linspace(0, len(arr) - 1, 4 * n).astype(int)]
    return arr


def _local_max_deviation(shape, tree, center, radius, Part, *, n: int) -> float | None:
    """Max distance from ``shape``'s surface near (center, radius) to the mesh.

    ``tree`` is a KD-tree of the input mesh points (see ``_mesh_kdtree``).
    Returns the worst nearest-neighbour distance over the sampled region points,
    or ``None`` if nothing could be sampled (guard treated as pass)."""
    if tree is None:
        return None
    pts = _region_surface_points(shape, center, radius, Part, n=n)
    if pts.shape[0] == 0:
        return None
    try:
        d, _ = tree.query(pts, k=1)
        return float(np.max(d))
    except Exception:  # noqa: BLE001
        return None


def _local_deviation_ok(prev_solid, candidate, tree, center, radius, Part,
                        config, *, edge: float | None = None,
                        feature_radius: float | None = None,
                        feature_floor: float = 0.15,
                        detail: dict | None = None) -> bool:
    """True if ``candidate``'s surface near (center, radius) does not deviate from
    the input mesh materially MORE than ``prev_solid``'s did there.

    The permanent local-artifact net (task §3): a sphere cap op that plants an
    analytic surface bulging out of (or into) the real part shows up as a big
    surface-to-mesh distance exactly in the region it touched, while leaving the
    global RTAF almost unchanged (the port_cover / patton P0s). We compare the
    candidate's local worst deviation to the previous solid's and to a resolution-
    scaled ceiling; an op that WORSENS local fidelity beyond the ceiling is
    rejected (the cap stays faceted). Degrades to a pass whenever the metric can't
    be computed (no scipy, nothing sampled) so it can never block a legitimate op.
    (Freeform / organic ops gate on their own pre-boolean deviation instead.)
    """
    if not getattr(config, "local_deviation_guard", True) or tree is None:
        return True
    n = int(getattr(config, "local_deviation_samples", 200))
    dev_after = _local_max_deviation(candidate, tree, center, radius, Part, n=n)
    if dev_after is None:
        return True
    e = float(edge) if edge else 0.0
    tol = max(config.local_deviation_max_abs,
              config.local_deviation_max_rel * e)
    dev_before = _local_max_deviation(prev_solid, tree, center, radius, Part, n=n)
    if feature_radius:
        # The absolute floor (0.6 mm) is bigger than a small feature itself: a
        # 0.9 mm gouge in an R1.04 dish passed. Scale the allowance with the
        # feature; being too strict only leaves the cap faceted.
        cap = max(feature_floor,
                  float(getattr(config, "local_deviation_max_feature_frac", 0.3))
                  * float(feature_radius))
        tol = min(tol, cap)
        if dev_before is not None:
            dev_before = min(dev_before, cap)
    ceiling = tol if dev_before is None else max(tol, dev_before)
    if detail is not None:
        detail.update(before=dev_before, after=dev_after, ceiling=ceiling)
    return dev_after <= ceiling


def build_boolean_clean_solid(
    vertices: np.ndarray,
    faces: np.ndarray,
    config: ConversionConfig,
    on_progress=None,
    reference_mesh: tuple | None = None,
):
    """Watertight faceted solid + boolean cut/fuse to make holes/cones analytic.

    More robust than sewing analytic and mesh-derived faces together (which
    needs matching topology): booleans recompute intersection geometry, so they
    tolerate the faceted mesh and the analytic tool disagreeing about exactly
    where their surfaces are. Always watertight if the base faceted solid is
    (each step reverts on failure), with far fewer faces than a fully faceted
    solid, and true round holes/bosses/countersinks.
    """
    import Part  # type: ignore

    def progress(msg: str) -> None:
        if on_progress is not None:
            on_progress(msg)

    # Each boolean cut costs O(base faces); on very dense meshes that is minutes
    # per hole, so bail early and let the caller fall through to a plain faceted
    # solid rather than spending many minutes. (Mesh decimation is the real fix.)
    limit = config.boolean_max_base_faces
    if limit is not None and len(faces) > limit:
        raise RuntimeError(
            f"mesh too dense for boolean clean-up ({len(faces):,} > {limit:,} "
            f"triangles); decimate the mesh or raise boolean_max_base_faces")

    progress("Detecting cylinders/holes")
    cylinders = detect_cylinders(vertices, faces, config)
    cones = detect_cones(vertices, faces, cylinders, config)
    progress(f"Found {len(cylinders)} cylinders, {len(cones)} cones")

    # Detector ladder (design §ladder placement): cylinders -> cones -> threads
    # -> knurling -> fillets -> ... . Threads and knurling claim their bands early
    # so they never mis-fit as swept walls or domes; both suppress to a cylinder
    # (metadata differs). Threads first (a single-family helix), then knurling
    # (bimodal crossing families) on whatever a thread didn't claim.
    claimed: set[int] = set()
    for c in cylinders:
        claimed.update(c.face_indices)
    for c in cones:
        claimed.update(c.face_indices)

    threads = _detect_threads(vertices, faces, cylinders, claimed, config, progress)
    for t in threads:
        claimed.update(t.face_indices)

    knurls = _detect_knurling(vertices, faces, cylinders, claimed, config, progress)
    for k in knurls:
        claimed.update(k.face_indices)

    # Gear / whole-outline profiles (M5.3): detected on the FULL mesh (the
    # claimed-subset swept pass fragments the tooth ring). Claim their facets so
    # the swept pass leaves them to the single whole-outline fuse.
    gear_profiles = _detect_gears(vertices, faces, config, progress)
    for g in gear_profiles:
        claimed.update(g.face_indices)

    fillets = _detect_fillets(vertices, faces, claimed, config, progress)
    for f in fillets:
        claimed.update(f.face_indices)

    # Spheres — DOME pass (M3): tessellated domes via cross-region consensus,
    # BEFORE swept walls, so a dome's latitude rows are claimed and M4 never fits
    # doomed lens ops to them. Corner blends are deferred to the BLEND pass below
    # (after swept) so a blend that is really part of a swept curved wall doesn't
    # cannibalise the sweep's facets and drop swept walls (drive_bay: 35 -> 28).
    spheres = _detect_spheres(vertices, faces, claimed, config, progress, mode="dome")
    for s in spheres:
        claimed.update(s.face_indices)

    # Snapshot the *reliable* analytic claim (cylinders, cones, threads, knurls,
    # gears, fillets, domes) BEFORE the swept + freeform passes. Those two passes
    # DETECT-but-often-REVERT on a strongly-curved cast surface (the residual RTAF
    # chain is exactly what they couldn't build), so their detected facets stay
    # faceted yet sit in ``claimed``. The region-level organic pass keys off this
    # reduced set so it can still claim the residual swept/freeform left faceted;
    # its RTAF gate then protects any swept/freeform work that DID build (a region
    # that doesn't lower the residual reverts).
    hard_claimed = set(claimed)

    # Freeform B-spline sheets (Candidate B): genuinely doubly-curved
    # height-field regions. Detected BEFORE swept walls (which would otherwise
    # mis-claim a doubly-curved shell's rows as constant-cross-section strips —
    # the double-curvature gate keeps single-curvature walls out, so this never
    # steals a legitimate sweep). Facets claimed here are removed from the swept
    # pool. Integrated by a guarded boolean below.
    # Detect swept profiles FIRST (on the analytic-unclaimed facets) so the
    # freeform claim below can see which facets arc-bearing swept walls would
    # de-facet. The profiles' facets are CLAIMED after the freeform decision (a
    # sheet that legitimately pre-empts still removes them from the swept build).
    swept_profiles: list[SweptProfile] = []
    swept_arc_faces: set[int] = set()   # original indices under arc-bearing walls
    swept_all_faces: set[int] = set()   # original indices under ANY swept wall
    swept_keep_sw: list[int] = []       # compact->original map from detection
    if config.detect_swept_walls:
        swept_keep_sw = [i for i in range(len(faces)) if i not in claimed]
        faces_sw = faces[swept_keep_sw]
        try:
            regions_sw = segment_planar(vertices, faces_sw, config)
        except Exception:  # noqa: BLE001 - detection is best-effort
            regions_sw = []
        if regions_sw:
            swept_profiles = _fit_swepts(vertices, faces_sw, regions_sw, config, progress)
            for prof in swept_profiles:
                orig = [swept_keep_sw[i] for i in prof.face_indices]
                swept_all_faces.update(orig)
                # A wall with >=1 arc segment will actually de-facet its facets;
                # a 0-arc profile (a flat strip / a mis-fit on a bump) builds
                # nothing, so it must NOT veto a freeform claim.
                if any(seg.kind == "arc" and seg.outward is not None
                       for seg in prof.segments):
                    swept_arc_faces.update(orig)

    freeform_sheets = []
    if config.fit_freeform_sheets:
        try:
            freeform_sheets = fit_freeform_sheets(vertices, faces, claimed, config)
        except Exception as exc:  # noqa: BLE001 - detection is best-effort
            progress(f"Freeform sheet detection skipped ({exc})")
            freeform_sheets = []
        # Only CONFIDENT sheets pre-empt the swept pool. A well-covered region
        # (low ``missing``) is a genuine height field the sweep would mis-fit, so
        # claiming it protects the sheet. A marginal / heavily-extrapolated sheet
        # (a split sub-region with a large inpainted skirt) must NOT steal facets
        # from swept walls that de-facet more reliably — it is still ATTEMPTED for
        # building below, but swept gets first crack and, since both ops are
        # guarded + RTAF-gated and run in order, whichever improves the surface
        # wins and the other reverts (task §1: never trade a working swept wall
        # for a doomed sheet). This is what stops an aggressive region split from
        # collapsing swept coverage (port_cover: 44 swept walls -> 0).
        # Pre-emption (claiming a sheet's facets before swept detection) is OFF by
        # default: on prismatic parts the double-curvature detector mis-fires on
        # swept walls, and a claim that then fails to build starves the swept walls
        # that would have de-faceted the region (insert_cable/countersink/bin
        # regression). With pre-emption off, swept gets first crack on ALL facets
        # and the sheets are still attempted afterwards (RTAF-gated), so a genuine
        # doubly-curved region the sweep can't fit still builds while a false
        # positive reverts. When ON, an extra buildability gate keeps a
        # confident-but-undeliverable sheet from claiming (task).
        claim_thr = config.freeform_claim_max_missing
        arc_frac_cap = config.freeform_claim_max_swept_arc_frac
        claimed_sheets = 0
        if config.freeform_claim_swept_pool:
            for sh in freeform_sheets:
                if sh.missing > claim_thr:
                    continue
                if (config.freeform_claim_requires_buildable
                        and not _sheet_is_buildable(sh, config, Part)):
                    continue
                # Swept-arc veto: don't claim a sheet whose facets arc-bearing
                # swept walls already cover (they de-facet more reliably; claiming
                # would starve their build — the P1 regressions). A genuine bump
                # has ~0 arc coverage and still claims.
                if arc_frac_cap is not None and swept_arc_faces:
                    fi = sh.face_indices
                    if fi:
                        cov = sum(1 for i in fi if i in swept_arc_faces) / len(fi)
                        if cov > arc_frac_cap:
                            continue
                claimed.update(sh.face_indices)
                claimed_sheets += 1
        if freeform_sheets:
            progress(f"Found {len(freeform_sheets)} freeform sheet region(s) "
                     f"({sum(len(s.face_indices) for s in freeform_sheets)} facets; "
                     f"{claimed_sheets} confident, claimed from swept pool)")

    # Claim the swept walls' facets (mapped back to original indices) so the blend
    # pass below leaves swept-wall corners to the sweep. (Swept profiles were
    # detected above, before the freeform claim, so the claim could see arc
    # coverage; a sheet that legitimately pre-empted has already claimed its facets,
    # and re-adding these is idempotent.)
    claimed.update(swept_all_faces)

    # Spheres — BLEND pass (M3): compact corner blends / end-cap domes on the
    # facets no cylinder/cone/fillet/dome/sweep claimed.
    blend_spheres = _detect_spheres(vertices, faces, claimed, config, progress,
                                    mode="blend")
    spheres = spheres + blend_spheres
    for s in blend_spheres:
        claimed.update(s.face_indices)

    progress("Building faceted watertight solid (base)")
    solid = build_faceted_solid(vertices, faces)
    if not _is_valid_solid(solid):
        # Decimation can leave non-manifold edges; repair them (FreeCAD's Mesh
        # kernel, safe ops only — no fixSelfIntersections, which breaks
        # watertightness) and rebuild before giving up.
        progress("  base not watertight; repairing non-manifold edges")
        rv, rf = _repair_nonmanifold(vertices, faces)
        solid = build_faceted_solid(rv, rf)
    if not _is_valid_solid(solid):
        # Self-intersecting / overlapping-body mesh (exported without a final
        # boolean union): re-solve the true outer surface with manifold3d's
        # winding-number boolean. Detection already ran on the original mesh and
        # the cut tools are purely geometric, so they apply to the resolved base.
        progress("  still invalid; resolving self-intersections (boolean union)")
        from .meshprep import resolve_self_intersections

        resolved = resolve_self_intersections(vertices, faces, on_progress=progress)
        if resolved is not None:
            rv, rf, rep = resolved
            candidate = build_faceted_solid(rv, rf)
            if _is_valid_solid(candidate):
                solid = candidate
                progress(f"  resolved: {rep['bodies']} overlapping bodies unioned "
                         f"({rep['faces_in']:,} -> {rep['faces_out']:,} facets)")
    if not _is_valid_solid(solid):
        # Last resort: OCC shape healing (ShapeFix) can close a shell that is
        # topologically closed but geometrically invalid (small self-touches).
        progress("  still invalid; attempting OCC shape healing")
        healed = _heal_solid(solid, Part)
        if healed is not None:
            solid = healed
    if not _is_valid_solid(solid):
        raise RuntimeError("base faceted solid is not watertight; cannot boolean-clean")

    # Per-feature cut + fuse-back, each reverting if it breaks validity. Applied
    # sequentially (not batched) because coaxial/nested features — e.g. a bore
    # inside a boss — must be processed in order: a batched fuse-back of the boss
    # would fill the bore. One bad feature never corrupts the rest.
    # Bounding-box growth guard: revert any cut/fuse-back that enlarges the
    # part's silhouette (a mis-detected feature — e.g. a spurious giant tilted
    # cylinder — otherwise distorts the exported dimensions by 10-30%).
    bbox_guard = config.boolean_max_bbox_growth

    # Local deviation guard (task §3): a KD-tree over the input mesh, shared by
    # every sphere/freeform/organic op below so a bulging cap/patch that leaves
    # the global RTAF flat but plants a mm-off surface locally is reverted. Built
    # once (O(faces)); None (no scipy) makes the guard a no-op. A shared mesh
    # resolution gives each op its region-local edge length for the tolerance.
    mesh_tree = None
    dev_resolution = None
    # Deviation is judged against the FULL-resolution input when the caller has
    # it (the base here is usually decimated, and decimation error would
    # otherwise loosen every guard).
    ref_v, ref_f = reference_mesh if reference_mesh is not None else (vertices, faces)
    if getattr(config, "local_deviation_guard", True) or getattr(config, "new_face_guard", True):
        mesh_tree = _mesh_kdtree(ref_v, ref_f)
        try:
            dev_resolution = mesh_resolution(vertices, faces, config)
        except Exception:  # noqa: BLE001
            dev_resolution = None

    # Hole-coverage gate (task §1b): sample points on every round bore wall so a
    # later freeform / organic CUT — whose oversized B-spline / patch tool can
    # reach across a hole and slice a chord (D-shape) through the wall — is
    # reverted if it does. Extends the existing fuse-only hole gate to those big
    # cuts. Built from the DETECTED bores (not the current solid) so it protects
    # each round hole regardless of which op runs. Not applied to the many small
    # swept lens ops: those are local wall-trues that never reach a bore, and the
    # per-op ``isInside`` probe would dominate the runtime for no protective gain.
    try:
        bore_guards = _bore_guards(cylinders, Part)
    except Exception:  # noqa: BLE001 - guard construction must not break the build
        bore_guards = []

    def _cyl_op(s, c, rc):
        r = _boolean_clean_cylinder(s, c, Part, radius=rc)
        R = float(rc) + _clean_cut_eps(float(rc))
        reach = R + abs(float(c.axial_max) - float(c.axial_min)) + 5.0
        ok_f, dev, tol = _new_face_check(s, r, mesh_tree, ("Cylinder",), R,
                                         c.axis_point, reach, config,
                                         feature_edge=_facet_edge(vertices, faces,
                                                                  c.face_indices))
        if not ok_f:
            progress(f"  cylinder reverted: R={rc:.2f} surface is {dev:.2f} mm off the "
                     f"input (> {tol:.2f}; not a real hole/boss)")
            raise ValueError("cylinder new-face guard")
        return r

    cyl_ok = 0
    for i, cyl in enumerate(cylinders):
        r_cut = _design_radius(vertices, faces, cyl.axis_dir, cyl.axis_point,
                               cyl.face_indices, cyl.radius)
        solid, ok = _try_boolean_step(
            solid, lambda s, c=cyl, rc=r_cut: _cyl_op(s, c, rc),
            max_bbox_growth=bbox_guard)
        cyl_ok += ok
        if (i + 1) % 10 == 0 or i + 1 == len(cylinders):
            progress(f"  cylinders cleaned {cyl_ok}/{i + 1} of {len(cylinders)}")

    cone_ok = 0
    for cone in cones:
        solid, ok = _try_boolean_step(
            solid, lambda s, c=cone: _boolean_clean_cone(s, c, Part),
            max_bbox_growth=bbox_guard)
        cone_ok += ok

    # Threads (M5.2) then knurls (M5.1): suppress each band to its nominal
    # cylinder (pitch diameter for threads, mid-surface for knurls). Boss-> fuse,
    # bore/internal-> cut, each reverting on invalidity. Metadata is captured
    # separately in stats; here we only true up the geometry.
    thread_ok = 0
    for th in threads:
        solid, ok = _try_boolean_step(
            solid, lambda s, t=th: _boolean_clean_thread(s, t, Part),
            max_bbox_growth=bbox_guard)
        thread_ok += ok
    if threads:
        progress(f"  threads suppressed {thread_ok}/{len(threads)}")

    knurl_ok = 0
    for kn in knurls:
        solid, ok = _try_boolean_step(
            solid, lambda s, k=kn: _boolean_clean_knurl(s, k, Part),
            max_bbox_growth=bbox_guard)
        knurl_ok += ok
    if knurls:
        progress(f"  knurls suppressed {knurl_ok}/{len(knurls)}")

    # Fillets last: a concave fillet cuts, a convex one fuses its rounded-corner
    # sector, each reverting on invalidity so a bad fillet never breaks the solid.
    fillet_ok = 0
    for fl in fillets:
        solid, ok = _try_boolean_step(
            solid, lambda s, f=fl: _boolean_clean_fillet(s, f, Part),
            max_bbox_growth=bbox_guard)
        fillet_ok += ok
    if fillets:
        progress(f"  fillets cleaned {fillet_ok}/{len(fillets)}")

    # Swept walls last: one lens op (cut for concave, guarded fuse for convex)
    # per fitted arc segment, each reverting on invalidity. If the whole batch
    # introduces artifact radii the pre-swept solid didn't have (seen when lens
    # ops nibble at a spherical dome's latitude rows — M3 geometry), the batch
    # is rolled back wholesale: swept reconstruction must never turn an
    # artifact-free part into a dual-output one.
    detected_r = sorted({round(c.radius, 3) for c in cylinders}
                        | {round(f.radius, 3) for f in fillets}
                        | {round(t.nominal_radius, 3) for t in threads}
                        | {round(t.suppress_radius, 3) for t in threads}
                        | {round(k.nominal_radius, 3) for k in knurls}
                        | {round(k.suppress_radius, 3) for k in knurls}
                        | {round(seg.radius, 3) for p in swept_profiles
                           for seg in p.segments if seg.kind == "arc"})
    # Gear whole-outline extrusions (M5.3): a repeated-arc region wrapping the
    # axis (detected up-front on the full mesh) is fused as ONE extruded solid,
    # BEFORE the per-arc lens ops. The fuse fills any central bore (the outline is
    # a solid disk with teeth), so the bore/hole cylinders are RE-CUT afterwards
    # (design: bore cut after gear fuse, ladder discipline). Guarded throughout.
    gear_ops, gear_ok = 0, 0
    if gear_profiles:
        solid, gear_ops, gear_ok = _apply_gear_extrusions(
            solid, gear_profiles, Part, progress, bbox_guard=bbox_guard, config=config)
        if gear_ok:
            # Re-cut the internal (hole) cylinders the gear fuse filled.
            for cyl in cylinders:
                if cyl.outward:
                    continue
                r_cut = _design_radius(vertices, faces, cyl.axis_dir, cyl.axis_point,
                                       cyl.face_indices, cyl.radius)
                solid, _ok = _try_boolean_step(
                    solid, lambda s, c=cyl, rc=r_cut: _boolean_clean_cylinder(
                        s, c, Part, radius=rc),
                    max_bbox_growth=bbox_guard)

    pre_swept = solid.copy()
    pre_rogue = set(_rogue_radii(solid, detected_r))
    solid, swept_ops, swept_arcs_ok, swept_walls_ok = _apply_swept_lens_ops(
        solid, swept_profiles, Part, progress, config=config,
        mesh_tree=mesh_tree, resolution=dev_resolution)
    # ``swept_arcs_ok`` counts arc lens ops (for the features-cleaned tally, which
    # is arc-op granular); ``swept_walls_ok`` counts distinct walls (for the
    # reported ``swept_walls_built``, commensurable with ``swept_walls_detected``).
    swept_ok = swept_arcs_ok

    # removeSplitter is an optimization; on shells dense with fresh boolean
    # seams it can occasionally produce an invalid solid — AND the underlying
    # OCC call can corrupt the *input* shape in place (shared internal shape
    # data), so simplify a snapshot and keep whichever is a valid solid.
    backup = solid.copy()
    simplified = _safe_remove_splitter(solid, Part)
    solid = simplified if _is_valid_solid(simplified) else backup
    solid, slivers_removed = _defeature_sliver_chains(solid, config, Part, progress)

    if swept_ok and set(_rogue_radii(solid, detected_r)) - pre_rogue:
        progress("  swept ops introduced artifact radii; rolling back swept ops")
        swept_ok = 0
        swept_walls_ok = 0
        backup = pre_swept.copy()
        simplified = _safe_remove_splitter(pre_swept, Part)
        solid = simplified if _is_valid_solid(simplified) else backup
        solid, slivers_removed = _defeature_sliver_chains(solid, config, Part, progress)

    # Spheres (M3) after the swept block: a sphere fuse reshapes wall geometry a
    # swept lens op keys off, so doing spheres first can make the swept ops miss
    # (seen in the sew tier on the tweezer). A convex dome fuses its cap ball, a
    # concave dish cuts, each reverting on invalidity so a bad sphere never breaks
    # the solid.
    sphere_ok = 0
    if spheres and _is_valid_solid(solid):
        solid, sphere_ok = _apply_sphere_ball_ops(
            solid, spheres, Part, progress, bbox_guard=bbox_guard, config=config,
            mesh_tree=mesh_tree, resolution=dev_resolution)
        progress(f"  spheres cleaned {sphere_ok}/{len(spheres)}")

    # Freeform B-spline sheets (Candidate B): last, on a valid solid, each
    # adopted only if it validates, stays bbox-stable, and lowers RTAF.
    freeform_ops = 0
    freeform_ok = 0
    if freeform_sheets and _is_valid_solid(solid):
        solid, freeform_ops, freeform_ok = _apply_freeform_sheets(
            solid, freeform_sheets, config, Part, progress,
            vertices=vertices, faces=faces, bore_guards=bore_guards)
        if freeform_ok:
            backup = solid.copy()
            simplified = _safe_remove_splitter(solid, Part)
            solid = simplified if _is_valid_solid(simplified) else backup
            progress(f"  freeform sheets built {freeform_ok}/{freeform_ops}")

    # Region-level Candidate A: rebuild the large residual organic region(s) the
    # analytic + freeform passes left faceted (a cast top that wraps too much to be
    # an injective height field) as Catmull-Clark patch shells, integrated by the
    # same guarded extrude+cut boolean. Runs last, on the true residual; each region
    # is RTAF/bbox-gated so a region that doesn't validly de-facet reverts.
    organic_regions_detected = 0
    organic_regions_built = 0
    organic_region_detail: list = []
    if config.organic_region_patches and _is_valid_solid(solid):
        (solid, organic_regions_detected, organic_regions_built,
         organic_region_detail) = _apply_organic_regions(
            solid, vertices, faces, hard_claimed, config, Part, progress,
            bore_guards=bore_guards)
        if organic_regions_built:
            backup = solid.copy()
            simplified = _safe_remove_splitter(solid, Part)
            solid = simplified if _is_valid_solid(simplified) else backup
            progress(f"  organic regions built {organic_regions_built}/"
                     f"{organic_regions_detected}")

    total = (len(cylinders) + len(cones) + len(threads) + len(knurls)
             + len(fillets) + len(spheres) + swept_ops + gear_ops + freeform_ops
             + organic_regions_detected)
    cleaned = (cyl_ok + cone_ok + thread_ok + knurl_ok + fillet_ok
               + sphere_ok + swept_ok + gear_ok + freeform_ok
               + organic_regions_built)
    progress(f"Boolean clean-up: {cleaned}/{total} features replaced with analytic geometry "
             f"({total - cleaned} left faceted)")

    solids = getattr(solid, "Solids", [])
    is_solid = bool(solids) and solids[0].isValid()

    # Artifact check: every cylindrical face in the result should sit at (near)
    # a detected hole radius. Oversize-cut rings or partial-radius slivers left
    # by booleans on intersecting holes show up as faces at *other* radii — those
    # cause downstream CAD issues, so we flag them and the caller rejects the
    # result rather than shipping artifacts.
    rogue = _rogue_radii(solid, detected_r)
    artifact_free = len(rogue) == 0

    stats = {
        "faces_in": int(len(faces)),
        "faces_out": len(solid.Faces),
        "cylinders_detected": len(cylinders),
        "cylinder_faces": cyl_ok,
        "cones_detected": len(cones),
        "cone_faces": cone_ok,
        "threads_detected": len(threads),
        "threads_built": thread_ok,
        "threads": [t.as_dict() for t in threads],
        "knurling_detected": len(knurls),
        "knurling_built": knurl_ok,
        "knurling": [k.as_dict() for k in knurls],
        "fillets_detected": len(fillets),
        "fillet_faces": fillet_ok,
        "fillet_radius_source": _radius_source_breakdown(fillets),
        "spheres_detected": len(spheres),
        "spheres_built": sphere_ok,
        "spheres": [s.as_dict() for s in spheres],
        "cylinders": [c.as_dict() for c in cylinders],
        "cones": [c.as_dict() for c in cones],
        "fillets": [f.as_dict() for f in fillets],
        "swept_walls_detected": len(swept_profiles),
        "swept_walls_built": swept_walls_ok,
        "swept_arc_ops": swept_ops,
        "swept_arcs_built": swept_ok,
        "gears_detected": len(gear_profiles),
        "gears_built": gear_ok,
        "gears": [{"segments": len(p.segments), "arcs": p.n_arcs,
                   "lines": p.n_lines, "splines": p.n_splines,
                   "extent": round(p.axial_max - p.axial_min, 3),
                   "closed": p.closed} for p in gear_profiles],
        "swept_tangency_snaps": sum(p.tangency_snaps for p in swept_profiles),
        "swept_slivers_removed": slivers_removed,
        "swept_detail": [p.as_dict() for p in swept_profiles],
        "freeform_sheets_detected": len(freeform_sheets),
        "freeform_sheets_built": freeform_ok,
        "freeform_detail": [s.as_dict() for s in freeform_sheets],
        "organic_regions_detected": organic_regions_detected,
        "organic_regions_built": organic_regions_built,
        "organic_region_detail": organic_region_detail,
        "boolean_cleaned": cleaned,
        "boolean_failed": total - cleaned,
        "artifact_free": artifact_free,
        "rogue_radii": sorted(set(rogue)),
        "is_solid": is_solid,
    }
    return solid, stats


def _rogue_radii(solid, detected_r) -> list:
    """Cylinder-face radii in ``solid`` that match no detected feature radius."""
    rogue = []
    try:
        for fc in solid.Faces:
            if fc.Surface.TypeId == "Part::GeomCylinder":
                r = fc.Surface.Radius
                if not any(abs(r - d) <= 0.05 * d + 0.05 for d in detected_r):
                    rogue.append(round(r, 3))
    except Exception:  # noqa: BLE001 - a scan failure must not break the build
        pass
    return sorted(set(rogue))


def _face_plane_normal(face) -> np.ndarray:
    """Unit normal of a planar face's surface (its plane Axis)."""
    n = face.Surface.Axis
    v = np.array([n.x, n.y, n.z], float)
    return v / (np.linalg.norm(v) or 1.0)


def _defeature_sliver_chains(solid, config: ConversionConfig, Part, progress):
    """Remove micro-sliver planar faces that drag large flats into smooth
    chains (M4 cleanup; see docs/CURVED_FEATURES.md §6a).

    Decimation and boolean seams leave near-zero-area planar wedges tilted a
    few degrees off an adjacent big flat. Geometrically they are noise, but
    the RTAF smooth-chain construction (correctly) links them to the flat —
    one 0.05 mm^2 sliver can mark a 20,000 mm^2 wall as residual tessellation.
    OCC defeaturing removes the sliver faces and heals the gap by extending
    their neighbours; since only chains consisting of ONE dominant face plus a
    handful of sub-``swept_sliver_max_area`` slivers are touched, the healed
    geometry differs by a sliver-sized amount (volume-guarded, reverts
    wholesale on any doubt).

    Returns ``(solid, n_removed)``.
    """
    if not (config.detect_swept_walls and config.swept_defeature_slivers):
        return solid, 0
    try:
        faces = list(solid.Faces)
    except Exception:  # noqa: BLE001
        return solid, 0
    n = len(faces)
    if n == 0 or n > 20000:
        return solid, 0
    try:
        is_plane = [f.Surface.TypeId == "Part::GeomPlane" for f in faces]
        normals = [_face_plane_normal(faces[i]) if is_plane[i] else None
                   for i in range(n)]
        edge_map: dict = {}
        for fi, f in enumerate(faces):
            for e in f.Edges:
                k = _rtaf_edge_key(e)
                if k is not None:
                    edge_map.setdefault(k, set()).add(fi)
        lo, hi = float(config.rtaf_angle_lo), float(config.rtaf_angle_hi)
        adj: dict[int, set[int]] = {i: set() for i in range(n)}
        for fs in edge_map.values():
            fl = sorted(fs)
            for a_i in range(len(fl)):
                for b_i in range(a_i + 1, len(fl)):
                    a, b = fl[a_i], fl[b_i]
                    if not (is_plane[a] and is_plane[b]):
                        continue
                    d = min(abs(float(normals[a] @ normals[b])), 1.0)
                    ang = math.degrees(math.acos(d))
                    if lo < ang < hi:
                        adj[a].add(b)
                        adj[b].add(a)
        seen: set[int] = set()
        slivers: list[int] = []
        max_area = float(config.swept_sliver_max_area)
        for i in range(n):
            if i in seen or not adj[i]:
                continue
            comp, stack = [], [i]
            seen.add(i)
            while stack:
                x = stack.pop()
                comp.append(x)
                for y in adj[x]:
                    if y not in seen:
                        seen.add(y)
                        stack.append(y)
            if len(comp) < config.rtaf_min_chain:
                continue
            small = [x for x in comp if faces[x].Area < max_area]
            # Only the unambiguous case: one dominant face + a few slivers.
            if 0 < len(small) <= 4 and len(small) == len(comp) - 1:
                slivers.extend(small)
        if not slivers or len(slivers) > 80:
            return solid, 0
        candidate = solid.defeaturing([faces[i] for i in slivers])
        solids = getattr(candidate, "Solids", [])
        if len(solids) != 1 or not solids[0].isValid():
            return solid, 0
        if abs(candidate.Volume - solid.Volume) > 5.0:
            return solid, 0
        _check_no_self_intersection(candidate)
        progress(f"  defeatured {len(slivers)} sliver face(s) off smooth chains")
        return candidate, len(slivers)
    except Exception:  # noqa: BLE001 - cleanup is best-effort; keep the solid
        return solid, 0


def _rtaf_edge_key(edge, ndig: int = 4):
    """A tolerance-rounded key identifying an edge by its endpoints + midpoint.

    Two faces share an edge when they contribute an edge with the same key; the
    rounding bridges the FP noise between a face's copy of a shared edge and its
    neighbour's. Mirrors the prototype (diagnosis/step_strips.py)."""
    try:
        vs = edge.Vertexes
        if len(vs) >= 2:
            a = (round(vs[0].X, ndig), round(vs[0].Y, ndig), round(vs[0].Z, ndig))
            b = (round(vs[1].X, ndig), round(vs[1].Y, ndig), round(vs[1].Z, ndig))
            lo, hi = (a, b) if a <= b else (b, a)
        else:  # closed edge (full circle) — no endpoints
            c = edge.CenterOfMass
            lo = hi = (round(c.x, ndig), round(c.y, ndig), round(c.z, ndig))
        m = edge.CenterOfMass
        return (lo, hi, (round(m.x, ndig), round(m.y, ndig), round(m.z, ndig)))
    except Exception:  # noqa: BLE001
        return None


def compute_rtaf(shape, config: ConversionConfig) -> dict:
    """Residual Tessellation Area Fraction of an output solid (design §6a).

    RTAF = area(planar faces in smooth chains of length >= rtaf_min_chain) /
           total face area, where a *smooth chain* is a connected component over
           shared edges of planar faces whose pairwise normal angle is in
           (rtaf_angle_lo, rtaf_angle_hi) degrees. This captures the area a human
           reads as "faceted" — a tessellated curve arriving as a fan of
           near-tangent flat panels — regardless of whether the pipeline counted
           the underlying facets as skipped (gap-filled patches and built-as-thin
           -strips both produce the signature, so one number catches both).

    Returns a dict with ``rtaf`` (float in [0,1]) plus supporting counts, or
    ``{"rtaf": None, "skipped": <reason>}`` when disabled/too large/failed. Never
    raises — quality metrics must not break a conversion.
    """
    out: dict = {"rtaf": None}
    if not config.compute_rtaf:
        out["skipped"] = "disabled"
        return out
    try:
        faces = list(shape.Faces)
    except Exception as exc:  # noqa: BLE001
        out["skipped"] = f"no faces ({exc})"
        return out
    n = len(faces)
    if n == 0:
        out["skipped"] = "no faces"
        return out
    cap = config.rtaf_max_faces
    if cap is not None and n > cap:
        out.update(skipped=f"face count {n} > rtaf_max_faces {cap}", faces=n)
        return out

    try:
        is_plane = [f.Surface.TypeId == "Part::GeomPlane" for f in faces]
        areas = [float(f.Area) for f in faces]
        total_area = float(sum(areas))
        normals = [_face_plane_normal(faces[i]) if is_plane[i] else None
                   for i in range(n)]

        # Build face adjacency by shared-edge key.
        edge_map: dict = {}
        for fi, f in enumerate(faces):
            for e in f.Edges:
                k = _rtaf_edge_key(e)
                if k is not None:
                    edge_map.setdefault(k, set()).add(fi)

        lo = float(config.rtaf_angle_lo)
        hi = float(config.rtaf_angle_hi)
        adj: dict[int, set[int]] = {i: set() for i in range(n)}
        for fs in edge_map.values():
            fl = sorted(fs)
            for a_i in range(len(fl)):
                for b_i in range(a_i + 1, len(fl)):
                    a, b = fl[a_i], fl[b_i]
                    if not (is_plane[a] and is_plane[b]):
                        continue
                    d = min(abs(float(normals[a] @ normals[b])), 1.0)
                    ang = math.degrees(math.acos(d))
                    if lo < ang < hi:
                        adj[a].add(b)
                        adj[b].add(a)

        # Connected components of smooth-linked planar faces; keep those >= min.
        seen: set[int] = set()
        chain_faces: set[int] = set()
        n_chains = 0
        largest = 0
        for i in range(n):
            if i in seen or not adj[i]:
                continue
            comp, stack = [], [i]
            seen.add(i)
            while stack:
                x = stack.pop()
                comp.append(x)
                for y in adj[x]:
                    if y not in seen:
                        seen.add(y)
                        stack.append(y)
            if len(comp) >= config.rtaf_min_chain:
                n_chains += 1
                largest = max(largest, len(comp))
                chain_faces.update(comp)

        chain_area = float(sum(areas[i] for i in chain_faces))
        rtaf = chain_area / total_area if total_area > 1e-12 else 0.0
        out.update(
            rtaf=round(rtaf, 4),
            faces=n,
            planar_faces=int(sum(is_plane)),
            chain_faces=len(chain_faces),
            smooth_chains=n_chains,
            largest_chain=largest,
            total_area_mm2=round(total_area, 1),
        )
    except Exception as exc:  # noqa: BLE001 - metric is best-effort
        out.update(rtaf=None, skipped=f"error ({exc})")
    return out


def export_step(shape, out_path: str | Path) -> None:
    """Write ``shape`` to a STEP file."""
    shape.exportStep(str(out_path))


def revalidate_step(out_path: str | Path, expected_solids: int | None = None) -> dict:
    """Re-read an exported STEP and check the solid(s) survived the round-trip.

    Some defects — most notably self-intersecting wires produced by sliver
    triangles after aggressive decimation — pass ``isValid()`` in memory but
    only manifest when OCC writes the shape to STEP and reads it back (the
    write/read re-derives wire geometry). This re-reads the file and confirms:
    it loads, has at least one solid, the first solid ``isValid()``, and — when
    ``expected_solids`` is given — the solid count matches what we wrote.

    Returns a dict with ``valid`` (bool) and, on failure, a ``reason`` string.
    Never raises for geometry problems (they are reported via the dict); only a
    genuinely unreadable file surfaces as ``valid=False`` with the read error.
    """
    import Part  # type: ignore

    info: dict = {"path": str(out_path)}
    try:
        shape = Part.Shape()
        shape.read(str(out_path))
    except Exception as exc:  # noqa: BLE001
        info.update(valid=False, reason=f"STEP unreadable: {exc}")
        return info

    solids = getattr(shape, "Solids", [])
    info["num_solids"] = len(solids)
    if not solids:
        info.update(valid=False, reason="no solids in re-read STEP")
        return info
    if not solids[0].isValid():
        info.update(valid=False, reason="re-read solid isValid() is False")
        return info
    if expected_solids is not None and len(solids) != expected_solids:
        info.update(valid=False,
                    reason=f"solid count changed ({expected_solids} -> {len(solids)})")
        return info
    info["valid"] = True
    return info


def _reread_valid(shape, Part, progress=None) -> bool:
    """Write ``shape`` to a temp STEP and confirm it re-reads as a valid solid.

    Used by the reconstructed tier's export back-off (P0-3): some boolean-op
    defects pass ``isValid()`` in memory but re-read invalid from a written STEP.
    Best-effort — a write/read error is treated as "not valid" so the caller
    backs off conservatively. Never raises.
    """
    import tempfile

    tmp = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".step", delete=False) as fh:
            tmp = fh.name
        shape.exportStep(tmp)
        reread = Part.Shape()
        reread.read(tmp)
        solids = getattr(reread, "Solids", [])
        return bool(solids) and solids[0].isValid()
    except Exception as exc:  # noqa: BLE001
        if progress is not None:
            progress(f"  re-read check failed ({exc}); treating as invalid")
        return False
    finally:
        if tmp is not None:
            try:
                Path(tmp).unlink()
            except OSError:
                pass

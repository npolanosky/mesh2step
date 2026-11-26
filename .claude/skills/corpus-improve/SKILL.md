---
name: corpus-improve
description: Review new meshes in the mesh2step failure corpus (files users flagged or that failed on the Harbor web app), diagnose why the solver produced artifacts or ran slowly, fix the solver, verify against the whole corpus with no regressions, commit, and deploy the new version to the Harbor server. Use when the user asks to review/triage the corpus, look at a failed or flagged upload, improve the solver on recent failures, or ship a new mesh2step build to Harbor.
---

# Corpus review → solver fix → Harbor deploy

The mesh2step web app on Harbor saves failed and user-flagged uploads into a
**failure corpus** (STL + `manifest.json` entry with category and error). This
skill turns new corpus entries into solver improvements and ships them.

FreeCAD is **not** installed on the dev machine. Everything that runs FreeCAD
happens on Harbor (`ssh harbor`, user `claude`) inside throwaway containers of
the production image. All of it is wrapped by `scripts/harbor/harbor.py`; use
it rather than hand-rolled docker commands (the details below are why).

## Ground rules
- Never modify the live `mesh2step-web` container except via `harbor.py deploy` / `rollback`.
  Throwaway `docker run --rm` containers are fine. No sudo is needed for any step.
- Diagnose with evidence (measured deviations, volumes, face types, timings) before changing
  code. Prefer root-cause fixes in the stage that introduced the error over downstream guards.
- A fix is not done until the WHOLE corpus has been re-run and compared to a baseline.
- Commit locally. Do not push unless `git push` works without prompting — the user is
  setting GitHub up separately; if push needs credentials, skip it and say so.

## Workflow

### 1. Pull and triage the corpus
```bash
python3 scripts/harbor/harbor.py status        # live image, corpus mount path, health
python3 scripts/harbor/harbor.py pull-corpus   # rsync to tests/data/corpus, lists NEW entries
```
The corpus mount path is read from the live container (it moves when the repo moves).

**User notes are the starting point.** When flagging in the web app the user can describe
what is wrong ("hex caps came out round", "side wall wavy near the clip"). They are stored on
the manifest entry as `notes: [{date, note, job_id}]` (also on the flag's history event).
`pull-corpus` prints notes for new entries and new notes on existing entries;
`harbor.py notes` lists every entry with notes. Treat each note as an acceptance criterion:
the diagnosis must locate that feature, and the fix is not done until the measurements show
that feature correct. A file whose only change is a new note still needs review.

Each note carries the `job_id`: `/opt/mesh2step/data/web/jobs/<job_id>/` on Harbor holds
`job.json` (options + full progress log of the conversion the user looked at) and its
outputs — copy them, never edit. Use the job's options for the eval (`--options`) when they
differ from the defaults.

Only ask the user what they saw if there is no note and the artifact is not obvious from
the metrics.

### 2. Baseline metrics
```bash
python3 scripts/harbor/harbor.py stage base --ref HEAD
python3 scripts/harbor/harbor.py eval base --jobs 8                 # whole corpus
python3 scripts/harbor/harbor.py eval base --match "<new file>"     # or just the new ones
```
Each file gets `result.json`: time, method, solids/validity, surface types, volume error %,
bbox diff, two-sided deviation (mean/p99/p99.9/max) and **clusters** of points deviating
> 0.3 mm with their centre/extent — the clusters tell you *where* the artifact is.
Results land in `tests/data/corpus/.eval/<name>/`.

### 3. Diagnose (delegate per file)
For each new failure, spawn a subagent (general-purpose) with: the file path, **the user's
notes verbatim**, its `result.json` + progress log, the job log if any, the relevant source
files, and these
constraints: diagnosis only, no edits under `src/`/`tests/`, scratch work in the session
scratchpad, may run throwaway containers on Harbor, must not touch the live container,
`/opt/mesh2step/data`, Portainer, or sudo. Ask for: artifact locations by feature type,
root cause traced to file:line with evidence, a per-stage timing table, and ranked fixes
each with a verification idea. Run independent files' agents in parallel.

Lessons from past diagnoses — check these first:
- **Bisect the pipeline by measuring intermediates against the input**: repaired mesh,
  decimated mesh, sew-tier solid, boolean-tier solid. The Deckelhalter 4.6 mm wall error was
  FreeCAD `fixCaps` in mesh repair, not the solver — found only by measuring each stage.
- An orphan face (no shared edge) makes `Part.Shell` reject the whole face list.
- Any cut/fuse tool sized by the part diagonal can hit unrelated features in its shadow.
- Partial-coverage fits (arcs) must never be built as full primitives.
- Guards with absolute floors (mm) can exceed small features; scale them with feature size.
- Judge an op by its OWN new face against the full-resolution input (`_new_face_check`), not
  by a region before/after comparison: existing error in a region hides new error (dock: wrong
  "holes" and "spheres" on a freeform shell) and also vetoes good ops.
- A swept profile merges walls of different lengths; each arc needs its own axial range.
- Forcing a different tier is not automatically better: a part whose sew tier "closed" after
  disabling repair ops got WORSE (sew-tier truing is weaker). Judge tier changes by end metrics.
- Sub-mm features sit below typical mesh noise (~0.3 mm): don't reject them below that floor.
- Experiments in throwaway containers need `-e PYTHONPATH=/opt/mesh2step-state/mesh2step/pydeps/py3.11-x86_64`
  or manifold3d is silently missing and results diverge from production (`eval_one.py` and
  `harbor.py test` already handle this). Put a hard `timeout` on every experiment.
- Some corpus files are pathologically slow (`sw belt cover 2.stl`: 3.7 h in production); the
  eval timeout (45 min) marks them `timeout` in both runs — that is not a regression.

### 4. Fix
Edit `src/`. Add a regression test for each root cause (synthetic, FreeCAD-gated like
`tests/test_collapse_guards.py`; corpus STLs stay out of git).

### 5. Verify — all gates must pass
```bash
python3 scripts/harbor/harbor.py stage dev            # working tree
python3 scripts/harbor/harbor.py test dev             # pytest in the image against dev
python3 scripts/harbor/harbor.py test base            # same, original code, for comparison
python3 scripts/harbor/harbor.py eval dev --jobs 8
python3 scripts/harbor/harbor.py compare base dev
```
- Tests: no new failures vs `base`. Known image-environment failures (FreeCAD 0.20.2 in the
  image): `test_shell_from_faces_flattens_a_compound`,
  `test_freeform_reconstruction_plants_bspline_and_drops_rtaf`. (`harbor.py test` installs
  `httpx2` so `test_webapp.py` runs too.)
- `compare`: the target files improve, and **no file is flagged** (WORSE-DEV / WORSE-VOL /
  WORSE-BBOX / LOST-SOLID / SLOWER / DEV error). Investigate every flag; a fix that helps one
  file and hurts another is not done.
- `harbor.py test` refuses to run if `mesh2step` resolves outside `/repo` — the image also has
  an installed copy, and testing that one silently tests old code.

### 6. Commit
Commit only the solver/test changes (leave unrelated dirty files alone), with a message that
states each root cause and the before → after metrics. Then push only if it works without
prompting (see ground rules).

### 7. Deploy to Harbor
```bash
python3 scripts/harbor/harbor.py deploy              # builds mesh2step-web:<sha> from HEAD
python3 scripts/harbor/harbor.py status
```
`deploy` builds from the **commit** (not uncommitted edits) on Harbor, refuses to swap while
web jobs are running/queued (`--force` overrides — ask the user first), recreates the
container from `docker inspect` of the old one (Portainer's compose file for stack #62 is
missing, so compose can't be used), health-checks `/api/health`, and auto-rolls back on
failure. The old container stays as `mesh2step-web-prev`; `harbor.py rollback` restores it.
`--corpus <host path>` repoints the corpus mount (needed if the repo moved on Harbor; the
container's uid 10001 needs `setfacl -R -m u:10001:rwX -m d:u:10001:rwX` on that dir).

Local builds are tagged `mesh2step-web:<sha>`, not the GHCR tag: if someone redeploys the
stack from Portainer with "pull latest", it will revert to the old GHCR image until CI runs.

### 8. Report
Tell the user: what each new corpus file's problem was (and, for each user note, whether
that feature is now right, with the measurement), the root causes, the fixes, the
before → after table for the target files, the corpus-wide regression result, test results
(with any environment-caused failures named), the commit hash, and the deployed image.

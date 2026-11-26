#!/usr/bin/env python3
"""Local driver for the corpus-review → solver-fix → deploy loop on Harbor.

Everything heavy runs on Harbor (`ssh harbor`) inside throwaway containers of
the production image, because FreeCAD is not installed on the dev machine.

  harbor.py pull-corpus                 rsync the live failure corpus to tests/data/corpus
                                        (lists new entries and any new user notes)
  harbor.py notes                       every corpus entry with user notes
  harbor.py stage NAME [--ref REF]      copy a tree to /tmp/m2s_dev/NAME (worktree, or a git ref)
  harbor.py test NAME [-- pytest args]  run pytest in the image against that tree
  harbor.py eval NAME [--match S ...]   convert corpus files with that tree, collect metrics
  harbor.py compare BASE DEV            side-by-side metrics table, regressions flagged
  harbor.py deploy [--ref HEAD]         build image from REF on Harbor, swap the live container
  harbor.py rollback                    restore the previous container
  harbor.py status                      live container image + health

Results are copied to tests/data/corpus/.eval/<NAME>/ (git-ignored with the corpus).
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HOST = "harbor"
REMOTE = "/tmp/m2s_dev"
NAME = "mesh2step-web"
LOCAL_CORPUS = REPO / "tests" / "data" / "corpus"
EVAL_DIR = LOCAL_CORPUS / ".eval"
TREE_PATHS = ["src", "tests", "scripts", "pyproject.toml", "README.md", "LICENSE", "docker"]


def ssh(cmd: str, check=True, capture=False) -> str:
    p = subprocess.run(["ssh", "-o", "BatchMode=yes", HOST, cmd],
                       text=True, capture_output=capture)
    if check and p.returncode != 0:
        sys.exit(f"remote command failed ({p.returncode}): {cmd}\n{p.stderr if capture else ''}")
    return (p.stdout or "").strip() if capture else ""


def live() -> dict:
    return json.loads(ssh(f"docker inspect {NAME}", capture=True))[0]


def live_image() -> str:
    return live()["Config"]["Image"]


def corpus_source() -> str:
    c = live()
    src = next((m["Source"] for m in c["Mounts"] if m["Destination"] == "/data/corpus"), None)
    if not src:
        sys.exit("live container has no /data/corpus mount")
    return src


def _notes(entry: dict) -> list[str]:
    return [n.get("note", "") for n in entry.get("notes") or [] if n.get("note")]


def cmd_pull_corpus(a):
    src = corpus_source()
    before = _manifest_keys()
    notes_before = {k: len(_notes(e)) for k, e in _manifest().get("files", {}).items()}
    LOCAL_CORPUS.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", "--exclude", ".write-probe", "--exclude", ".eval",
                    "-e", "ssh -o BatchMode=yes", f"{HOST}:{src}/", f"{LOCAL_CORPUS}/"],
                   check=True)
    new = _manifest_keys() - before
    m = _manifest()
    print(f"corpus source on Harbor: {src}")
    print(f"{len(m.get('files', {}))} manifest entries, {len(new)} new:")
    for k in new:
        e = m["files"][k]
        print(f"  [{e.get('category')}] {e.get('file')}  first_seen={e.get('first_seen')}")
        print(f"      {str(e.get('error', ''))[:200]}")
        for n in e.get("notes") or []:
            print(f"      NOTE ({n.get('date')}, job {n.get('job_id')}): {n.get('note')}")
    renoted = [k for k, e in m.get("files", {}).items()
               if k not in new and len(_notes(e)) > notes_before.get(k, 0)]
    if renoted:
        print(f"{len(renoted)} existing entr(ies) with NEW notes:")
        for k in renoted:
            e = m["files"][k]
            print(f"  [{e.get('category')}] {e.get('file')}")
            for n in (e.get("notes") or [])[notes_before.get(k, 0):]:
                print(f"      NOTE ({n.get('date')}, job {n.get('job_id')}): {n.get('note')}")


def cmd_notes(a):
    """Every corpus entry that carries user notes (from the local copy)."""
    m = _manifest()
    rows = [(e, e.get("notes") or []) for e in m.get("files", {}).values() if e.get("notes")]
    if not rows:
        print("no notes in the local corpus manifest (run pull-corpus first)")
    for e, notes in sorted(rows, key=lambda r: r[1][-1].get("date", ""), reverse=True):
        print(f"[{e.get('category')}] {e.get('file')}")
        for n in notes:
            print(f"    {n.get('date')}  job {n.get('job_id')}: {n.get('note')}")


def _manifest() -> dict:
    p = LOCAL_CORPUS / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _manifest_keys() -> set:
    return set(_manifest().get("files", {}))


def cmd_stage(a):
    dest = f"{REMOTE}/{a.name}"
    ssh(f"rm -rf {shlex.quote(dest)} && mkdir -p {shlex.quote(dest)}")
    if a.ref:
        with tempfile.NamedTemporaryFile(suffix=".tar") as t:
            subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", "-o", t.name,
                            a.ref, *[p for p in TREE_PATHS if (REPO / p).exists()]], check=True)
            subprocess.run(["scp", "-q", "-o", "BatchMode=yes", t.name, f"{HOST}:{dest}.tar"],
                           check=True)
        ssh(f"tar -xf {dest}.tar -C {dest} && rm {dest}.tar")
        sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", a.ref],
                             capture_output=True, text=True).stdout.strip()
        label = f"git {a.ref} ({sha})"
    else:
        subprocess.run(["rsync", "-a", "--exclude", "__pycache__", "--exclude", "tests/data/corpus",
                        "-e", "ssh -o BatchMode=yes",
                        *[p for p in TREE_PATHS if (REPO / p).exists()], f"{HOST}:{dest}/"],
                       cwd=REPO, check=True)
        label = "working tree"
    # tests/data samples (not the corpus) are needed by the test suite
    subprocess.run(["rsync", "-a", "--exclude", "corpus", "--exclude", "community",
                    "-e", "ssh -o BatchMode=yes", "tests/data/", f"{HOST}:{dest}/tests/data/"],
                   cwd=REPO, check=False)
    ssh(f"chmod -R a+rX {dest}")
    print(f"staged {label} -> {HOST}:{dest}")


def cmd_test(a):
    tree = f"{REMOTE}/{a.name}"
    extra = " ".join(shlex.quote(x) for x in (a.pytest_args or [])) or "tests"
    inner = ("pip install -q --target /tmp/pt pytest httpx2 >/dev/null 2>&1; cd /repo && "
             "PYTHONPATH=/repo/src:/tmp/pt:/opt/mesh2step-state/mesh2step/pydeps/py3.11-x86_64 HOME=/tmp python3 -c 'import mesh2step,sys; "
             "f=mesh2step.__file__; print(\"mesh2step from\", f); sys.exit(0 if f.startswith(\"/repo/\") else 3)' && "
             f"PYTHONPATH=/repo/src:/tmp/pt:/opt/mesh2step-state/mesh2step/pydeps/py3.11-x86_64 HOME=/tmp python3 -m pytest -q -p no:cacheprovider {extra}")
    ssh(f"docker run --rm --shm-size 64m -v {tree}:/repo:ro --entrypoint /bin/sh "
        f"{live_image()} -c {shlex.quote(inner)}", check=False)


def cmd_eval(a):
    tree = f"{REMOTE}/{a.name}"
    results = f"{REMOTE}/results/{a.name}"
    corpus = corpus_source()
    # The evaluation tools always come from THIS checkout (an old ref under test
    # may predate them); only the solver code comes from the staged tree.
    tools = f"{REMOTE}/tools"
    ssh(f"mkdir -p {tools}")
    subprocess.run(["rsync", "-a", "--exclude", "__pycache__", "-e", "ssh -o BatchMode=yes",
                    f"{REPO}/scripts/harbor/", f"{HOST}:{tools}/"], check=True)
    ssh(f"chmod -R a+rX {tools}")
    args = ["python3", f"{tools}/eval_batch.py", "--tree", tree, "--tools", tools,
            "--corpus", corpus, "--results", results, "--jobs", str(a.jobs),
            "--image", live_image()]
    if a.match:
        args += ["--match", *a.match]
    if a.options:
        args += ["--options", a.options]
    ssh(f"rm -rf {shlex.quote(results)}; " + " ".join(shlex.quote(x) for x in args), check=False)
    dest = EVAL_DIR / a.name
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", "--include", "*/", "--include", "*.json", "--include", "*.log",
                    "--exclude", "*", "-e", "ssh -o BatchMode=yes", f"{HOST}:{results}/", f"{dest}/"],
                   check=True)
    print(f"results: {dest}  (STEP outputs stay on Harbor in {results})")


def _load(name) -> dict:
    s = EVAL_DIR / name / "summary.json"
    if not s.exists():
        sys.exit(f"no results for {name}; run eval first")
    return {r["file"]: r for r in json.loads(s.read_text())}


def _main_metrics(r: dict) -> dict:
    po = r.get("per_output") or {}
    if not po:
        return {"status": r.get("status"), "sec": r.get("seconds")}
    key = next((k for k in po if "watertight" in k), next(iter(po)))
    m = po[key]
    return {"status": r.get("status"), "sec": r.get("seconds"), "method": r.get("method"),
            "solids": m.get("solids"), "valid": m.get("valid"),
            "vol%": m.get("volume_err_pct"), "bbox": m.get("bbox_max_diff"),
            "max": max(m.get("out_to_in", {}).get("max", 0), m.get("in_to_out", {}).get("max", 0)),
            "p999": max(m.get("out_to_in", {}).get("p999", 0), m.get("in_to_out", {}).get("p999", 0)),
            "analytic": sum(v for k, v in (m.get("surface_types") or {}).items() if k != "Plane"),
            "faces": m.get("faces")}


def cmd_compare(a):
    B, D = _load(a.base), _load(a.dev)
    fmt = lambda v, n=2: "-" if v is None else (f"{v:.{n}f}" if isinstance(v, float) else str(v))
    print(f"{'file':44s} {'sec':>13s} {'vol%':>15s} {'max dev mm':>13s} {'p99.9 mm':>13s} {'analytic':>11s}  flags")
    worse = 0
    for f in sorted(set(B) | set(D)):
        b, d = _main_metrics(B.get(f, {})), _main_metrics(D.get(f, {}))
        flags = []
        if d.get("status") != "ok":
            flags.append(f"DEV {d.get('status')}")
        if b.get("status") == "ok" and d.get("status") == "ok":
            if (d["max"] or 0) > (b["max"] or 0) + 0.1:
                flags.append("WORSE-DEV")
            if abs(d.get("vol%") or 0) > abs(b.get("vol%") or 0) + 0.2:
                flags.append("WORSE-VOL")
            if (d.get("bbox") or 0) > (b.get("bbox") or 0) + 0.1:
                flags.append("WORSE-BBOX")
            if d.get("solids") != 1 and b.get("solids") == 1:
                flags.append("LOST-SOLID")
            if (d.get("sec") or 0) > 1.5 * (b.get("sec") or 0) + 30:
                flags.append("SLOWER")
        worse += bool(flags)
        pair = lambda k, n=2: f"{fmt(b.get(k), n):>6s}→{fmt(d.get(k), n):<6s}"
        print(f"{f[-44:]:44s} {pair('sec', 0):>13s} {pair('vol%'):>15s} {pair('max'):>13s} "
              f"{pair('p999'):>13s} {pair('analytic', 0):>11s}  {' '.join(flags)}")
    print(f"\n{worse} file(s) flagged")


def cmd_deploy(a):
    sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", a.ref],
                         capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "src", "docker",
                            "pyproject.toml"], capture_output=True, text=True).stdout.strip()
    if dirty and a.ref == "HEAD":
        print("note: uncommitted changes in src/docker are NOT deployed (deploying the commit):")
        print(dirty)
    build = f"{REMOTE}/build-{sha}"
    with tempfile.NamedTemporaryFile(suffix=".tar") as t:
        subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", "-o", t.name, a.ref],
                       check=True)
        ssh(f"rm -rf {build} && mkdir -p {build}")
        subprocess.run(["scp", "-q", "-o", "BatchMode=yes", t.name, f"{HOST}:{build}.tar"], check=True)
    image = f"mesh2step-web:{sha}"
    print(f"building {image} on Harbor (several minutes)...")
    ssh(f"tar -xf {build}.tar -C {build} && rm {build}.tar && cd {build} && "
        f"docker build -q -f docker/Dockerfile --label org.opencontainers.image.revision={sha} "
        f"-t {image} . && rm -rf {build}")
    corpus = f" --corpus {shlex.quote(a.corpus)}" if a.corpus else ""
    force = " --force" if a.force else ""
    remote_swap = f"{REMOTE}/swap_container.py"
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes",
                    str(REPO / "scripts/harbor/swap_container.py"), f"{HOST}:{remote_swap}"], check=True)
    ssh(f"python3 {remote_swap} --image {image}{corpus}{force}", check=False)
    cmd_status(a)


def cmd_rollback(a):
    remote_swap = f"{REMOTE}/swap_container.py"
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes",
                    str(REPO / "scripts/harbor/swap_container.py"), f"{HOST}:{remote_swap}"], check=True)
    ssh(f"python3 {remote_swap} --rollback", check=False)
    cmd_status(a)


def cmd_status(a):
    c = live()
    print("container:", c["Name"], c["State"]["Status"], "image:", c["Config"]["Image"])
    print("corpus mount:", corpus_source())
    print(ssh("curl -s http://127.0.0.1:8799/api/health", capture=True, check=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("pull-corpus").set_defaults(fn=cmd_pull_corpus)
    sp.add_parser("notes").set_defaults(fn=cmd_notes)
    p = sp.add_parser("stage"); p.add_argument("name"); p.add_argument("--ref"); p.set_defaults(fn=cmd_stage)
    p = sp.add_parser("test"); p.add_argument("name"); p.add_argument("pytest_args", nargs="*")
    p.set_defaults(fn=cmd_test)
    p = sp.add_parser("eval"); p.add_argument("name"); p.add_argument("--match", nargs="*")
    p.add_argument("--jobs", type=int, default=8); p.add_argument("--options")
    p.set_defaults(fn=cmd_eval)
    p = sp.add_parser("compare"); p.add_argument("base"); p.add_argument("dev"); p.set_defaults(fn=cmd_compare)
    p = sp.add_parser("deploy"); p.add_argument("--ref", default="HEAD"); p.add_argument("--corpus")
    p.add_argument("--force", action="store_true"); p.set_defaults(fn=cmd_deploy)
    sp.add_parser("rollback").set_defaults(fn=cmd_rollback)
    sp.add_parser("status").set_defaults(fn=cmd_status)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

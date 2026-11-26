"""Run eval_one.py over corpus files in parallel throwaway containers.

Runs on the Harbor HOST (plain python3, needs docker). Each file gets its own
``docker run --rm`` of the production image with the tree under test mounted
read-only, so the live mesh2step-web container is never touched.

    python3 eval_batch.py --tree /tmp/m2s_dev/dev --corpus /path/to/corpus \
        --results /tmp/m2s_dev/results/dev [--jobs 8] [--match Deckel ...]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

IMAGE = "ghcr.io/npolanosky/mesh2step-web:latest"


def slug(rel: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", rel)[:120]


def run_one(args, rel: str) -> dict:
    name = "m2s_eval_" + slug(rel)[-60:] + f"_{int(time.time() * 1000) % 100000}"
    out = Path(args.results) / slug(rel)
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o777)
    cmd = ["docker", "run", "--rm", "--name", name, "--user", "10001:10001",
           "--shm-size", "64m", "-e", "HOME=/tmp",
           "-v", f"{args.tree}:/repo:ro", "-v", f"{args.corpus}:/corpus:ro",
           "-v", f"{out}:/out", "-v", f"{args.tools}:/tools:ro",
           "--entrypoint", "python3", args.image,
           "/tools/eval_one.py", "--repo", "/repo",
           "--input", f"/corpus/{rel}", "--out", "/out"]
    if args.options:
        cmd += ["--options", args.options]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
        rc, tail = p.returncode, (p.stdout + p.stderr)[-2000:]
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        rc, tail = "timeout", ""
    res_path = out / "result.json"
    if res_path.exists():
        res = json.loads(res_path.read_text())
    else:
        res = {"status": "timeout" if rc == "timeout" else "crash", "rc": rc, "log_tail": tail}
        res_path.write_text(json.dumps(res, indent=1))
    res["file"] = rel
    res["wall"] = round(time.time() - t0, 1)
    print(f"[{res.get('status')}] {res['wall']:7.1f}s  {rel}", flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--tools", default=str(Path(__file__).resolve().parent),
                    help="dir holding eval_one.py + meshdev.py (mounted at /tools)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=2700)
    ap.add_argument("--image", default=IMAGE)
    ap.add_argument("--options", default=None)
    ap.add_argument("--match", nargs="*", default=None,
                    help="only files whose relative path contains one of these")
    a = ap.parse_args()

    corpus = Path(a.corpus)
    files = sorted(str(p.relative_to(corpus)) for p in corpus.rglob("*")
                   if p.suffix.lower() == ".stl" and p.is_file())
    if a.match:
        files = [f for f in files if any(m.lower() in f.lower() for m in a.match)]
    if not files:
        print("no corpus files matched", file=sys.stderr)
        return 1
    Path(a.results).mkdir(parents=True, exist_ok=True)
    print(f"evaluating {len(files)} file(s) with {a.jobs} job(s)", flush=True)
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        results = list(pool.map(lambda f: run_one(a, f), files))
    (Path(a.results) / "summary.json").write_text(json.dumps(results, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

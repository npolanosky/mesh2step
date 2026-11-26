"""Replace the live mesh2step-web container with a new image, keeping every
other setting, with health-checked automatic rollback.

Runs on the Harbor HOST (plain python3 + docker CLI). The container was created
by a Portainer stack whose compose file no longer exists, so we cannot just
``compose up``: instead the new container is recreated from ``docker inspect``
of the old one (user, ports, binds, caps, shm, ipc, network, env, labels — the
compose labels keep it grouped under the stack in Portainer).

    python3 swap_container.py --image mesh2step-web:abc1234 [--corpus /host/path]
    python3 swap_container.py --rollback

The previous container is kept (stopped, restart=no) as ``<name>-prev`` until
the next successful swap — that is the rollback point.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

NAME = "mesh2step-web"
HEALTH = "http://127.0.0.1:8799/api/health"


def sh(*cmd, check=True):
    p = subprocess.run(list(cmd), capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}: {p.stderr.strip()}")
    return p.stdout.strip()


def exists(name):
    return subprocess.run(["docker", "inspect", name], capture_output=True).returncode == 0


def inspect(name):
    return json.loads(sh("docker", "inspect", name))[0]


def busy_jobs(c) -> list[str]:
    """Job ids queued/running, read from the data bind mount on the host."""
    src = next((m["Source"] for m in c["Mounts"] if m["Destination"] == "/data"), None)
    if not src:
        return []
    busy = []
    for jf in Path(src, "web", "jobs").glob("*/job.json"):
        try:
            if json.loads(jf.read_text()).get("state") in ("running", "queued"):
                busy.append(jf.parent.name)
        except Exception:  # noqa: BLE001
            pass
    return busy


def run_args(c, image, corpus=None) -> list[str]:
    h, cf = c["HostConfig"], c["Config"]
    a = ["docker", "run", "-d", "--name", NAME]
    if cf.get("User"):
        a += ["--user", cf["User"]]
    rp = h.get("RestartPolicy") or {}
    if rp.get("Name"):
        a += ["--restart", rp["Name"]]
    if h.get("ShmSize"):
        a += ["--shm-size", str(h["ShmSize"])]
    if h.get("IpcMode"):
        a += ["--ipc", h["IpcMode"]]
    if h.get("NetworkMode"):
        a += ["--network", h["NetworkMode"]]
    for cport, binds in (h.get("PortBindings") or {}).items():
        for b in binds or []:
            ip = f"{b['HostIp']}:" if b.get("HostIp") else ""
            a += ["-p", f"{ip}{b['HostPort']}:{cport}"]
    for m in c["Mounts"]:
        if m["Type"] != "bind":
            raise RuntimeError(f"unsupported mount type {m['Type']} at {m['Destination']}")
        src = corpus if (corpus and m["Destination"] == "/data/corpus") else m["Source"]
        a += ["-v", f"{src}:{m['Destination']}" + ("" if m["RW"] else ":ro")]
    for cap in h.get("CapAdd") or []:
        a += ["--cap-add", cap]
    for cap in h.get("CapDrop") or []:
        a += ["--cap-drop", cap]
    for e in cf.get("Env") or []:
        if not e.startswith("PATH="):
            a += ["-e", e]
    for k, v in (cf.get("Labels") or {}).items():
        if k.startswith("com.docker.compose.") and k not in (
                "com.docker.compose.image", "com.docker.compose.config-hash"):
            a += ["--label", f"{k}={v}"]
    return a + [image]


def healthy(timeout=120) -> tuple[bool, dict | str]:
    deadline = time.time() + timeout
    last: dict | str = "no response"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(HEALTH, timeout=5) as r:
                last = json.loads(r.read())
            if last.get("ok") and last.get("freecad_ready"):
                return True, last
        except Exception as exc:  # noqa: BLE001
            last = str(exc)
        time.sleep(3)
    return False, last


def swap(image, corpus, force):
    c = inspect(NAME)
    busy = busy_jobs(c)
    if busy and not force:
        print(f"refusing: jobs still running/queued: {busy} (use --force)")
        return 2
    args = run_args(c, image, corpus)
    Path("/tmp/mesh2step-web.prev.inspect.json").write_text(json.dumps(c, indent=1))
    if exists(NAME + "-prev"):
        sh("docker", "rm", "-f", NAME + "-prev")
    sh("docker", "stop", "-t", "30", NAME)
    sh("docker", "rename", NAME, NAME + "-prev")
    sh("docker", "update", "--restart=no", NAME + "-prev")
    print("starting:", " ".join(args))
    try:
        sh(*args)
        ok, info = healthy()
    except Exception as exc:  # noqa: BLE001
        ok, info = False, str(exc)
    if ok:
        print("HEALTHY:", json.dumps(info))
        return 0
    print("UNHEALTHY, rolling back:", info)
    print(sh("docker", "logs", "--tail", "40", NAME, check=False))
    rollback()
    return 1


def rollback():
    if not exists(NAME + "-prev"):
        print("no -prev container to roll back to")
        return 1
    if exists(NAME):
        sh("docker", "rm", "-f", NAME)
    sh("docker", "rename", NAME + "-prev", NAME)
    rp = inspect(NAME)["HostConfig"].get("RestartPolicy", {})
    prev_policy = json.loads(Path("/tmp/mesh2step-web.prev.inspect.json").read_text())[
        "HostConfig"]["RestartPolicy"]["Name"] if Path(
        "/tmp/mesh2step-web.prev.inspect.json").exists() else "unless-stopped"
    sh("docker", "update", f"--restart={prev_policy or rp.get('Name') or 'unless-stopped'}", NAME)
    sh("docker", "start", NAME)
    ok, info = healthy()
    print("rolled back;", "healthy" if ok else f"NOT healthy: {info}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--corpus", help="new host path for the /data/corpus bind mount")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--rollback", action="store_true")
    a = ap.parse_args()
    if a.rollback:
        return rollback()
    if not a.image:
        ap.error("--image required")
    return swap(a.image, a.corpus, a.force)


if __name__ == "__main__":
    sys.exit(main())

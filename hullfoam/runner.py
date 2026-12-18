"""Run OpenFOAM commands inside the opencfd Docker image."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import Callable


class FoamError(RuntimeError):
    pass


def check_docker(image: str) -> int:
    """Verify Docker is usable and the image is present (pulling it if needed).
    Returns the number of CPUs available to containers."""
    try:
        r = subprocess.run(["docker", "info", "--format", "{{.NCPU}}"],
                           capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        raise FoamError("docker is not installed or not on PATH") from None
    if r.returncode != 0:
        raise FoamError("the Docker daemon is not running (start Docker Desktop and retry)")
    try:
        ncpu = int(r.stdout.strip())
    except ValueError:
        ncpu = os.cpu_count() or 1
    r = subprocess.run(["docker", "image", "inspect", image], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"Pulling OpenFOAM image {image} ...", flush=True)
        if subprocess.run(["docker", "pull", image]).returncode != 0:
            raise FoamError(f"could not pull image {image}")
    return ncpu


class FoamRunner:
    """Executes a list of (command, log name) steps in one container, with the given
    host directory mounted at /work. Each step writes log.<name> in the working dir."""

    def __init__(self, image: str, mount_dir: Path):
        self.image = image
        self.mount_dir = Path(mount_dir).resolve()

    def run(self, workdir: Path, steps: list[tuple[str, str]], *, tag: str,
            monitor: Callable[[], None] | None = None, poll_seconds: float = 20.0) -> None:
        workdir = Path(workdir).resolve()
        rel = workdir.relative_to(self.mount_dir)
        # The image entrypoint cd's to $HOME for non-root users, so change directory explicitly.
        lines = [f"cd {shlex.quote('/work/' + rel.as_posix())} || exit 4", "set -e"]
        for cmd, log in steps:
            lines.append(f"echo '>> {log}'")
            lines.append(f"{cmd} > log.{log} 2>&1 || {{ echo 'FAILED {log}'; exit 3; }}")
        script = "\n".join(lines)

        name = re.sub(r"[^A-Za-z0-9_.-]", "_", f"hullfoam-{tag}-{os.getpid()}")
        cmd = [
            "docker", "run", "--rm", "--name", name,
            "--user", f"{os.getuid()}:{os.getgid()}",
            "--shm-size=2g",
            "-e", "OMPI_MCA_btl_vader_single_copy_mechanism=none",
            "-v", f"{self.mount_dir}:/work",
            "-w", f"/work/{rel.as_posix()}",
            self.image, "-c", script,
        ]
        out_path = workdir / "log.hullfoam-docker"
        with out_path.open("w") as out:
            out.write("$ " + " ".join(shlex.quote(c) for c in cmd[:-1]) + " <script>\n" + script + "\n\n")
            out.flush()
            proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT)
            try:
                while True:
                    try:
                        rc = proc.wait(timeout=poll_seconds)
                        break
                    except subprocess.TimeoutExpired:
                        if monitor:
                            monitor()
            except BaseException:
                subprocess.run(["docker", "stop", "-t", "10", name], capture_output=True)
                proc.wait()
                raise
        if monitor:
            monitor()
        if rc != 0:
            text = out_path.read_text()
            failed = re.findall(r"^FAILED (\S+)", text, flags=re.M)
            detail = ""
            if failed:
                log = workdir / f"log.{failed[-1]}"
                if log.exists():
                    tail = log.read_text(errors="replace").splitlines()[-30:]
                    detail = f"\n--- last lines of {log} ---\n" + "\n".join(tail)
            else:
                detail = "\n" + "\n".join(text.splitlines()[-20:])
            raise FoamError(f"OpenFOAM step failed in {workdir} (exit {rc}){detail}")


def wait_seconds_fmt(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __str__(self) -> str:
        return wait_seconds_fmt(time.time() - self.t0)

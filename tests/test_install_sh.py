"""Runs install.sh with stub `uv`, `npm` and `nvidia-smi` commands and checks
which PyTorch build it picks for NVIDIA GPUs.

The default Linux wheel is a CUDA 13 build, which needs driver 580+; with an
older driver torch silently falls back to the CPU, so install.sh has to pick
the CUDA 12.6 build there.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CU126 = "https://download.pytorch.org/whl/cu126"

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason="needs bash"
)

UV_STUB = """#!/usr/bin/env bash
echo "$*" >> "$(dirname "$0")/uv_log.txt"
if [ "$1" = sync ]; then mkdir -p .venv; fi
exit 0
"""

NPM_STUB = "#!/usr/bin/env bash\nexit 0\n"

# Answers --query-gpu=compute_cap and --query-gpu=driver_version from files.
NVIDIA_SMI_STUB = """#!/usr/bin/env bash
dir="$(dirname "$0")"
case "$*" in
    *compute_cap*) cat "$dir/compute_cap.txt" ;;
    *driver_version*) cat "$dir/driver_version.txt" ;;
    *) exit 1 ;;
esac
"""


def run_install(tmp_path: Path, compute_cap: str, driver_version: str):
    work = tmp_path / "repo"
    stubs = tmp_path / "stubs"
    (work / "webui" / "frontend").mkdir(parents=True)
    stubs.mkdir()
    shutil.copy(REPO / "install.sh", work / "install.sh")
    for name, body in (("uv", UV_STUB), ("npm", NPM_STUB), ("nvidia-smi", NVIDIA_SMI_STUB)):
        (stubs / name).write_text(body)
        (stubs / name).chmod(0o755)
    (stubs / "compute_cap.txt").write_text(compute_cap)
    (stubs / "driver_version.txt").write_text(driver_version)

    env = {k: v for k, v in os.environ.items() if k != "AUTOFORGE_TORCH_INDEX"}
    env["PATH"] = f"{stubs}:/usr/bin:/bin"
    proc = subprocess.run(["bash", str(work / "install.sh")], cwd=work, env=env,
                          capture_output=True, text=True, timeout=60)
    log = stubs / "uv_log.txt"
    calls = log.read_text().splitlines() if log.exists() else []
    marker = work / ".venv" / ".autoforge-torch-index"
    return proc, [c for c in calls if c.startswith("pip install")], (
        marker.read_text().strip() if marker.exists() else None)


def test_old_driver_on_turing_gets_cuda126(tmp_path):
    proc, installs, marker = run_install(tmp_path, "8.6\n", "570.86.15\n")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert len(installs) == 1 and CU126 in installs[0]
    assert marker == CU126


def test_lowest_driver_across_gpus_counts(tmp_path):
    proc, installs, marker = run_install(tmp_path, "8.9\n8.6\n", "590.44.01\n575.57.08\n")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert marker == CU126


def test_new_driver_keeps_default_build(tmp_path):
    proc, installs, marker = run_install(tmp_path, "8.6\n", "590.44.01\n")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert installs == []
    assert marker is None


def test_unreadable_driver_keeps_default_build(tmp_path):
    proc, installs, marker = run_install(tmp_path, "8.6\n", "[N/A]\n")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert installs == []
    assert marker is None


def test_pre_turing_still_gets_cuda126_with_new_driver(tmp_path):
    proc, installs, marker = run_install(tmp_path, "6.1\n", "590.44.01\n")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert marker == CU126

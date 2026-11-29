"""Runs the Windows batch scripts (install.bat, run_webui.bat, update.bat)
under wine with stub `uv` / `nvidia-smi` commands and checks which PyTorch
build gets installed and whether `uv run` is allowed to re-sync it away.

PyPI's Windows torch wheel is CPU-only, so install.bat has to reinstall a
CUDA build on NVIDIA machines and the launchers must not let `uv run` put
the lockfile's CPU build back (issue #73).

Skipped when wine isn't installed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WINE = shutil.which("wine")

pytestmark = pytest.mark.skipif(WINE is None, reason="wine not installed")

CU130 = "https://download.pytorch.org/whl/cu130"
CU126 = "https://download.pytorch.org/whl/cu126"

# Logs every call, creates .venv on `uv sync` like the real uv, and fails
# `uv pip` when FAKE_UV_PIP_FAIL=1.
UV_STUB = r"""@echo off
>> "%~dp0uv_log.txt" echo [UV_NO_SYNC=%UV_NO_SYNC%] %*
if "%1"=="sync" if not exist ".venv" mkdir ".venv"
if "%1"=="pip" if "%FAKE_UV_PIP_FAIL%"=="1" exit /b 1
exit /b 0
"""

NVIDIA_SMI_STUB = r"""@echo off
>> "%~dp0nvidia_smi_log.txt" echo %*
type "%~dp0gpus.txt"
"""


def _win_path(path: Path) -> str:
    return "Z:" + str(path).replace("/", "\\")


def _crlf(text: str) -> str:
    # .gitattributes checks *.bat out with CRLF; cmd.exe needs it for labels.
    return text.replace("\r\n", "\n").replace("\n", "\r\n")


def run_bat(tmp_path: Path, script: str, *, gpus: str | None = None,
            env: dict[str, str] | None = None, markers: tuple[str, ...] = ()) -> tuple[int, Path]:
    work = tmp_path / "repo"
    stubs = tmp_path / "stubs"
    work.mkdir()
    stubs.mkdir()
    (work / script).write_bytes(_crlf((REPO / script).read_text()).encode())
    (stubs / "uv.bat").write_bytes(_crlf(UV_STUB).encode())
    if gpus is not None:
        (stubs / "nvidia-smi.bat").write_bytes(_crlf(NVIDIA_SMI_STUB).encode())
        (stubs / "gpus.txt").write_bytes(_crlf(gpus).encode())
    if markers:
        (work / ".venv").mkdir()
        for name in markers:
            (work / ".venv" / name).write_text(CU126 + "\n")

    driver = tmp_path / "driver.bat"
    driver.write_bytes(_crlf(
        "@echo off\n"
        f'set "PATH={_win_path(stubs)};%PATH%"\n'
        f'cd /d "{_win_path(work)}"\n'
        f"call {script}\n"
        "exit /b %errorlevel%\n"
    ).encode())

    full_env = {k: v for k, v in os.environ.items()
                if k not in ("AUTOFORGE_TORCH_INDEX", "UV_NO_SYNC", "FAKE_UV_PIP_FAIL")}
    full_env.update({"WINEDEBUG": "-all", "NO_BROWSER": "true", "BUILD_FRONTEND": "false"})
    full_env.update(env or {})
    proc = subprocess.run([WINE, "cmd", "/c", _win_path(driver)], env=full_env,
                          capture_output=True, text=True, timeout=180)
    (tmp_path / "output.txt").write_text(proc.stdout)
    return proc.returncode, work


def uv_calls(work: Path) -> list[str]:
    log = work.parent / "stubs" / "uv_log.txt"
    return log.read_text().splitlines() if log.exists() else []


def torch_installs(work: Path) -> list[str]:
    return [c for c in uv_calls(work) if "] pip install " in c]


def marker(work: Path) -> str | None:
    path = work / ".venv" / ".autoforge-torch-index"
    return path.read_text().strip() if path.exists() else None


# --- install.bat ------------------------------------------------------------

def test_install_turing_gpu_gets_cuda13_build(tmp_path):
    code, work = run_bat(tmp_path, "install.bat", gpus="8.6, 617.14\n")
    assert code == 0
    installs = torch_installs(work)
    assert len(installs) == 1
    assert f"--index-url {CU130}" in installs[0].replace('"', "")
    assert "--reinstall-package torch" in installs[0]
    assert marker(work) == CU130


def test_install_mixed_gpus_use_lowest_compute_capability(tmp_path):
    # A GTX 1080 next to an RTX card needs the build with Pascal kernels.
    code, work = run_bat(tmp_path, "install.bat", gpus="8.9, 590.10\n6.1, 590.10\n")
    assert code == 0
    assert marker(work) == CU126
    assert CU126 in torch_installs(work)[0]


def test_install_old_driver_falls_back_to_cuda126(tmp_path):
    # CUDA 13 wheels need driver 580+; with an older one torch would fall back
    # to the CPU again.
    code, work = run_bat(tmp_path, "install.bat", gpus="8.6, 566.36\n")
    assert code == 0
    assert marker(work) == CU126


def test_install_unreadable_compute_capability_keeps_default(tmp_path):
    code, work = run_bat(tmp_path, "install.bat", gpus="[N/A], [N/A]\n",
                         markers=(".autoforge-torch-index",))
    assert code == 0
    assert torch_installs(work) == []
    assert marker(work) is None


def test_install_without_nvidia_removes_stale_marker(tmp_path):
    code, work = run_bat(tmp_path, "install.bat",
                         markers=(".autoforge-torch-index", ".autoforge-torch-cu126"))
    assert code == 0
    assert torch_installs(work) == []
    assert not (work / ".venv" / ".autoforge-torch-index").exists()
    assert not (work / ".venv" / ".autoforge-torch-cu126").exists()


def test_install_index_override_skips_detection(tmp_path):
    cpu = "https://download.pytorch.org/whl/cpu"
    code, work = run_bat(tmp_path, "install.bat", gpus="8.6, 617.14\n",
                         env={"AUTOFORGE_TORCH_INDEX": cpu})
    assert code == 0
    assert marker(work) == cpu
    assert not (work.parent / "stubs" / "nvidia_smi_log.txt").exists()


def test_install_failed_torch_install_exits_without_marker(tmp_path):
    code, work = run_bat(tmp_path, "install.bat", gpus="8.6, 617.14\n",
                         env={"FAKE_UV_PIP_FAIL": "1"})
    assert code == 1
    assert "ERROR: could not install PyTorch" in (tmp_path / "output.txt").read_text()
    assert marker(work) is None


# --- run_webui.bat / update.bat -------------------------------------------

@pytest.mark.parametrize("script,command", [
    ("run_webui.bat", "run uvicorn"),
    ("update.bat", "run python update.py"),
])
@pytest.mark.parametrize("marker_name", [".autoforge-torch-index", ".autoforge-torch-cu126"])
def test_launchers_skip_sync_with_custom_torch(tmp_path, script, command, marker_name):
    # The launchers start uv without `call` (it's uv.exe in real life), so
    # control never returns from the .bat stub and the exit code means
    # nothing here; the stub's log is what counts.
    _, work = run_bat(tmp_path, script, markers=(marker_name,))
    runs = [c for c in uv_calls(work) if command in c]
    assert runs and runs[0].startswith("[UV_NO_SYNC=1]")


@pytest.mark.parametrize("script,command", [
    ("run_webui.bat", "run uvicorn"),
    ("update.bat", "run python update.py"),
])
def test_launchers_sync_normally_without_marker(tmp_path, script, command):
    _, work = run_bat(tmp_path, script)
    runs = [c for c in uv_calls(work) if command in c]
    assert runs and runs[0].startswith("[UV_NO_SYNC=]")

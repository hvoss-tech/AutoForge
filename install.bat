@echo off
setlocal
rem One-shot setup for AutoForge on Windows: installs `uv` (a fast Python
rem package manager) if it's missing, installs all Python dependencies, and
rem builds the web UI frontend. After this finishes, run run_webui.bat to
rem start AutoForge.
cd /d "%~dp0"

echo === AutoForge installer ===

where uv >nul 2>nul
if errorlevel 1 (
    echo [install] "uv" not found - installing it now...
    powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)

where uv >nul 2>nul
if errorlevel 1 (
    echo [install] ERROR: uv installed but isn't on PATH yet.
    echo   Close and reopen this terminal and re-run install.bat, or see https://docs.astral.sh/uv/ for manual install steps.
    exit /b 1
)

echo [install] Installing Python dependencies with uv...
call uv sync
if errorlevel 1 exit /b 1

rem On Windows, PyPI's PyTorch wheel is CPU-only, so on an NVIDIA GPU torch is
rem reinstalled from PyTorch's own CUDA index:
rem
rem * CUDA 13.0 build for Turing and newer cards, if the driver is new enough
rem   for it (driver 580+).
rem * CUDA 12.6 build for pre-Turing cards (compute capability below 7.5, the
rem   last build with kernels for them) and for older drivers.
rem
rem AUTOFORGE_TORCH_INDEX=<PyTorch wheel index URL> skips the detection and
rem installs from that index instead.
rem
rem `uv run` and `uv sync` re-sync the venv to the lockfile and would put the
rem CPU build back, so the index is recorded in a marker file that
rem run_webui.bat and the updater read. Mirrors install.sh.
set "TORCH_INDEX_MARKER=.venv\.autoforge-torch-index"
set "LEGACY_CU126_MARKER=.venv\.autoforge-torch-cu126"
if exist "%TORCH_INDEX_MARKER%" del /f /q "%TORCH_INDEX_MARKER%"
if exist "%LEGACY_CU126_MARKER%" del /f /q "%LEGACY_CU126_MARKER%"

set "TORCH_INDEX=%AUTOFORGE_TORCH_INDEX%"
if not "%TORCH_INDEX%"=="" goto install_torch
where nvidia-smi >nul 2>nul
if errorlevel 1 goto after_torch

rem Lowest compute capability across all GPUs as major*10+minor (6.1 -> 61),
rem and the lowest driver major version. Lines that aren't numbers (old
rem drivers without the compute_cap field, "[N/A]", error text) are skipped.
set "GPU_CC="
set "GPU_DRIVER="
for /f "usebackq tokens=1-3 delims=., " %%a in (`nvidia-smi --query-gpu^=compute_cap^,driver_version --format^=csv^,noheader 2^>nul`) do call :read_gpu_line "%%a" "%%b" "%%c"
if "%GPU_CC%"=="" (
    echo [install] WARNING: found nvidia-smi but couldn't read the GPU's compute capability.
    echo   PyTorch stays on the CPU build. Update the NVIDIA driver and re-run install.bat,
    echo   or set AUTOFORGE_TORCH_INDEX to a PyTorch CUDA wheel index.
    goto after_torch
)
set "TORCH_INDEX=https://download.pytorch.org/whl/cu130"
if %GPU_CC% LSS 75 (
    echo [install] Detected an NVIDIA GPU with compute capability %GPU_CC:~0,-1%.%GPU_CC:~-1% ^(pre-Turing^).
    set "TORCH_INDEX=https://download.pytorch.org/whl/cu126"
    goto install_torch
)
if "%GPU_DRIVER%"=="" set "GPU_DRIVER=0"
if %GPU_DRIVER% LSS 580 (
    echo [install] NVIDIA driver %GPU_DRIVER% is too old for the CUDA 13 build of PyTorch, using CUDA 12.6.
    echo   Update the driver and re-run install.bat to get the newer build.
    set "TORCH_INDEX=https://download.pytorch.org/whl/cu126"
)

:install_torch
echo [install] Reinstalling PyTorch from %TORCH_INDEX% ...
rem Version floors mirror pyproject.toml; the newest build the index carries
rem is installed, so this keeps working if PyPI's default moves on.
call uv pip install --reinstall-package torch --reinstall-package torchvision "torch>=2.9.1" "torchvision>=0.21.0" --index-url "%TORCH_INDEX%"
if errorlevel 1 (
    echo [install] ERROR: could not install PyTorch from %TORCH_INDEX%.
    echo   See the 'GPU support' section of the README.
    exit /b 1
)
if not exist ".venv" mkdir ".venv"
> "%TORCH_INDEX_MARKER%" echo %TORCH_INDEX%
:after_torch

where npm >nul 2>nul
if errorlevel 1 (
    echo [install] WARNING: npm not found - skipping the web UI frontend build.
    echo   Install Node.js from https://nodejs.org/ if you want to use the web UI, then re-run install.bat.
) else (
    echo [install] Building the web UI frontend ^(this can take a minute^)...
    pushd webui\frontend
    call npm install
    call npm run build
    popd
)

echo.
echo === Install complete ===
echo Start AutoForge with:   run_webui.bat
echo Check for updates with: update.bat
echo.
echo Note: the web UI sends anonymous usage telemetry (PostHog) by default.
echo   Disable it with run_webui.bat --no-telemetry, or permanently via
echo   AUTOFORGE_WEBUI_TELEMETRY_ENABLED=false. See README.md for details.
exit /b 0

rem One line of nvidia-smi output: %1.%2 is the compute capability, %3 the
rem driver's major version.
:read_gpu_line
set "GPU_MAJOR="
set "GPU_MINOR="
set "GPU_DRV="
set /a "GPU_MAJOR=%~1" 2>nul
set /a "GPU_MINOR=%~2" 2>nul
set /a "GPU_DRV=%~3" 2>nul
if not "%GPU_MAJOR%"=="%~1" goto :eof
if not "%GPU_MINOR%"=="%~2" goto :eof
set /a "GPU_VALUE=GPU_MAJOR*10+GPU_MINOR"
if "%GPU_CC%"=="" set "GPU_CC=%GPU_VALUE%"
if %GPU_VALUE% LSS %GPU_CC% set "GPU_CC=%GPU_VALUE%"
if not "%GPU_DRV%"=="%~3" goto :eof
if "%GPU_DRIVER%"=="" set "GPU_DRIVER=%GPU_DRV%"
if %GPU_DRV% LSS %GPU_DRIVER% set "GPU_DRIVER=%GPU_DRV%"
goto :eof

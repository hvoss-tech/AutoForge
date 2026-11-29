@echo off
setlocal
cd /d "%~dp0"
rem Don't let `uv run` swap the CUDA PyTorch that install.bat put in back to
rem the lockfile's CPU build; update.py reinstalls it after its own sync.
if exist ".venv\.autoforge-torch-index" set "UV_NO_SYNC=1"
if exist ".venv\.autoforge-torch-cu126" set "UV_NO_SYNC=1"
uv run python update.py %*

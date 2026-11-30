@echo off
setlocal EnableExtensions
chcp 65001 >nul

for %%I in ("%~dp0..\..") do set "RAAG_REPO=%%~fI"
rem Serves SAM 3 first-frame segmentation from WSL on port 8788 (loopback; for another host set
rem RAAG_BIND_HOST=0.0.0.0 and RAAG_TOKEN_WSL to a token file, required off loopback).
if not defined RAAG_BIND_HOST set "RAAG_BIND_HOST=127.0.0.1"
set "RAAG_TOKEN_ARG="
if defined RAAG_TOKEN_WSL set "RAAG_TOKEN_ARG= --token-file %RAAG_TOKEN_WSL%"

wsl.exe -- true >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Cannot start the default WSL distribution.
    pause
    exit /b 1
)

echo WSL:        default distribution
echo Repository: %RAAG_REPO%
echo Conda env:  sam3-so101
echo Device:     CUDA bfloat16
echo Endpoint:   http://127.0.0.1:8788/segment
echo Listen:     %RAAG_BIND_HOST%:8788%RAAG_TOKEN_ARG%
echo Offline:    Hugging Face Hub offline
echo.

if /i "%RAAG_LAUNCHER_DRY_RUN%"=="1" (
    echo [DRY RUN] The WSL SAM3 backend was not started.
    exit /b 0
)

wsl.exe --cd "%RAAG_REPO%" -- bash -lc "source ~/miniforge3/etc/profile.d/conda.sh && conda activate sam3-so101 && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && exec python -m real_robot.perception.sam3_http_server --device cuda --dtype bfloat16 --host %RAAG_BIND_HOST% --port 8788%RAAG_TOKEN_ARG%"
set "RAAG_EXIT_CODE=%ERRORLEVEL%"

echo.
if not "%RAAG_EXIT_CODE%"=="0" echo [ERROR] WSL SAM3 backend exited with code %RAAG_EXIT_CODE%.
pause
exit /b %RAAG_EXIT_CODE%

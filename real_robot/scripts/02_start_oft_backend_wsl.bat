@echo off
setlocal EnableExtensions
chcp 65001 >nul

for %%I in ("%~dp0..\..") do set "RAAG_REPO=%%~fI"
rem Serves the discrete OFT policy with RAAG from WSL on port 8777; SAM 3 is 04 (loopback; for another host
rem set RAAG_BIND_HOST=0.0.0.0 and RAAG_TOKEN_WSL to a token file, required off loopback).
if not defined RAAG_BIND_HOST set "RAAG_BIND_HOST=127.0.0.1"
set "RAAG_TOKEN_ARG="
if defined RAAG_TOKEN_WSL set "RAAG_TOKEN_ARG= --token-file %RAAG_TOKEN_WSL%"

if not defined RAAG_OFT_CHECKPOINT set "RAAG_OFT_CHECKPOINT=real_robot/outputs/merged_weights/so101_oft_disc_delta80_v1--3640_chkpt"
if not defined RAAG_OFT_CONFIG set "RAAG_OFT_CONFIG=real_robot/configs/evaluation/so101_openvla_oft.yaml"

if not exist "%RAAG_REPO%\%RAAG_OFT_CHECKPOINT%" (
    echo [ERROR] Selected OFT checkpoint was not found:
    echo         %RAAG_REPO%\%RAAG_OFT_CHECKPOINT%
    echo Set RAAG_OFT_CHECKPOINT to the repository-relative checkpoint directory.
    pause
    exit /b 1
)
if not exist "%RAAG_REPO%\%RAAG_OFT_CONFIG%" (
    echo [ERROR] OFT evaluation config was not found:
    echo         %RAAG_REPO%\%RAAG_OFT_CONFIG%
    pause
    exit /b 1
)

wsl.exe -- true >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Cannot start the default WSL distribution.
    echo Run "wsl --list --verbose" and make Ubuntu the default distribution.
    pause
    exit /b 1
)

echo WSL:        default distribution
echo Repository: %RAAG_REPO%
echo Conda env:  openvla-oft-so101
echo Checkpoint: %RAAG_OFT_CHECKPOINT%
echo Config:     %RAAG_OFT_CONFIG%
echo Endpoint:   http://127.0.0.1:8777
echo Listen:     %RAAG_BIND_HOST%:8777%RAAG_TOKEN_ARG%
echo.

if /i "%RAAG_LAUNCHER_DRY_RUN%"=="1" (
    echo [DRY RUN] The WSL OFT backend was not started.
    exit /b 0
)

call :probe_backend
if "%RAAG_ROUTE_STATUS%"=="200" goto backend_already_ready
if not "%RAAG_ROUTE_STATUS%"=="000" (
    echo [ERROR] Port 8777 is serving something other than the policy.
    echo Stop that server first.
    pause
    exit /b 1
)

wsl.exe --cd "%RAAG_REPO%" -- bash -lc "source ~/miniforge3/etc/profile.d/conda.sh && conda activate openvla-oft-so101 && exec python -m real_robot.openvla_oft.deploy_so101 --checkpoint '%RAAG_OFT_CHECKPOINT%' --config '%RAAG_OFT_CONFIG%' --execute --host %RAAG_BIND_HOST% --port 8777%RAAG_TOKEN_ARG%"
set "RAAG_EXIT_CODE=%ERRORLEVEL%"

echo.
if not "%RAAG_EXIT_CODE%"=="0" echo [ERROR] WSL OFT backend exited with code %RAAG_EXIT_CODE%.
pause
exit /b %RAAG_EXIT_CODE%

:backend_already_ready
echo The policy is already running on port 8777.
pause
exit /b 0

:probe_backend
set "RAAG_ROUTE_STATUS=000"
for /f "delims=" %%H in ('curl.exe -s -o NUL -w "%%{http_code}" --max-time 5 "http://127.0.0.1:8777/info" 2^>NUL') do set "RAAG_ROUTE_STATUS=%%H"
exit /b 0

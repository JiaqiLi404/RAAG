@echo off
setlocal EnableExtensions
chcp 65001 >nul

rem An interactive test session (real_robot.openvla_oft.interactive_test) on the served policy.
rem   RAAG_ARMS              arms of the session, from direct, sim, real (default direct)
rem   RAAG_LOCALIZATION      RAAG operator: blend or guidance (default blend)
rem   RAAG_REAL_MEMORY_TAG   memory of the real arm, on the inference computer (default carrot30_v1)
rem   RAAG_SIM_MEMORY_TAG    memory of the sim arm, on the inference computer (default sim_ms25_v2)
rem   RAAG_HARDWARE_CONFIG   per-host hardware config (default: so101_dual_camera_<COMPUTERNAME>.yaml
rem                          when present, otherwise the black-plate template)
rem   RAAG_SERVER            the inference computer (default http://127.0.0.1:8777: a tunnel, or 02 and 04 here)
rem   RAAG_LEROBOT_PYTHON    python.exe of the lerobot environment (default: the activated one, else
rem                          the one in %USERPROFILE%\.conda\envs)
rem Summarize the session logs with: python -m real_robot.openvla_oft.summarize_sessions

for %%I in ("%~dp0..\..") do set "RAAG_REPO=%%~fI"
if not defined RAAG_LEROBOT_PYTHON if /i "%CONDA_DEFAULT_ENV%"=="lerobot" set "RAAG_LEROBOT_PYTHON=%CONDA_PREFIX%\python.exe"
if not defined RAAG_LEROBOT_PYTHON set "RAAG_LEROBOT_PYTHON=%USERPROFILE%\.conda\envs\lerobot\python.exe"
if not defined RAAG_ARMS set "RAAG_ARMS=direct"
if not defined RAAG_LOCALIZATION set "RAAG_LOCALIZATION=blend"
if not defined RAAG_REAL_MEMORY_TAG set "RAAG_REAL_MEMORY_TAG=carrot30_v1"
if not defined RAAG_SIM_MEMORY_TAG set "RAAG_SIM_MEMORY_TAG=sim_ms25_v2"

if not exist "%RAAG_LEROBOT_PYTHON%" (
    echo [ERROR] Windows lerobot Python was not found:
    echo         %RAAG_LEROBOT_PYTHON%
    echo Set RAAG_LEROBOT_PYTHON to override this path.
    pause
    exit /b 1
)

cd /d "%RAAG_REPO%"
set "PYTHONNOUSERSITE=1"
if not defined RAAG_HARDWARE_CONFIG if exist "real_robot\configs\collection\_base\so101_dual_camera_%COMPUTERNAME%.yaml" set "RAAG_HARDWARE_CONFIG=real_robot/configs/collection/_base/so101_dual_camera_%COMPUTERNAME%.yaml"
if not defined RAAG_HARDWARE_CONFIG set "RAAG_HARDWARE_CONFIG=real_robot/configs/collection/_base/so101_dual_camera_black_plate.yaml"
if not defined RAAG_SERVER set "RAAG_SERVER=http://127.0.0.1:8777"

echo Repository: %RAAG_REPO%
echo Hardware:   %RAAG_HARDWARE_CONFIG%
echo Arms:       %RAAG_ARMS% ^(RAAG operator %RAAG_LOCALIZATION%^)
echo Memories:   real=%RAAG_REAL_MEMORY_TAG%  sim=%RAAG_SIM_MEMORY_TAG%
echo Inference:  %RAAG_SERVER%
echo RAAG view:  http://127.0.0.1:8790/
echo.

if /i "%RAAG_LAUNCHER_DRY_RUN%"=="1" (
    echo [DRY RUN] The session was not started.
    exit /b 0
)

echo Waiting for the inference computer while its checkpoint loads. Press Ctrl+C to cancel.
set /a RAAG_BACKEND_WAIT_COUNT=0 >nul

:wait_backend
call :probe_backend
if "%RAAG_INFO_STATUS%"=="200" goto backend_ready
if "%RAAG_INFO_STATUS%"=="401" goto backend_ready
if not "%RAAG_INFO_STATUS%"=="000" goto unexpected_backend
if %RAAG_BACKEND_WAIT_COUNT% GEQ 120 goto backend_timeout
timeout /t 5 /nobreak >nul
set /a RAAG_BACKEND_WAIT_COUNT+=1 >nul
goto wait_backend

:unexpected_backend
echo [ERROR] %RAAG_SERVER% is not the inference computer's server.
echo Start it with serve.sh on the inference computer, or here with 02_start_oft_backend_wsl.bat.
pause
exit /b 1

:backend_timeout
echo [ERROR] The inference computer did not become ready within 10 minutes.
echo Start serve.sh on the inference computer and the tunnel to it, or 02_start_oft_backend_wsl.bat here,
echo and inspect the model-loading output.
pause
exit /b 1

:backend_ready
"%RAAG_LEROBOT_PYTHON%" -m real_robot.openvla_oft.interactive_test ^
    --arms %RAAG_ARMS% ^
    --raag-localization %RAAG_LOCALIZATION% ^
    --real-memory-tag %RAAG_REAL_MEMORY_TAG% ^
    --sim-memory-tag %RAAG_SIM_MEMORY_TAG% ^
    --server-url %RAAG_SERVER% ^
    --hardware-config "%RAAG_HARDWARE_CONFIG%" ^
    --open-loop-steps 10 ^
    --max-steps 600 %*
set "RAAG_EXIT_CODE=%ERRORLEVEL%"

echo.
if not "%RAAG_EXIT_CODE%"=="0" echo [ERROR] The session exited with code %RAAG_EXIT_CODE%.
pause
exit /b %RAAG_EXIT_CODE%

:probe_backend
set "RAAG_INFO_STATUS=000"
for /f "delims=" %%H in ('curl.exe -s -o NUL -w "%%{http_code}" --max-time 5 "%RAAG_SERVER%/info" 2^>NUL') do set "RAAG_INFO_STATUS=%%H"
exit /b 0

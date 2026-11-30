@echo off
setlocal EnableExtensions
chcp 65001 >nul

rem Record teleoperated demonstrations with a collection config (resumes from the last saved episode).
rem   RAAG_COLLECT_CONFIG  config under real_robot/configs/collection (default put_on_plate_120),
rem                        e.g. put_on_plate_phase2_carrot20 or carrot_white_plate_60
rem   RAAG_LEROBOT_PYTHON  python.exe of the lerobot environment (default: the activated one, else
rem                        the one in %USERPROFILE%\.conda\envs)

for %%I in ("%~dp0..\..") do set "RAAG_REPO=%%~fI"
if not defined RAAG_LEROBOT_PYTHON if /i "%CONDA_DEFAULT_ENV%"=="lerobot" set "RAAG_LEROBOT_PYTHON=%CONDA_PREFIX%\python.exe"
if not defined RAAG_LEROBOT_PYTHON set "RAAG_LEROBOT_PYTHON=%USERPROFILE%\.conda\envs\lerobot\python.exe"
if not defined RAAG_COLLECT_CONFIG set "RAAG_COLLECT_CONFIG=put_on_plate_120"

if not exist "%RAAG_LEROBOT_PYTHON%" (
    echo [ERROR] Windows lerobot Python was not found:
    echo         %RAAG_LEROBOT_PYTHON%
    echo Set RAAG_LEROBOT_PYTHON to override this path.
    pause
    exit /b 1
)

cd /d "%RAAG_REPO%"
set "PYTHONNOUSERSITE=1"
rem The environment's Scripts directory holds rerun.exe, which the two-camera preview starts.
for %%I in ("%RAAG_LEROBOT_PYTHON%") do set "RAAG_LEROBOT_ENV=%%~dpI"
set "PATH=%RAAG_LEROBOT_ENV%;%RAAG_LEROBOT_ENV%Scripts;%PATH%"

echo Repository: %RAAG_REPO%
echo Python:     %RAAG_LEROBOT_PYTHON%
echo Config:     %RAAG_COLLECT_CONFIG%, up to 10 episodes per session.
echo.

if /i "%RAAG_LAUNCHER_DRY_RUN%"=="1" (
    echo [DRY RUN] Command:
    echo "%RAAG_LEROBOT_PYTHON%" -m real_robot.collection.record --config %RAAG_COLLECT_CONFIG% --session-size 10 %*
    exit /b 0
)

echo ======================================================================
echo  BEFORE CONNECTING THE ARMS
echo  1. Put the leader in the SAME pose as the follower. The follower jumps
echo     to the leader the moment the preview connects.
echo  2. The recorder hears the keyboard GLOBALLY: Enter and the arrow keys
echo     pressed in ANY window start or save episodes. Type nowhere else
echo     while it runs.
echo ======================================================================
pause

"%RAAG_LEROBOT_PYTHON%" -m real_robot.collection.record ^
    --config %RAAG_COLLECT_CONFIG% ^
    --session-size 10 %*
set "RAAG_EXIT_CODE=%ERRORLEVEL%"

echo.
if not "%RAAG_EXIT_CODE%"=="0" echo [ERROR] Collection exited with code %RAAG_EXIT_CODE%.
pause
exit /b %RAAG_EXIT_CODE%

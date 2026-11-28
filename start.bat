@echo off
setlocal
cd /d "%~dp0"

if not defined GEMSTONE_DEVICE set "GEMSTONE_DEVICE=gpu:0"
if not defined GEMSTONE_PYTHON (
    if /I "%GEMSTONE_DEVICE%"=="cpu" if exist "%~dp0.venv\Scripts\python.exe" set "GEMSTONE_PYTHON=%~dp0.venv\Scripts\python.exe"
    if not defined GEMSTONE_PYTHON if exist "E:\conda\envs\pytorch\python.exe" set "GEMSTONE_PYTHON=E:\conda\envs\pytorch\python.exe"
    if not defined GEMSTONE_PYTHON set "GEMSTONE_PYTHON=python"
)

"%GEMSTONE_PYTHON%" -c "import fastapi, uvicorn, paddle, python_multipart; print('Paddle:', paddle.__version__, 'CUDA:', paddle.is_compiled_with_cuda())"
if errorlevel 1 (
    echo Check GEMSTONE_PYTHON and install backend\requirements.txt into that environment.
    pause
    exit /b 1
)

where npm.cmd >nul 2>&1
if errorlevel 1 (
    echo Install Node.js 22.18 or newer and add it to PATH.
    pause
    exit /b 1
)
pushd "%~dp0frontend"
if not exist node_modules\.bin\vite.cmd (
    call npm.cmd ci
    if errorlevel 1 goto :build_error
)
call npm.cmd run build
if errorlevel 1 goto :build_error
popd

if defined GEMSTONE_LAN_CIDR (
    echo Starting Gemstone Lab with LAN access and %GEMSTONE_DEVICE%
    "%GEMSTONE_PYTHON%" -m backend.lan
) else (
    echo Starting Gemstone Lab at http://127.0.0.1:8000/ with %GEMSTONE_DEVICE%
    "%GEMSTONE_PYTHON%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
)
if errorlevel 1 (
    echo Startup failed. Check the log above and see README.md.
    pause
    exit /b 1
)
exit /b 0

:build_error
popd
echo Frontend build failed. See the npm output above and README.md.
pause
exit /b 1

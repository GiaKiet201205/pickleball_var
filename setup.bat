@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
echo ============================================
echo  Pickleball VAR - cai dat moi truong
echo ============================================
where python >nul 2>&1
if errorlevel 1 (
  echo [X] Khong tim thay Python. Hay cai Python 3.11 tai python.org va nho tick Add python.exe to PATH
  exit /b 1
)

if not exist .venv python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip

if "%TORCH_CUDA%"=="" set TORCH_CUDA=cu128
set HAS_GPU=0
nvidia-smi >nul 2>&1 && set HAS_GPU=1
if "%HAS_GPU%"=="1" (
  echo [i] Thay GPU NVIDIA, cai torch %TORCH_CUDA%
  python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/%TORCH_CUDA%
) else (
  echo [i] Khong thay GPU NVIDIA, cai torch ban CPU
  python -m pip install torch torchvision
)

python -m pip install -r requirements.txt
python scripts\check_env.py
echo.
echo Xong. Kich hoat moi truong:  .venv\Scripts\activate
echo Mo giao dien web:            run_app.bat

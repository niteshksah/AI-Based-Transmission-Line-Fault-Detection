@echo off
cd /d "%~dp0"
echo Training on the actual 440-case MATLAB dataset...
python train_model.py
if errorlevel 1 (
  echo.
  echo If a module is missing, run 00_install_dependencies.bat and try again.
)
pause

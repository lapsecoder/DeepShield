@echo off
cd /d "%~dp0"
if not exist dist\index.html call npm.cmd run build
if not exist dist\index.html (pause & exit /b 1)
echo Open http://127.0.0.1:8765 after startup. Keep this window open.
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" app.py
) else (
  python app.py
)
if errorlevel 1 pause

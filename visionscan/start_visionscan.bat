@echo off
echo ============================================================
echo   VisionScan -- Smart CCTV Analysis System
echo ============================================================
echo.
echo Starting VisionScan on http://localhost:7000
echo.
cd /d "%~dp0"
d:\cctv-mvp\Security-Entry---Exit-Management-System-main\venv\Scripts\python.exe app.py
pause

@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  python mind_shot_ml6522_paper.py
) else (
  py -3 mind_shot_ml6522_paper.py
)
pause

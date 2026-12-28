@echo off
rem Starts the Fold Planner. Needs the Python that has warp, newton and imgui-bundle installed.
cd /d "%~dp0"
set "PY=%USERPROFILE%\miniconda3\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" foldbbox\fold_planner.py %*
if errorlevel 1 pause

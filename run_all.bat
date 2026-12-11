@echo off
REM Full experiment on Windows. Extra options are passed through, e.g.:
REM   run_all.bat --smoke-test
REM   run_all.bat --seeds 42 43 44
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python run_all.py --data data %*
pause

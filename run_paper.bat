@echo off
setlocal
cd /d "%~dp0" || goto failed
python -c "import sys; sys.exit(sys.version_info < (3, 8))" >nul 2>&1
if not errorlevel 1 goto python
py -3 -c "import sys; sys.exit(sys.version_info < (3, 8))" >nul 2>&1
if not errorlevel 1 goto py
echo Python 3.8 or later is required. Install Python and reopen the terminal.
goto failed
:python
python run.py paper %* || goto failed
goto done
:py
py -3 run.py paper %* || goto failed
:done
exit /b 0
:failed
pause
exit /b 1

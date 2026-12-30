@echo off
cd /d "%~dp0"
setlocal
set "PY=python"
if exist ".local-python" set /p PY=<".local-python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if defined VIRTUAL_ENV set "PY=%VIRTUAL_ENV%\Scripts\python.exe"
"%PY%" -m streamlit run app.py --server.address=127.0.0.1 --server.port=8517

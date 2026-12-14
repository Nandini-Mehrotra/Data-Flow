@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3 -m venv .venv
if errorlevel 1 goto end
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
if errorlevel 1 goto end
python practice.py
if errorlevel 1 goto end
echo Open http://127.0.0.1:8000 in your browser
python app.py
:end
pause

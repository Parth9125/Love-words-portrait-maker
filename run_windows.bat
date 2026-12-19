@echo off
cd /d "%~dp0"
if not exist .venv (
  echo Creating Python virtual environment...
  py -m venv .venv
  if errorlevel 1 goto error
)
call .venv\Scripts\activate.bat
 echo Installing / checking required packages...
python -m pip install -r requirements.txt
if errorlevel 1 goto error
echo.
echo Starting Love Letter Portrait 3.0...
python app.py
goto end
:error
echo.
echo Setup failed. Make sure Python 3.9+ is installed and available as "py".
:end
pause

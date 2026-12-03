@echo off
rem Update this folder to the latest code from GitHub (no git needed).
rem Your .venv and anything not in the repo (data, outputs, configs) are left alone.
setlocal
set "DEST=%~dp0"
set "TMPZ=%TEMP%\eyemap_update.zip"
set "TMPD=%TEMP%\eyemap_update"
echo Downloading latest version...
curl -L -s -f -o "%TMPZ%" https://github.com/ABDULLAHUMAR020703/EyeTrackingTobi/archive/refs/heads/main.zip || (echo Download failed. & exit /b 1)
if exist "%TMPD%" rmdir /s /q "%TMPD%"
mkdir "%TMPD%"
tar -xf "%TMPZ%" -C "%TMPD%" || (echo Unzip failed. & exit /b 1)
robocopy "%TMPD%\EyeTrackingTobi-main" "%DEST%." /E /XD .venv /NFL /NDL /NJH /NJS /NP
if %ERRORLEVEL% GEQ 8 (echo Copy failed. & exit /b 1)
if exist "%DEST%.venv\Scripts\python.exe" "%DEST%.venv\Scripts\python.exe" -m pip install -q -e "%DEST%."
echo Updated to the latest version.

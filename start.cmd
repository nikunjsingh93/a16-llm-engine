@echo off
rem Starts the server; then open http://127.0.0.1:8190 in a browser. Ctrl+C stops it. Its settings are in settings.txt.
rem The model: A16_MODEL if it is set, else the .gguf files in this folder, else those in Documents\Models\Qwen4-35B-Atomic.
if not defined A16_MODEL for %%f in ("%~dp0*-00001-of-*.gguf") do set "A16_MODEL=%%~ff"
if not defined A16_MODEL set "A16_MODEL=%USERPROFILE%\Documents\Models\Qwen4-35B-Atomic\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf"
rem The engine: the one built here, else a16.exe beside this file (a release zip).
set "EXE=%~dp0target\release\a16.exe"
if not exist "%EXE%" set "EXE=%~dp0a16.exe"
if not exist "%EXE%" (
  echo Build it first: cargo build --release, or download a release zip
  pause
  exit /b 1
)
if not exist "%A16_MODEL%" (
  echo No model found. Put both .gguf parts, and the mmproj file for pictures, in this folder:
  echo %~dp0
  pause
  exit /b 1
)
"%EXE%" serve "%A16_MODEL%" "settings=%~dp0settings.txt" follow=1 %*
pause

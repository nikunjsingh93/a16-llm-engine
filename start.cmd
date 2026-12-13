@echo off
rem Starts the server; then open http://127.0.0.1:8190 in a browser. Ctrl+C stops it. Its settings are in settings.txt.
rem Set A16_MODEL to the first .gguf part if your model is somewhere else.
if not defined A16_MODEL set "A16_MODEL=%USERPROFILE%\Documents\Models\Qwen4-35B-Atomic\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf"
set "EXE=%~dp0target\release\a16.exe"
if not exist "%EXE%" (
  echo Build it first: cargo build --release
  pause
  exit /b 1
)
if not exist "%A16_MODEL%" (
  echo No model at "%A16_MODEL%". Set A16_MODEL to the first .gguf part.
  pause
  exit /b 1
)
"%EXE%" serve "%A16_MODEL%" "settings=%~dp0settings.txt" %*
pause

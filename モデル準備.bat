@echo off
chcp 932 >nul
cd /d "%~dp0"
title モデル準備
if not exist ".venv\Scripts\python.exe" (
  echo 先に「起動.bat」を一度実行してセットアップを済ませてください。
  pause
  exit /b
)
set MODEL=small
set /p MODEL=ダウンロードするモデル名（Enterだけで small）: 
".venv\Scripts\python.exe" prepare_model.py %MODEL%
pause

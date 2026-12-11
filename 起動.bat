@echo off
chcp 932 >nul
cd /d "%~dp0"
title 音声翻訳ツール

where py >nul 2>nul
if %errorlevel%==0 (set PY=py -3) else (set PY=python)
%PY% --version >nul 2>nul
if errorlevel 1 (
  echo Pythonが見つかりません。
  echo https://www.python.org/downloads/ から Python 3.10～3.12 をインストールしてください。
  echo インストール時に「Add python.exe to PATH」にチェックを入れてください。
  pause
  exit /b
)

if not exist ".venv\Scripts\python.exe" (
  echo 初回セットアップ中です（数分かかります）...
  %PY% -m venv .venv
  if errorlevel 1 ( echo 仮想環境の作成に失敗しました & pause & exit /b )
)
".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
  echo ライブラリのインストールに失敗しました。ネット接続を確認して再実行してください。
  pause
  exit /b
)

echo ツール画面を開きます。終わったらこの黒い画面も閉じてください。
".venv\Scripts\python.exe" app.py
if errorlevel 1 pause

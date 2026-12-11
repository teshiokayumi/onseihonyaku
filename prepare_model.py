# -*- coding: utf-8 -*-
"""Whisperモデルを事前にダウンロードし、このPCで動くか確認する"""
import os
import sys
import traceback

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
name = sys.argv[1] if len(sys.argv) > 1 else "small"
dst = os.path.join(BASE_DIR, "models", name)

print(f"[1/3] モデル「{name}」をダウンロードします → {dst}")
try:
    from huggingface_hub import snapshot_download
    snapshot_download(f"Systran/faster-whisper-{name}", local_dir=dst)
    print("    ダウンロードOK")
except Exception as e:
    print("    ★ダウンロード失敗:", e)
    print("    ネット接続・セキュリティソフト・社内ネットワーク制限を確認してください。")
    print(f"    手動で入れる場合: https://huggingface.co/Systran/faster-whisper-{name}/tree/main")
    print(f"    の全ファイルを {dst} に保存してください。")
    sys.exit(1)

print("[2/3] 文字起こしエンジンを読み込みます")
try:
    import ctranslate2
    print("    ctranslate2", ctranslate2.__version__, "OK")
    print("    このCPUで使える計算方式:", ctranslate2.get_supported_compute_types("cpu"))
except Exception as e:
    traceback.print_exc()
    print("    ★エンジンを読み込めません。Visual C++ ランタイムを入れてPCを再起動してください:")
    print("    https://aka.ms/vs/17/release/vc_redist.x64.exe")
    sys.exit(1)

print("[3/3] モデルを読み込んでテストします")
from faster_whisper import WhisperModel
for ct in ("int8", "int8_float32", "float32"):
    try:
        WhisperModel(dst, device="cpu", compute_type=ct)
        print(f"    OK（計算方式: {ct}）")
        print("\n準備完了です。「起動.bat」からツールを使えます。")
        sys.exit(0)
    except Exception as e:
        print(f"    {ct} は使えません: {e}")
print("\n★どの方式でも読み込めませんでした。この画面の内容を送ってください。")
sys.exit(1)

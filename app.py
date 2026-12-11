# -*- coding: utf-8 -*-
"""
音声翻訳ツール（ローカル版・ウィンドウ画面）
- MP3などの音声を「開始〜終了」時間で切り出し
- faster-whisper で文字起こし（PC内で処理）
- 要約せず、1区間ずつそのまま翻訳
- 結果を TXT（原文＋訳文）/ SRT字幕 / 切り出しMP3 で output フォルダに保存
"""
import os
import re
import json
import time
import queue
import threading
import traceback
import subprocess
import urllib.request
from datetime import datetime

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

import imageio_ffmpeg

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "output")
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOG_PATH = os.path.join(BASE_DIR, "error_log.txt")
os.makedirs(OUT_DIR, exist_ok=True)

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
NO_WINDOW = 0x08000000 if os.name == "nt" else 0  # ffmpeg実行時に黒い窓を出さない

LANGS = {
    "自動判定": None, "英語": "en", "日本語": "ja", "中国語": "zh", "韓国語": "ko",
    "スペイン語": "es", "フランス語": "fr", "ドイツ語": "de", "イタリア語": "it",
    "ポルトガル語": "pt", "ロシア語": "ru", "タイ語": "th", "ベトナム語": "vi",
    "インドネシア語": "id", "マレー語": "ms", "タガログ語": "tl", "アラビア語": "ar",
}
TARGETS = {"日本語": "ja", "英語": "en", "中国語(簡体)": "zh-CN", "韓国語": "ko"}
ENGINES = [
    "Google翻訳（無料・要ネット）",
    "Ollama（完全オフライン・要インストール）",
    "Whisper英訳（英語に訳すときのみ・オフライン）",
    "翻訳しない（文字起こしのみ）",
]

_model_cache = {}


class UserError(Exception):
    pass


def write_log(msg):
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} =====\n{msg}\n{traceback.format_exc()}\n")


# ---------------- 時間 ----------------
def parse_time(text, label):
    """'35' → 35分 / '35:30' → 35分30秒 / '1:02:03' → 1時間2分3秒 / '90s' → 90秒"""
    t = (text or "").strip().replace("：", ":")
    if t == "":
        return None
    if t.lower().endswith("s") and t[:-1].replace(".", "", 1).isdigit():
        return float(t[:-1])
    try:
        nums = [float(p) for p in t.split(":")]
    except ValueError:
        raise UserError(f"{label}「{text}」が読み取れません。例：35 / 35:30 / 1:02:03")
    if len(nums) == 1:
        return nums[0] * 60
    if len(nums) == 2:
        return nums[0] * 60 + nums[1]
    if len(nums) == 3:
        return nums[0] * 3600 + nums[1] * 60 + nums[2]
    raise UserError(f"{label}「{text}」の形式が正しくありません")


def fmt(sec, srt=False):
    sec = max(0.0, sec)
    h, m, s = int(sec // 3600), int(sec % 3600 // 60), int(sec % 60)
    ms = min(int(round((sec - int(sec)) * 1000)), 999)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}" if srt else f"{h:02d}:{m:02d}:{s:02d}"


def get_duration(path):
    r = subprocess.run([FFMPEG, "-i", path], capture_output=True, text=True,
                       encoding="utf-8", errors="ignore", creationflags=NO_WINDOW)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)", r.stderr)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else None


def cut_audio(src, start, end, dst):
    cmd = [FFMPEG, "-y", "-ss", str(start), "-i", src]
    if end is not None:
        cmd += ["-t", str(end - start)]
    cmd += ["-vn", "-acodec", "libmp3lame", "-q:a", "2", dst]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="ignore", creationflags=NO_WINDOW)
    if r.returncode != 0 or not os.path.exists(dst):
        raise UserError("音声の切り出しに失敗しました:\n" + r.stderr[-800:])


def load_audio_array(path, sr=16000):
    """ffmpegで16kHzモノラルに変換して読み込む（PyAVのバージョン差によるエラーを回避）"""
    import numpy as np
    cmd = [FFMPEG, "-nostdin", "-i", path, "-vn", "-f", "f32le", "-acodec", "pcm_f32le",
           "-ac", "1", "-ar", str(sr), "-"]
    r = subprocess.run(cmd, capture_output=True, creationflags=NO_WINDOW)
    if r.returncode != 0 or not r.stdout:
        raise UserError("音声の読み込みに失敗しました:\n" +
                        r.stderr.decode("utf-8", "ignore")[-800:])
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


# ---------------- モデル ----------------
NET_WORDS = ("connect", "resolve", "ssl", "proxy", "timed out", "huggingface", "snapshot")


def load_model(name):
    from faster_whisper import WhisperModel
    local = os.path.join(MODELS_DIR, name)
    src = local if os.path.isfile(os.path.join(local, "model.bin")) else name
    errors = []
    for ct in ("int8", "int8_float32", "float32"):
        try:
            return WhisperModel(src, device="cpu", compute_type=ct, cpu_threads=os.cpu_count() or 4)
        except Exception as e:
            errors.append(f"{ct}: {type(e).__name__}: {e}")
            write_log(f"モデル読み込み失敗 ({name}, {ct})")
            msg = str(e).lower()
            if any(k in msg for k in NET_WORDS + ("dll", "could not load")):
                break
    raise RuntimeError("\n".join(errors))


def get_model(name):
    if name not in _model_cache:
        try:
            _model_cache[name] = load_model(name)
        except Exception as e:
            s = str(e).lower()
            if "dll" in s or "could not load" in s:
                hint = ("Visual C++ ランタイムが不足しています。\n"
                        "https://aka.ms/vs/17/release/vc_redist.x64.exe をインストールしてPCを再起動してください。")
            elif any(k in s for k in NET_WORDS):
                hint = "モデルのダウンロードに失敗しました。「モデル準備.bat」を実行してください。"
            else:
                hint = "詳しくは error_log.txt を確認してください。"
            raise UserError(f"Whisperモデル（{name}）を読み込めませんでした。\n{hint}\n\n詳細: {e}"[:1500])
    return _model_cache[name]


# ---------------- 翻訳 ----------------
def translate_google(texts, target, progress):
    from deep_translator import GoogleTranslator
    tr = GoogleTranslator(source="auto", target=target)
    out = []
    for i, t in enumerate(texts):
        progress(0.65 + 0.3 * (i + 1) / len(texts), f"Google翻訳中 {i + 1}/{len(texts)}")
        if not t.strip():
            out.append("")
            continue
        for attempt in range(3):
            try:
                out.append(tr.translate(t) or "")
                break
            except Exception as e:
                if attempt == 2:
                    out.append(f"[翻訳失敗: {e}]")
                time.sleep(1.5)
    return out


def translate_ollama(texts, target_name, model, url, progress):
    url = (url or "http://localhost:11434").rstrip("/") + "/api/generate"
    out = []
    for i, t in enumerate(texts):
        progress(0.65 + 0.3 * (i + 1) / len(texts), f"Ollamaで翻訳中 {i + 1}/{len(texts)}")
        if not t.strip():
            out.append("")
            continue
        prompt = (f"次の文を{target_name}に翻訳してください。要約・省略・説明・補足は一切せず、"
                  f"内容をすべてそのまま訳し、訳文だけを出力してください。\n\n{t}")
        body = json.dumps({"model": model, "prompt": prompt, "stream": False,
                           "options": {"temperature": 0.2}}).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as res:
                out.append(json.loads(res.read().decode("utf-8")).get("response", "").strip())
        except Exception as e:
            raise UserError(f"Ollamaに接続できません（起動しているか、モデル名「{model}」が"
                            f"入っているか確認してください）: {e}")
    return out


# ---------------- メイン処理 ----------------
def process(p, progress):
    audio = p["audio"]
    if not audio or not os.path.isfile(audio):
        raise UserError("音声ファイルを選んでください")

    start = parse_time(p["start"], "開始時間") or 0.0
    end = parse_time(p["end"], "終了時間")
    duration = get_duration(audio)
    if duration and end is not None and end > duration:
        end = duration
    if end is not None and end <= start:
        raise UserError("終了時間は開始時間より後にしてください")
    if duration and start >= duration:
        raise UserError(f"開始時間が音声の長さ（{fmt(duration)}）を超えています")
    seg_len = (end - start) if end is not None else ((duration or 0) - start)

    base = os.path.splitext(os.path.basename(audio))[0]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{fmt(start).replace(':', '')}-{fmt(start + seg_len).replace(':', '')}"
    stem = os.path.join(OUT_DIR, f"{base}_{tag}_{stamp}")

    progress(0.02, "指定範囲を切り出し中…")
    cut_path = stem + ".mp3"
    cut_audio(audio, start, end, cut_path)

    progress(0.05, f"Whisperモデル（{p['model']}）を準備中…初回はダウンロードに時間がかかります")
    model = get_model(p["model"])

    engine = p["engine"]
    use_whisper_en = engine.startswith("Whisper英訳")
    progress(0.055, "音声を読み込み中…")
    samples = load_audio_array(cut_path)
    segments, info = model.transcribe(
        samples, language=LANGS.get(p["src_lang"]),
        task="translate" if use_whisper_en else "transcribe",
        beam_size=5, vad_filter=True, condition_on_previous_text=False)

    rows = []
    progress(0.06, "文字起こし中…（最初の区間が出るまで少し時間がかかります）")
    for s in segments:
        rows.append({"start": s.start + start, "end": s.end + start, "text": s.text.strip()})
        if seg_len > 0:
            progress(min(0.06 + 0.59 * s.end / seg_len, 0.65),
                     f"文字起こし中… {fmt(s.end + start)} / {fmt(start + seg_len)}")
    if not rows:
        raise UserError("音声から発話を検出できませんでした")

    texts = [r["text"] for r in rows]
    target_name = p["target"]
    if engine.startswith("Google"):
        trans = translate_google(texts, TARGETS[target_name], progress)
    elif engine.startswith("Ollama"):
        trans = translate_ollama(texts, target_name, p["ollama_model"], p["ollama_url"], progress)
    else:
        trans = None

    progress(0.97, "ファイルを保存中…")
    lang = info.language if info else "?"
    header = (f"ファイル: {os.path.basename(audio)}\n範囲: {fmt(start)} 〜 {fmt(start + seg_len)}\n"
              f"検出言語: {lang} / エンジン: {engine} / 訳先: {target_name}\n{'=' * 50}\n\n")
    both, only, srt = [], [], []
    for i, r in enumerate(rows):
        t = trans[i] if trans else None
        both.append(f"[{fmt(r['start'])} - {fmt(r['end'])}]")
        if use_whisper_en:
            both.append(f"(英訳) {r['text']}")
        else:
            both.append(f"原文: {r['text']}")
            if t is not None:
                both.append(f"訳文: {t}")
        both.append("")
        main = t if t is not None else r["text"]
        only.append(main)
        srt.append(f"{i + 1}\n{fmt(r['start'], True)} --> {fmt(r['end'], True)}\n{main}\n")

    with open(stem + "_原文と訳文.txt", "w", encoding="utf-8-sig") as f:
        f.write(header + "\n".join(both))
    with open(stem + ("_訳文のみ.txt" if trans or use_whisper_en else "_文字起こし.txt"),
              "w", encoding="utf-8-sig") as f:
        f.write("\n".join(only))
    with open(stem + ".srt", "w", encoding="utf-8-sig") as f:
        f.write("\n".join(srt))

    progress(1.0, "完了")
    status = f"完了：{len(rows)}区間 / {fmt(start)}〜{fmt(start + seg_len)} / 検出言語 {lang}"
    return header + "\n".join(both), status


# ---------------- 画面（tkinter） ----------------
class App:
    def __init__(self, root):
        self.root = root
        root.title("音声翻訳ツール")
        root.geometry("980x720")
        self.q = queue.Queue()
        self.busy = False

        style = ttk.Style()
        try:
            style.theme_use("vista")
        except tk.TclError:
            pass
        font = ("Yu Gothic UI", 10)
        root.option_add("*Font", font)

        left = ttk.Frame(root, padding=12)
        left.pack(side="left", fill="y")
        right = ttk.Frame(root, padding=(0, 12, 12, 12))
        right.pack(side="left", fill="both", expand=True)

        ttk.Label(left, text="音声翻訳ツール", font=("Yu Gothic UI", 14, "bold")).pack(anchor="w")
        ttk.Label(left, text="指定した時間だけ切り出し、要約せず1文ずつ翻訳します").pack(anchor="w", pady=(0, 10))

        # ファイル
        ttk.Label(left, text="音声ファイル（mp3 / wav / m4a など）").pack(anchor="w")
        frow = ttk.Frame(left)
        frow.pack(fill="x", pady=(0, 2))
        self.audio = tk.StringVar()
        ttk.Entry(frow, textvariable=self.audio, width=34).pack(side="left", fill="x", expand=True)
        ttk.Button(frow, text="選ぶ…", command=self.pick).pack(side="left", padx=(4, 0))
        self.dur_label = ttk.Label(left, text="", foreground="#666")
        self.dur_label.pack(anchor="w", pady=(0, 8))

        # 時間
        trow = ttk.Frame(left)
        trow.pack(fill="x")
        ttk.Label(trow, text="開始").grid(row=0, column=0, sticky="w")
        ttk.Label(trow, text="終了（空欄＝最後まで）").grid(row=0, column=1, sticky="w", padx=(10, 0))
        self.start = tk.StringVar(value="0")
        self.end = tk.StringVar()
        ttk.Entry(trow, textvariable=self.start, width=14).grid(row=1, column=0, sticky="w")
        ttk.Entry(trow, textvariable=self.end, width=14).grid(row=1, column=1, sticky="w", padx=(10, 0))
        ttk.Label(left, text="数字だけ＝分（35 → 35分）／ 35:30 ／ 1:02:03",
                  foreground="#666").pack(anchor="w", pady=(2, 10))

        def combo(label, values, default):
            ttk.Label(left, text=label).pack(anchor="w")
            v = tk.StringVar(value=default)
            ttk.Combobox(left, textvariable=v, values=values, state="readonly", width=40).pack(anchor="w", pady=(0, 8))
            return v

        self.src_lang = combo("音声の言語", list(LANGS.keys()), "自動判定")
        self.model = combo("Whisperモデル（大きいほど正確・遅い／GPUなしは small 推奨）",
                           ["tiny", "base", "small", "medium", "large-v3"], "small")
        self.engine = combo("翻訳エンジン", ENGINES, ENGINES[0])
        self.target = combo("翻訳先の言語", list(TARGETS.keys()), "日本語")

        og = ttk.LabelFrame(left, text="Ollama設定（Ollamaを使うときだけ）", padding=6)
        og.pack(fill="x", pady=(0, 10))
        self.ollama_model = tk.StringVar(value="qwen2.5:7b")
        self.ollama_url = tk.StringVar(value="http://localhost:11434")
        ttk.Label(og, text="モデル名").grid(row=0, column=0, sticky="w")
        ttk.Entry(og, textvariable=self.ollama_model, width=28).grid(row=0, column=1, padx=4)
        ttk.Label(og, text="URL").grid(row=1, column=0, sticky="w")
        ttk.Entry(og, textvariable=self.ollama_url, width=28).grid(row=1, column=1, padx=4)

        self.run_btn = ttk.Button(left, text="▶ 切り出して翻訳する", command=self.start_run)
        self.run_btn.pack(fill="x", ipady=6)
        ttk.Button(left, text="📂 outputフォルダを開く", command=self.open_out).pack(fill="x", pady=(6, 0))

        # 右側
        self.status = tk.StringVar(value="音声ファイルを選んでください")
        ttk.Label(right, textvariable=self.status, wraplength=560).pack(anchor="w")
        self.bar = ttk.Progressbar(right, maximum=1000)
        self.bar.pack(fill="x", pady=(4, 8))
        self.text = scrolledtext.ScrolledText(right, wrap="word", font=("Yu Gothic UI", 10))
        self.text.pack(fill="both", expand=True)
        ttk.Button(right, text="結果をコピー", command=self.copy).pack(anchor="e", pady=(6, 0))

        root.after(100, self.poll)

    def pick(self):
        path = filedialog.askopenfilename(
            title="音声ファイルを選択",
            filetypes=[("音声ファイル", "*.mp3 *.wav *.m4a *.aac *.flac *.ogg *.mp4"), ("すべて", "*.*")])
        if path:
            self.audio.set(path)
            d = get_duration(path)
            self.dur_label.config(text=f"長さ：{fmt(d)}" if d else "")

    def open_out(self):
        try:
            os.startfile(OUT_DIR)
        except Exception:
            messagebox.showinfo("保存先", OUT_DIR)

    def copy(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.text.get("1.0", "end"))

    def start_run(self):
        if self.busy:
            return
        params = {k: getattr(self, k).get() for k in
                  ("audio", "start", "end", "src_lang", "model", "engine", "target",
                   "ollama_model", "ollama_url")}
        self.busy = True
        self.run_btn.config(state="disabled")
        self.text.delete("1.0", "end")
        self.bar["value"] = 0

        def work():
            try:
                result, status = process(params, lambda f, d: self.q.put(("p", f, d)))
                self.q.put(("done", result, status))
            except UserError as e:
                self.q.put(("err", str(e), None))
            except Exception as e:
                write_log("処理エラー")
                self.q.put(("err", f"{type(e).__name__}: {e}\n\n詳細は error_log.txt を確認してください。", None))

        threading.Thread(target=work, daemon=True).start()

    def poll(self):
        try:
            while True:
                kind, a, b = self.q.get_nowait()
                if kind == "p":
                    self.bar["value"] = a * 1000
                    self.status.set(b)
                elif kind == "done":
                    self.text.insert("1.0", a)
                    self.status.set(b + f"\n保存先：{OUT_DIR}")
                    self.bar["value"] = 1000
                    self.finish()
                elif kind == "err":
                    self.status.set("エラーが発生しました")
                    self.finish()
                    messagebox.showerror("エラー", a)
        except queue.Empty:
            pass
        self.root.after(150, self.poll)

    def finish(self):
        self.busy = False
        self.run_btn.config(state="normal")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()

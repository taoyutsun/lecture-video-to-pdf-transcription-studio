"""Run the local engine outside the UI process so that native failures are isolated."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading

from .cohere_setup import LANGUAGES, status
from .models import TranscriptSegment
from .utils import find_ffmpeg


class DeviceUnavailable(RuntimeError):
    pass


def _read_events(stream, events):
    try:
        for line in stream:
            events.put(line)
    finally:
        events.put(None)


def _events(request):
    command = [sys.executable]
    if getattr(sys, "frozen", False):
        command.append("--cohere-worker")
    else:
        command.extend(["-m", "lecture_video_to_pdf.cohere_worker"])
    env = {k: v for k, v in os.environ.items() if k.upper() in {
        "PATH", "WINDIR", "SYSTEMROOT", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "TEMP", "TMP",
        "PROGRAMFILES", "PROGRAMDATA", "NUMBER_OF_PROCESSORS", "SYSTEMDRIVE", "HF_HOME",
        "HF_HUB_CACHE", "AAW_HOME", "VULKAN_SDK",
    }}
    if not getattr(sys, "frozen", False):
        env["PYTHONPATH"] = os.path.dirname(os.path.dirname(__file__))
    events = queue.Queue()
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, env=env, creationflags=subprocess.CREATE_NO_WINDOW) as proc:
        try:
            proc.stdin.write(json.dumps(request).encode() + b"\n")
            proc.stdin.close()
            threading.Thread(target=_read_events, args=(proc.stdout, events), daemon=True).start()
            loaded = False
            while True:
                raw = events.get(timeout=900 if loaded else 180)
                if not raw:
                    if not loaded:
                        raise DeviceUnavailable("Cohere 無法載入模型，請檢查裝置與執行元件。")
                    raise RuntimeError("Cohere 執行程序意外結束。")
                event = json.loads(raw)
                if event.get("error") == "load":
                    raise DeviceUnavailable("Cohere 無法在指定裝置載入，請檢查顯示卡驅動或選擇 CPU。")
                if event.get("error") == "audio":
                    raise RuntimeError("無法讀取音軌，請檢查媒體檔案。")
                if event.get("error"):
                    raise RuntimeError("Cohere 解碼失敗，請檢查媒體或改用其他本機引擎。")
                if event.get("done"):
                    if proc.wait(timeout=30):
                        raise RuntimeError("Cohere 執行程序異常結束。")
                    return
                loaded = True
                yield event
        except (queue.Empty, subprocess.TimeoutExpired):
            raise RuntimeError("Cohere 執行逾時。") from None
        finally:
            if proc.poll() is None:
                proc.kill()


def transcribe(path, device, language, timed, progress):
    info = status()
    if not info["supported"] or not info["runtime"] or not info["model"]:
        raise RuntimeError("請先在 Windows x64 的 Web UI 安裝 Cohere Transcribe 2。")
    if device not in ("auto", "vulkan", "cpu"):
        raise ValueError("Cohere 裝置需選 auto、vulkan 或 cpu。")
    if language and language not in LANGUAGES:
        raise ValueError("Cohere 不支援此語言，請改選自動偵測或其他引擎。")
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("Cohere 需要 FFmpeg。")
    warnings = []
    texts, segments = [], []
    aligned = True
    for selected in (["vulkan", "cpu"] if device == "auto" else [device]):
        progress(0.82, f"載入 Cohere Transcribe 2（{selected}）")
        try:
            for event in _events(dict(path=str(path.resolve()), ffmpeg=str(ffmpeg), language=language or "auto",
                                      timed=timed, device=selected)):
                if "device" in event:
                    used = "CPU" if selected == "cpu" else "Vulkan / " + event["device"]
                    progress(0.85, f"Cohere Transcribe 2 · {used}")
                    continue
                offset = event["offset"]
                progress(0.90, f"Cohere 轉錄中 · {used} · 已處理第 {len(texts) + 1} 段")
                if event["text"]:
                    texts.append(event["text"])
                    if timed and not event["cues"]:
                        aligned = False
                for start, end, text in event["cues"] or []:
                    segments.append(TranscriptSegment(start + offset, end + offset, text))
            break
        except DeviceUnavailable:
            if device != "auto" or selected == "cpu":
                raise
            warnings.append("無法載入 Vulkan 獨立顯卡，已使用 CPU。")
    if not texts:
        raise RuntimeError("Cohere 未辨識到語音。")
    if not aligned:
        warnings.append("部分字詞缺少可靠時間碼，已保留完整 TXT，未產生 SRT 或投影片對照。")
        segments = []
    return "\n".join(texts), segments, used, warnings

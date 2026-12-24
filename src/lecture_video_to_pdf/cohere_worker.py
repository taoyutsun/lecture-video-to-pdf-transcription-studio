"""One isolated transcribe.cpp session per media file, with bounded PCM buffers."""
import json
import re
import subprocess
import sys

import numpy as np

from .cohere_native import ASR, align
from .cohere_setup import NATIVE, model_path

RATE = 16000
WINDOW = 240


def chunks(stream):
    # Look for a quiet 100 ms boundary near the end of each window.
    unit = RATE * 4
    pending = b""
    offset = 0
    while True:
        buf = pending + stream.read(WINDOW * unit - len(pending))
        if not buf:
            return
        cut = len(buf)
        if len(buf) == WINDOW * unit:
            tail = np.frombuffer(buf, dtype="<f4", offset=(WINDOW - 8) * unit)
            levels = np.mean(np.square(tail.reshape(-1, RATE // 10)), axis=1)
            cut = (WINDOW - 8) * unit + (int(levels.argmin()) * 2 + 1) * (unit // 20)
        yield offset / unit, buf[:cut]
        pending = buf[cut:]
        offset += cut


def recognize(model, pcm, language, timed):
    text, words = model.decode(pcm, language, timed)
    # CJK needs an explicit language for fine-grained word timing.
    if timed and language == "auto" and re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", text) and not re.search(r"[가-힣]", text):
        language = "ja" if re.search(r"[\u3040-\u30ff]", text) else "zh"
        text, words = model.decode(pcm, language, True)
    try:
        cues = align(text, words) if timed else []
    except ValueError:
        cues = None
    return text.strip(), cues


def emit(**data):
    print(json.dumps(data, ensure_ascii=True), flush=True)


def main():
    request = json.loads(sys.stdin.buffer.readline())
    try:
        model = ASR(model_path(), NATIVE, cpu=request["device"] == "cpu")
    except Exception:
        emit(error="load")
        return 1
    try:
        device = getattr(model, "device_name", "CPU")
        emit(device=device)
        command = [request["ffmpeg"], "-nostdin", "-v", "error", "-i", request["path"],
                   "-map", "0:a:0", "-f", "f32le", "-ar", str(RATE), "-ac", "1", "-"]
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW) as ff:
            try:
                for offset, pcm in chunks(ff.stdout):
                    text, cues = recognize(model, pcm, request["language"], request["timed"])
                    emit(offset=offset, text=text, cues=cues)
            except Exception:
                ff.kill()
                raise
            if ff.wait(timeout=30):
                emit(error="audio")
                return 1
        emit(done=True)
        return 0
    except Exception:
        emit(error="decode")
        return 1
    finally:
        model.finish()


if __name__ == "__main__":
    raise SystemExit(main())

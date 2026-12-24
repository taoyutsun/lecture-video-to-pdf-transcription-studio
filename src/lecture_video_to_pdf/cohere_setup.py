"""Pinned local Cohere Transcribe 2 resources for Windows x64."""
from __future__ import annotations

import hashlib
import os
import platform
import shutil
import tarfile
import tempfile
import threading
from pathlib import Path

import httpx

MODEL = "cohere-transcribe-2.0-Q8_0.gguf"
REVISION = "c5ee570b152bafdede71a08da15a10526d889209"
REPO = "handy-computer/cohere-transcribe-2.0-gguf"
MODEL_URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{MODEL}"
MODEL_SIZE = 2352361856
MODEL_HASH = "5541edf296d1c2eac72aa299d653ad750dc1161c8986e1a3df560c3f1507d9ca"
NATIVE_URL = "https://github.com/handy-computer/transcribe.cpp/releases/download/v0.6.0/transcribe-native-0.6.0-windows-x86_64-cpu-vulkan.tar.gz"
NATIVE_HASH = "d30604227513b5b6545544940806379b5d4e2349efd47265d4db6611cdab453f"
ROOT = Path(os.getenv("LOCALAPPDATA") or Path.home()) / "LectureVideo2PDF" / "cohere"
NATIVE = ROOT / "native-0.6.0"
LANGUAGES = ("zh", "en", "ja", "ko", "fr", "de", "es", "it", "pt", "ar", "nl", "pl", "el", "vi")
_lock = threading.Lock()


def model_path():
    hf_home = Path(os.getenv("HF_HOME") or Path.home() / ".cache" / "huggingface")
    hub = Path(os.getenv("HF_HUB_CACHE") or hf_home / "hub")
    workflow = Path(os.getenv("AAW_HOME") or ROOT.parents[1] / "AgentAudioWorkflow")
    for path in (ROOT / MODEL, hub / ("models--" + REPO.replace("/", "--")) / "snapshots" / REVISION / MODEL,
                 workflow / "models" / "cohere" / REVISION / MODEL):
        if path.is_file() and path.stat().st_size == MODEL_SIZE:
            return path
    return None


def status():
    return {
        "supported": os.name == "nt" and platform.machine().lower() in ("amd64", "x86_64"),
        "model": model_path() is not None,
        "runtime": (NATIVE / "transcribe.dll").is_file(),
        "languages": LANGUAGES,
    }


def download(url, dest, digest, size):
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        part = Path(tmp) / "download"
        sha = hashlib.sha256()
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as response, part.open("wb") as f:
            response.raise_for_status()
            for chunk in response.iter_bytes(1024 * 1024):
                if f.tell() + len(chunk) > size:
                    raise ValueError("size")
                sha.update(chunk)
                f.write(chunk)
        if part.stat().st_size != size or sha.hexdigest() != digest:
            raise ValueError("checksum")
        os.replace(part, dest)


def install():
    if not status()["supported"]:
        raise RuntimeError("Cohere 本機引擎目前支援 Windows x64。")
    with _lock:
        ROOT.mkdir(parents=True, exist_ok=True)
        if not status()["runtime"]:
            with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
                archive = Path(tmp) / "native.tar.gz"
                download(NATIVE_URL, archive, NATIVE_HASH, 18044508)
                folder = Path(tmp) / "runtime"
                folder.mkdir()
                with tarfile.open(archive, "r:gz") as bundle:
                    for item in bundle:
                        if not item.isfile():
                            continue
                        parts = Path(item.name).parts
                        target = folder.joinpath(*parts[1:])
                        if not target.resolve().is_relative_to(folder.resolve()):
                            raise ValueError("archive path")
                        target.parent.mkdir(exist_ok=True, parents=True)
                        with bundle.extractfile(item) as src, target.open("wb") as dest:
                            shutil.copyfileobj(src, dest)
                if not (folder / "transcribe.dll").is_file():
                    raise ValueError("missing runtime")
                folder.rename(NATIVE)
        if not model_path():
            download(MODEL_URL, ROOT / MODEL, MODEL_HASH, MODEL_SIZE)
    return status()

"""Gemini Developer API file transcription (not Google Cloud Speech-to-Text)."""
from __future__ import annotations

import math
import mimetypes
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from .models import TranscriptSegment

GEMINI_HOST = "generativelanguage.googleapis.com"
GEMINI_BASE_URL = f"https://{GEMINI_HOST}/v1beta"
GEMINI_TRANSCRIBE = "gemini-transcribe-1"
GEMINI_TRANSCRIBE_LEGACY = "gemini-3.5-transcribe"
GEMINI_TRANSCRIBE_MODELS = (GEMINI_TRANSCRIBE, GEMINI_TRANSCRIBE_LEGACY)


def gemini_request_limit(model: str, timed: bool) -> int:
    """Bound synchronous requests; longer files use the existing local chunker."""
    if model not in GEMINI_TRANSCRIBE_MODELS:
        raise ValueError("Unsupported Gemini transcription model.")
    return 30 * 60 if model == GEMINI_TRANSCRIBE_LEGACY and timed else 60 * 60
FILE_NAME_RE = re.compile(r"files/[A-Za-z0-9_-]+")
CJK = re.compile(r"[\u3000-\u30ff\u3400-\u9fff\uac00-\ud7af]")
PUNCT = re.compile(r"^[,.;:!?%，。！？；：、)\]」』）”’]+$")
STOP = re.compile(r"[。！？.!?][」』）”’]*$")
LANGUAGE_CODES = {
    "zh": "cmn-Hans-CN", "en": "en-US", "ja": "ja-JP", "ko": "ko-KR",
    "fr": "fr-FR", "de": "de-DE", "es": "es-ES", "it": "it-IT",
    "pt": "pt-BR", "ru": "ru-RU", "ar": "ar-EG",
}


def _raise(response: httpx.Response, operation: str) -> None:
    if not 200 <= response.status_code < 300:
        raise RuntimeError(f"Gemini {operation} failed (HTTP {response.status_code}).")


def _trusted_url(url: str) -> bool:
    parts = urlsplit(url)
    return (
        parts.scheme == "https" and parts.hostname == GEMINI_HOST
        and parts.port in {None, 443} and parts.username is None
        and parts.password is None and not parts.fragment
    )


def _payload(response: httpx.Response, operation: str) -> dict[str, Any]:
    _raise(response, operation)
    data = response.json()
    if not isinstance(data, dict):
        raise RuntimeError(f"Gemini {operation} returned an unexpected response.")
    return data


def test_gemini_endpoint(base_url: str, key: str, model: str = GEMINI_TRANSCRIBE) -> dict[str, Any]:
    if base_url != GEMINI_BASE_URL or not key:
        return {"ok": False, "message": "Gemini requires its official endpoint and a Gemini API key.", "models": []}
    if model not in GEMINI_TRANSCRIBE_MODELS:
        return {"ok": False, "message": "Unsupported Gemini transcription model.", "models": []}
    try:
        with httpx.Client(timeout=8, follow_redirects=False) as client:
            _raise(client.get(f"{base_url}/models/{model}", headers={"x-goog-api-key": key}), "model lookup")
        return {"ok": True, "message": "Gemini model lookup succeeded (no test audio uploaded).", "models": [model]}
    except (RuntimeError, httpx.HTTPError) as exc:
        return {"ok": False, "message": str(exc).replace(key, "[redacted]"), "models": []}


def _mime(path: Path) -> str:
    suffix = path.suffix.lower()
    return {".m4a": "audio/mp4", ".flac": "audio/flac", ".wav": "audio/wav", ".mp3": "audio/mpeg",
            ".ogg": "audio/ogg", ".opus": "audio/ogg", ".aac": "audio/aac"}.get(suffix,
            mimetypes.guess_type(path.name)[0] or "application/octet-stream")


def _word_time(value: object) -> float:
    if not isinstance(value, str) or not re.fullmatch(r"\d+(?:\.\d+)?s", value):
        raise ValueError("Gemini returned an invalid audio time offset.")
    return float(value[:-1])


def _join_token(text: str, word: str) -> str:
    if not text or PUNCT.fullmatch(word) or CJK.search(text[-1]) and CJK.search(word[0]):
        return text + word
    return text + " " + word


def _word_segments(words: list[dict], duration: float) -> list[TranscriptSegment]:
    segments: list[TranscriptSegment] = []
    cue: TranscriptSegment | None = None

    def flush() -> None:
        nonlocal cue
        if cue is not None:
            segments.append(cue)
            cue = None

    previous_start = -1.0
    for item in words:
        token = str(item.get("text") or "").strip()
        if not token:
            continue
        start = _word_time(item.get("start_offset"))
        end = _word_time(item.get("end_offset"))
        if not math.isfinite(start) or not math.isfinite(end) or start < previous_start or end < start or end > duration + 0.25:
            raise RuntimeError("Gemini returned out-of-order or out-of-range audio offsets.")
        if end == start:
            if cue is not None and PUNCT.fullmatch(token):
                cue.text += token
            elif not PUNCT.fullmatch(token):
                raise RuntimeError("Gemini returned an untimed word; cannot write a faithful SRT.")
            continue
        previous_start = start
        speaker = item.get("speaker") or None
        candidate = _join_token(cue.text, token) if cue else token
        if cue is not None and (start - cue.end >= 0.8 or end - cue.start > 6.0
                                or len(candidate) > 55 or speaker != cue.speaker
                                or (STOP.search(cue.text) and start >= cue.end)):
            flush()
        if cue is None:
            cue = TranscriptSegment(start, end, token, speaker)
        else:
            cue.text = candidate
            cue.end = max(cue.end, end)
    flush()
    return segments


def parse_interaction(body: dict, timed: bool, duration: float) -> tuple[str, list[TranscriptSegment]]:
    if body.get("status") != "completed":
        raise RuntimeError("Gemini did not complete transcription.")
    contents = [
        part
        for step in body.get("steps", []) if step.get("type") == "model_output"
        for part in step.get("content", []) if part.get("type") == "text"
    ]
    if not contents:
        raise RuntimeError("Gemini response contained no transcription output.")
    text = "\n".join(str(part.get("text") or "").strip() for part in contents).strip()
    if not timed:
        return text, []
    words = [
        item for part in contents for item in part.get("annotations", [])
        if item.get("type") == "word_info"
    ]
    segments = _word_segments(words, duration)
    if not segments and text:
        raise RuntimeError("Gemini returned text without word timestamps. No SRT was written.")
    return text, segments


def transcribe_gemini_file(
    client: httpx.Client, path: Path, options, duration: float, *, timed: bool,
) -> tuple[str, list[TranscriptSegment], list[str]]:
    base = options.endpoint_base_url.rstrip("/")
    if base != GEMINI_BASE_URL or options.model not in GEMINI_TRANSCRIBE_MODELS or not options.api_key:
        raise ValueError("Gemini transcription requires the Gemini profile, a valid model, and an API key.")
    limit = gemini_request_limit(options.model, timed)
    if duration > limit:
        raise ValueError(f"Gemini synchronous requests in Lecture Studio are limited to {limit // 60} minutes.")
    auth = {"x-goog-api-key": options.api_key}
    length = str(path.stat().st_size)
    mime = _mime(path)
    init = client.post(
        f"https://{GEMINI_HOST}/upload/v1beta/files",
        headers={**auth, "X-Goog-Upload-Protocol": "resumable", "X-Goog-Upload-Command": "start",
                 "X-Goog-Upload-Header-Content-Length": length, "X-Goog-Upload-Header-Content-Type": mime},
        json={"file": {"display_name": "Lecture Studio audio"}},
    )
    _raise(init, "upload initialization")
    upload_url = init.headers.get("X-Goog-Upload-URL", "")
    if not _trusted_url(upload_url):
        raise RuntimeError("Gemini returned an unexpected upload endpoint; audio was not sent.")
    with path.open("rb") as stream:
        uploaded = _payload(client.post(
            upload_url,
            headers={"Content-Length": length, "X-Goog-Upload-Offset": "0",
                     "X-Goog-Upload-Command": "upload, finalize"},
            content=stream,
        ), "file upload").get("file", {})
    name = str(uploaded.get("name", ""))
    if not FILE_NAME_RE.fullmatch(name):
        raise RuntimeError("Gemini returned an invalid file name.")
    warnings: list[str] = []
    try:
        processing_deadline = time.monotonic() + 60
        while uploaded.get("state") == "PROCESSING" and time.monotonic() < processing_deadline:
            time.sleep(1)
            uploaded = _payload(client.get(f"{base}/{name}", headers=auth), "file status")
        if uploaded.get("state") not in {"ACTIVE", None}:
            raise RuntimeError("Gemini could not prepare the uploaded audio file.")
        uri = str(uploaded.get("uri", ""))
        if not _trusted_url(uri) or urlsplit(uri).path != f"/v1beta/{name}":
            raise RuntimeError("Gemini returned an unexpected file URI.")
        mode: dict[str, Any] = {"type": "verbatim"}
        if timed:
            mode["timestamp_granularities"] = ["word"]
        config: dict[str, Any] = {"mode": mode}
        lang = (options.language or "").lower()
        if lang and lang != "auto":
            code = LANGUAGE_CODES.get("zh" if lang.startswith("zh") else lang)
            if code:
                config["language_codes"] = [code]
        audio_input = {"type": "audio", "uri": uri, "mime_type": mime}
        result = _payload(client.post(
            f"{base}/interactions", headers=auth,
            json={"model": options.model, "store": False, "input": [audio_input],
                  "generation_config": {"transcription_config": config}},
        ), "transcription")
        text, segments = parse_interaction(result, timed, duration)
    finally:
        try:
            deleted = client.delete(f"{base}/{name}", headers=auth, timeout=15)
            if not (200 <= deleted.status_code < 300 or deleted.status_code == 404):
                warnings.append("Gemini could not delete the temporary uploaded audio file.")
        except httpx.HTTPError:
            warnings.append("Gemini could not delete the temporary uploaded audio file.")
    return text, segments, warnings

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from lecture_video_to_pdf.asr import (
    _fmt_ts,
    _openai_transcription_data,
    _run_openai_chunked,
    run_openai_compatible,
)
from lecture_video_to_pdf.gemini_asr import GEMINI_BASE_URL, GEMINI_TRANSCRIBE, GEMINI_TRANSCRIBE_LEGACY, gemini_request_limit, parse_interaction, transcribe_gemini_file
from lecture_video_to_pdf.models import AsrOptions
from lecture_video_to_pdf.providers import ProviderProfiles, default_settings
from lecture_video_to_pdf.remote_asr import AudioChunk


def interaction(text="你好 OpenAI。", words=None):
    if words is None:
        words = [
            {"type": "word_info", "text": "你好", "start_offset": "0.200s", "end_offset": "0.600s"},
            {"type": "word_info", "text": "OpenAI。", "start_offset": "0.800s", "end_offset": "1.500s"},
            {"type": "word_info", "text": "結束。", "start_offset": "2.700s", "end_offset": "3.100s"},
        ]
    return {"status": "completed", "steps": [{"type": "model_output", "content": [
        {"type": "text", "text": text, "annotations": words}
    ]}]}


class GeminiTranscriptTests(unittest.TestCase):
    def options(self, **overrides):
        return AsrOptions(**{
            "engine": "openai-compatible", "model": GEMINI_TRANSCRIBE,
            "api_key": "test-secret-only", "endpoint_base_url": GEMINI_BASE_URL,
            "response_format": "srt", **overrides,
        })

    def test_real_time_offsets_and_mixed_text(self):
        _, segments = parse_interaction(interaction(), timed=True, duration=4)
        self.assertEqual([(x.start, x.end, x.text) for x in segments],
                         [(0.2, 1.5, "你好 OpenAI。"), (2.7, 3.1, "結束。")])
        self.assertEqual(_fmt_ts(59.9997), "00:01:00,000")

    def test_reject_missing_or_out_of_bounds_word_offsets(self):
        with self.assertRaisesRegex(RuntimeError, "without word timestamps"):
            parse_interaction(interaction(words=[]), timed=True, duration=4)
        with self.assertRaisesRegex(RuntimeError, "out-of-range"):
            parse_interaction(interaction(), timed=True, duration=1)
        with self.assertRaisesRegex(RuntimeError, "did not complete"):
            parse_interaction({"status": "incomplete"}, timed=False, duration=4)
        self.assertEqual(parse_interaction(interaction(words=[]), timed=False, duration=4)[0], "你好 OpenAI。")

    def test_resumable_upload_interaction_and_cleanup(self):
        for model in (GEMINI_TRANSCRIBE, GEMINI_TRANSCRIBE_LEGACY):
            with self.subTest(model=model):
                self.check_resumable_upload(model)

    def check_resumable_upload(self, model):
        trace = []

        def handle(req):
            trace.append((req.method, req.url.path))
            if req.url.path == "/upload/v1beta/files":
                self.assertEqual(req.headers["x-goog-api-key"], "test-secret-only")
                self.assertEqual(req.headers["x-goog-upload-command"], "start")
                return httpx.Response(200, headers={"x-goog-upload-url": "https://generativelanguage.googleapis.com/upload/session"})
            if req.url.path == "/upload/session":
                self.assertNotIn("x-goog-api-key", req.headers)
                self.assertEqual(req.headers["x-goog-upload-command"], "upload, finalize")
                self.assertEqual(req.content, b"fixture audio")
                return httpx.Response(200, json={"file": {"name": "files/test01", "state": "ACTIVE",
                    "uri": GEMINI_BASE_URL + "/files/test01"}})
            if req.url.path == "/v1beta/interactions":
                self.assertEqual(req.headers["x-goog-api-key"], "test-secret-only")
                payload = json.loads(req.content)
                self.assertIs(payload["store"], False)
                self.assertEqual(payload["model"], model)
                self.assertEqual(payload["generation_config"]["transcription_config"]["mode"],
                                 {"type": "verbatim", "timestamp_granularities": ["word"]})
                uri = GEMINI_BASE_URL + "/files/test01"
                expected_input = {"type": "audio", "uri": uri, "mime_type": "audio/flac"}
                self.assertEqual(payload["input"], [expected_input])
                return httpx.Response(200, json=interaction())
            if req.url.path == "/v1beta/files/test01" and req.method == "DELETE":
                return httpx.Response(204)
            self.fail(f"Unexpected request: {req.method} {req.url}")

        with tempfile.TemporaryDirectory() as tmp, httpx.Client(transport=httpx.MockTransport(handle)) as client:
            path = Path(tmp) / "test.flac"
            path.write_bytes(b"fixture audio")
            text, segments, warnings = transcribe_gemini_file(client, path, self.options(model=model), 4, timed=True)
            self.assertEqual(text, "你好 OpenAI。")
            self.assertEqual(len(segments), 2)
            self.assertEqual(warnings, [])
            self.assertEqual(trace[-1], ("DELETE", "/v1beta/files/test01"))

    def test_untrusted_upload_url_never_gets_audio(self):
        trace = []

        def handle(req):
            trace.append(req.url.host)
            return httpx.Response(200, headers={"x-goog-upload-url": "https://elsewhere.example/upload"})

        with tempfile.TemporaryDirectory() as tmp, httpx.Client(transport=httpx.MockTransport(handle)) as client:
            path = Path(tmp) / "test.flac"
            path.touch()
            with self.assertRaisesRegex(RuntimeError, "audio was not sent"):
                transcribe_gemini_file(client, path, self.options(), 4, timed=True)
        self.assertEqual(trace, ["generativelanguage.googleapis.com"])

    def test_silence_reports_no_srt_without_inventing_timings(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            path = output / "silent.wav"
            path.touch()
            with patch("lecture_video_to_pdf.asr.probe_media_duration", return_value=3), \
                    patch("lecture_video_to_pdf.asr.transcribe_gemini_file",
                          return_value=(*parse_interaction(interaction(text="", words=[]), True, 3), [])):
                result = run_openai_compatible(path, output, self.options(), [], lambda *_: None, True)
            self.assertNotIn("transcript_srt_path", result)
            self.assertNotIn("slide_map_path", result)
            self.assertFalse((output / "transcript.srt").exists())
            self.assertTrue(any("no timed speech" in warning for warning in result["warnings"]))

    def test_compose_chunked_srt_and_enforce_duration(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            path = output / "recording.wav"
            path.touch()
            chunks_dir = output / "chunks"
            chunks_dir.mkdir()
            manifest = output / "manifest.json"
            manifest.write_text('{"chunks": []}', encoding="utf-8")
            chunks = [
                AudioChunk(1, chunks_dir / "1.flac", 0, 1000, 0, 1000, 1),
                AudioChunk(2, chunks_dir / "2.flac", 1000, 2000, 1000, 2000, 1),
            ]
            with patch("lecture_video_to_pdf.asr.probe_media_duration", return_value=2000), \
                    patch("lecture_video_to_pdf.asr.prepare_audio_chunks", return_value=(chunks, chunks_dir, manifest)) as prepare, \
                    patch("lecture_video_to_pdf.asr.transcribe_gemini_file",
                          side_effect=lambda *a, **k: (*parse_interaction(interaction(), True, 4), [])):
                result = run_openai_compatible(path, output, self.options(model=GEMINI_TRANSCRIBE_LEGACY), [], lambda *_: None, False)
                srt = Path(result["transcript_srt_path"]).read_text(encoding="utf-8")
                self.assertIn("00:00:00,200 --> 00:00:01,500", srt)
                self.assertIn("00:16:40,200 --> 00:16:41,500", srt)
                self.assertEqual(prepare.call_args.kwargs["max_duration_seconds"], 1799)
                self.assertEqual(prepare.call_args.kwargs["overlap_seconds"], 0)
                self.assertTrue(json.loads(manifest.read_text(encoding="utf-8"))["completed"])
                with self.assertRaisesRegex(RuntimeError, "choose Auto or Chunked"):
                    run_openai_compatible(path, output, self.options(model=GEMINI_TRANSCRIBE_LEGACY, endpoint_upload_strategy="direct"), [], lambda *_: None, False)


    def test_new_default_and_legacy_selection(self):
        self.assertEqual(default_settings("gemini")["model"], GEMINI_TRANSCRIBE)
        self.assertEqual(gemini_request_limit(GEMINI_TRANSCRIBE, True), 3600)
        self.assertEqual(gemini_request_limit(GEMINI_TRANSCRIBE_LEGACY, True), 1800)
        self.assertEqual(gemini_request_limit(GEMINI_TRANSCRIBE_LEGACY, False), 3600)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "preferences.json"
            path.write_text(json.dumps({"version": 1, "active_profile": "gemini", "profiles": {
                "gemini": {"model": GEMINI_TRANSCRIBE_LEGACY, "models": [GEMINI_TRANSCRIBE_LEGACY]}
            }}), encoding="utf-8")
            profile = next(x for x in ProviderProfiles(path).snapshot()["profiles"] if x["id"] == "gemini")
            self.assertEqual(profile["model"], GEMINI_TRANSCRIBE_LEGACY)
            self.assertEqual(profile["models"], [GEMINI_TRANSCRIBE, GEMINI_TRANSCRIBE_LEGACY])
            self.assertTrue(profile["model_capabilities"][GEMINI_TRANSCRIBE_LEGACY]["legacy"])

    def test_new_model_writes_direct_cue_past_old_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            audio = output / "lecture.flac"
            audio.touch()
            words = [{"type": "word_info", "text": "End", "start_offset": "1861.0s", "end_offset": "1862.0s"}]
            valid = (*parse_interaction(interaction("End", words), True, 1863), [])
            with patch("lecture_video_to_pdf.asr.probe_media_duration", return_value=1863), \
                    patch("lecture_video_to_pdf.asr.transcribe_gemini_file", return_value=valid) as send, \
                    patch("lecture_video_to_pdf.asr.prepare_audio_chunks") as chunk:
                result = run_openai_compatible(audio, output, self.options(), [], lambda *_: None, False)
                chunk.assert_not_called()
                self.assertEqual(send.call_args.args[3], 1863)
                self.assertIn("00:31:01,000 --> 00:31:02,000", Path(result["transcript_srt_path"]).read_text(encoding="utf-8"))


class OpenAIOutputTests(unittest.TestCase):
    def options(self, model, fmt):
        return AsrOptions(engine="openai-compatible", model=model, response_format=fmt,
                          endpoint_base_url="https://api.openai.com/v1", language="zh-TW")

    def test_current_txt_and_legacy_diarized_request(self):
        self.assertEqual(_openai_transcription_data(self.options("gpt-transcribe", "text")),
                         {"model": "gpt-transcribe", "response_format": "json"})
        self.assertEqual(_openai_transcription_data(self.options("gpt-4o-transcribe-diarize", "srt")),
                         {"model": "gpt-4o-transcribe-diarize", "response_format": "diarized_json",
                          "language": "zh", "chunking_strategy": "auto"})
        with self.assertRaisesRegex(RuntimeError, "text"):
            run_openai_compatible(Path("unused.wav"), Path("."), self.options("gpt-transcribe", "srt"), [], lambda *_: None)

    def test_direct_diarized_exports_real_cues_and_text_model_only_writes_txt(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "audio.wav"
            path.touch()
            req = httpx.Request("POST", "https://api.openai.com/v1/audio/transcriptions")
            def stub(**payload):
                return httpx.Response(200, json=payload, request=req), 1
            with patch("lecture_video_to_pdf.asr.post_transcription_with_retry",
                       return_value=stub(text="Example", segments=[{"text": "Example", "start": 0.2, "end": 1.8, "speaker": "A"}])):
                result = run_openai_compatible(path, directory, self.options("gpt-4o-transcribe-diarize", "srt"), [], lambda *_: None)
                srt = Path(result["transcript_srt_path"]).read_text(encoding="utf-8")
                self.assertIn("00:00:00,200 --> 00:00:01,800", srt)
                self.assertIn("A: Example", srt)
            with patch("lecture_video_to_pdf.asr.post_transcription_with_retry", return_value=stub(text="Only text")):
                result = run_openai_compatible(path, directory, self.options("gpt-transcribe", "text"), [], lambda *_: None)
                self.assertNotIn("transcript_srt_path", result)
                self.assertNotIn("slide_map_path", result)
                self.assertEqual(Path(result["transcript_path"]).read_text(encoding="utf-8").strip(), "Only text")

    def test_chunked_text_missing_timing_does_not_fabricate_srt(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            manifest = directory / "manifest.json"
            manifest.write_text('{"chunks":[{"index":1}]}', encoding="utf-8")
            chunk = AudioChunk(1, directory / "chunk.flac", 0, 4, 0, 4, 1)
            response = httpx.Response(200, json={"text": "No timestamps"},
                                      request=httpx.Request("POST", "https://api.openai.com/v1/audio/transcriptions"))
            with patch("lecture_video_to_pdf.asr.prepare_audio_chunks", return_value=([chunk], directory, manifest)), \
                    patch("lecture_video_to_pdf.asr.post_transcription_with_retry", return_value=(response, 1)):
                with self.assertRaisesRegex(RuntimeError, "No SRT"):
                    _run_openai_chunked(directory / "audio.wav", directory, self.options("whisper-1", "srt"), [], lambda *_: None, True)
                self.assertFalse((directory / "transcript.srt").exists())
                self.assertFalse(json.loads(manifest.read_text(encoding="utf-8"))["completed"])

    def test_saved_profile_keeps_selection_and_gets_new_presets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "preferences.json"
            saved = {**default_settings("openai"), "model": "whisper-1", "models": ["whisper-1"], "response_format": "srt"}
            path.write_text(json.dumps({"version": 1, "active_profile": "openai", "profiles": {"openai": saved}}),
                            encoding="utf-8")
            snapshot = ProviderProfiles(path).snapshot()
            profiles = {p["id"]: p for p in snapshot["profiles"]}
            self.assertEqual(profiles["openai"]["model"], "whisper-1")
            self.assertIn("gpt-transcribe", profiles["openai"]["models"])
            self.assertFalse(profiles["openai"]["model_capabilities"]["gpt-transcribe"]["timestamps"])
            self.assertEqual(profiles["openai"]["model_capabilities"]["whisper-1"]["deprecated_on"], "2027-02-26")
            self.assertTrue(profiles["gemini"]["model_capabilities"][GEMINI_TRANSCRIBE]["timestamps"])

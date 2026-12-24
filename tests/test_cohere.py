import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from lecture_video_to_pdf import cohere_asr, cohere_setup, cohere_worker
from lecture_video_to_pdf.api import create_app
from lecture_video_to_pdf.asr import run_asr_if_requested
from lecture_video_to_pdf.models import AsrOptions, SlideFrame


class CohereTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "語音 測試.wav"
        self.file.touch()
        self.options = AsrOptions(engine="cohere", language="zh-TW", response_format="srt")
        for mock in (
            patch.object(cohere_asr, "status", return_value=dict(supported=True, runtime=True, model=True)),
            patch.object(cohere_asr, "find_ffmpeg", return_value="ffmpeg"),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def run_local(self, events):
        slide = SlideFrame(1, 0, 0, "slide", "thumb", 0, "")
        with patch.object(cohere_asr, "_events", return_value=events) as mock:
            result = run_asr_if_requested(self.file, self.root, self.options, [slide], lambda *_: None)
            self.assertEqual(mock.call_args.args[0]["language"], "zh")
            return result

    def test_timed_merge_and_map(self):
        result = self.run_local([
            dict(device="GPU"),
            dict(offset=0, text="测试", cues=[[0, 1, "测试"]]),
            dict(offset=233.5, text="语音", cues=[[1, 2, "语音"]]),
        ])
        self.assertEqual(result["asr_device"], "Vulkan / GPU")
        self.assertIn("00:03:54,500", Path(result["transcript_srt_path"]).read_text(encoding="utf-8"))
        self.assertIn("語音", Path(result["slide_map_path"]).read_text(encoding="utf-8"))

    def test_unaligned_text_kept_without_partial_subtitles(self):
        result = self.run_local([dict(device="GPU"), dict(offset=0, text="测试", cues=None)])
        self.assertTrue(result["warnings"])
        self.assertNotIn("transcript_srt_path", result)
        self.assertNotIn("slide_map_path", result)
        self.assertIn("測試", Path(result["transcript_path"]).read_text(encoding="utf-8"))

    def test_text_only(self):
        self.options.response_format = "text"
        result = self.run_local([dict(device="GPU"), dict(offset=0, text="测试", cues=[])])
        self.assertFalse(result["warnings"])
        self.assertNotIn("transcript_srt_path", result)

    def test_auto_retries_only_on_load_failure(self):
        events = [dict(device="CPU"), dict(offset=0, text="ok", cues=[])]
        with patch.object(cohere_asr, "_events", side_effect=[cohere_asr.DeviceUnavailable(), events]) as mock:
            result = cohere_asr.transcribe(self.file, "auto", None, False, lambda *_: None)
            self.assertEqual([c.args[0]["device"] for c in mock.call_args_list], ["vulkan", "cpu"])
            self.assertEqual(result[2], "CPU")
            self.assertTrue(result[3])
        with patch.object(cohere_asr, "_events", side_effect=cohere_asr.DeviceUnavailable()) as mock:
            with self.assertRaises(cohere_asr.DeviceUnavailable):
                cohere_asr.transcribe(self.file, "vulkan", None, True, lambda *_: None)
            mock.assert_called_once()

    def test_no_missing_or_duplicated_pcm_at_cut(self):
        pcm = b"\0" * (11 * 16000 * 4)
        with patch.object(cohere_worker, "WINDOW", 10):
            parts = list(cohere_worker.chunks(io.BytesIO(pcm)))
        self.assertEqual(b"".join(buf for _, buf in parts), pcm)
        self.assertEqual(parts[1][0], len(parts[0][1]) / 64000)

    def test_setup_reuses_resources(self):
        with patch.object(cohere_setup, "status", return_value=dict(supported=True, runtime=True, model=True)), \
             patch.object(cohere_setup, "ROOT", self.root), patch.object(cohere_setup, "model_path", return_value=self.file), \
             patch.object(cohere_setup, "download") as download:
            cohere_setup.install()
            download.assert_not_called()

    def test_api_requires_install_consent_and_strips_credentials(self):
        client = TestClient(create_app(), base_url="http://127.0.0.1:8791")
        client.get("/")
        client.headers["X-Studio-Token"] = client.cookies["studio_session_8791"]
        with patch.object(cohere_setup, "install") as installer:
            self.assertEqual(client.post("/api/asr/cohere/install", json={}).status_code, 400)
            installer.assert_not_called()
        job = MagicMock()
        job.to_dict.return_value = {"id": "fixture"}
        with patch("lecture_video_to_pdf.api.manager.create", return_value=job) as create:
            result = client.post("/api/jobs", json={
                "video_path": str(self.file), "task": "transcription",
                "asr": {"engine": "cohere", "api_key": "temporary", "endpoint_base_url": "https://example.org"},
            })
            self.assertEqual(result.status_code, 200)
            opts = create.call_args.args[2].asr
            self.assertEqual((opts.engine, opts.api_key, opts.endpoint_base_url), ("cohere", "", ""))

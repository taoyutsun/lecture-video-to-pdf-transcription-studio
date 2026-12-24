# Lecture Video to PDF & Transcription Studio

Traditional Chinese: [README.md](README.md)

**Lecture Video to PDF & Transcription Studio** is a local Web utility for extracting clean slide PDFs from lecture videos, online courses, study group recordings, and presentation videos. It also provides standalone transcription for common video and audio files.

PDF extraction does not require ASR. Transcription can use local Faster Whisper, local Cohere Transcribe 2 or a cloud API.

## Features

- Detect slide changes from videos and export `result.pdf`
- Keep slide images, thumbnails, and `metadata.json`
- Review thumbnails, remove false positives, reorder slides, and rebuild the PDF
- Crop a lecture area with `x,y,w,h` when the video contains a speaker camera or extra UI
- Standalone transcription for videos and audio files
- Optional ASR engines:
  - Local Faster Whisper and Cohere Transcribe 2 (Windows x64)
  - OpenAI-compatible ASR endpoint
  - Compatible with QwenASR, faster-whisper server, speaches, whisper.cpp server, Groq Whisper API, and similar services
- Cloud ASR can extract and chunk audio automatically for long media that exceeds a provider's single-upload limit

## Install And Run

### From Source

```powershell
git clone https://github.com/taoyutsun/lecture-video-to-pdf-transcription-studio.git
cd lecture-video-to-pdf-transcription-studio
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m lecture_video_to_pdf run
```

By default, open `http://127.0.0.1:8787/`. If that port is already in use, choose another port:

```powershell
.\.venv\Scripts\python.exe -m lecture_video_to_pdf run --port 8788
```

### From Release

The release provides two Windows portable archives:

- [`LectureVideo2PDF-v0.5.0-windows-x64.zip`](https://github.com/taoyutsun/lecture-video-to-pdf-transcription-studio/releases/download/v0.5.0/LectureVideo2PDF-v0.5.0-windows-x64.zip) The standard build supports PDF, cloud transcription, Faster Whisper on CPU and Cohere Transcribe 2 on Vulkan GPU or CPU.
- [`LectureVideo2PDF-v0.5.0-windows-x64-cuda.zip`](https://github.com/taoyutsun/lecture-video-to-pdf-transcription-studio/releases/download/v0.5.0/LectureVideo2PDF-v0.5.0-windows-x64-cuda.zip) The CUDA build adds CUDA 12 libraries for Faster Whisper on NVIDIA GPUs.

Download and extract the archive, open the extracted `LectureVideo2PDF` folder, then double-click `LectureVideo2PDF.exe` to start the Web UI.

To start from PowerShell, or to choose a port, run:

```powershell
.\LectureVideo2PDF.exe run
```

If `8787` is already in use:

```powershell
.\LectureVideo2PDF.exe run --port 8788
```

For large videos, pasting a local file path is recommended. File picker and drag-and-drop upload the media into the local `uploads/` folder before processing.

## Web UI Modes

### Video To Slide PDF

Use this mode to extract lecture slides from a video.

- `PDF only`: exports slide PDF, images, and metadata
- `PDF + transcription`: also exports `transcript.txt`, `transcript.srt`, and `slide_map.md`

### Transcription

Use this mode when you only need captions or a transcript. It accepts common video and audio files:

- Video: `.mp4`, `.mkv`, `.avi`, `.mov`, `.wmv`, `.webm`, `.m4v`
- Audio: `.mp3`, `.wav`, `.m4a`, `.aac`, `.flac`, `.ogg`, `.opus`, `.wma`

ASR-only output:

```text
output/
  media_name_YYYYMMDD_HHMMSS/
    transcript.txt
    transcript.srt
    transcription_manifest.json  # cloud chunked transcription only
    metadata.json
```

## CLI

Start the Web UI:

```powershell
lecture-video-to-pdf run
lecture-video-studio run
```

These two console scripts are aliases; use either one. When installed from source, `pip install -e .` creates them in the current Python environment's `Scripts` directory, so they do not appear as files in the project root. In the portable release, use `LectureVideo2PDF.exe run`.

Convert a lecture video to slide PDF:

```powershell
lecture-video-to-pdf convert "D:\Videos\lecture.mp4" --out output --mode balanced --crop auto --asr none
```

Create PDF + transcription:

```powershell
lecture-video-to-pdf convert "D:\Videos\lecture.mp4" --out output --asr openai-compatible --endpoint-base-url http://127.0.0.1:11435 --response-format srt
```

Transcribe only:

```powershell
lecture-video-to-pdf transcribe "D:\Audio\lecture.mp3" --out output --asr faster-whisper --asr-model base --response-format srt
lecture-video-studio transcribe "D:\Videos\lecture.mp4" --asr openai-compatible --endpoint-base-url https://api.groq.com/openai/v1 --asr-model whisper-large-v3-turbo --endpoint-upload-strategy auto
```

## Cohere Transcribe 2 (Windows x64)

Select **Cohere Transcribe 2** for transcription or PDF with transcription. The install button downloads only missing resources, verifies their SHA-256 and stores them under `%LOCALAPPDATA%\LectureVideo2PDF\cohere`. These include the [Q8 model](https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf) (~2.35 GB) and [transcribe.cpp 0.6.0](https://github.com/handy-computer/transcribe.cpp/releases/tag/v0.6.0) (~18 MB). Matching Hugging Face and Agent Audio Workflow caches can supply the model. Inference runs offline without API credentials.

Auto tries a discrete Vulkan GPU first and falls back to CPU on load failure. Explicit Vulkan mode reports a failure instead. Results show the actual device. Choose TXT for plain text or TXT + SRT for timed subtitles and, in PDF mode, a slide map. Incomplete alignment produces a warning and TXT only.

```powershell
lecture-video-studio transcribe "D:\Audio\lecture.mp3" --asr cohere --device auto --language zh-TW --response-format srt
```

## faster-whisper

Video-to-PDF extraction does not require ASR. The Windows portable standard build bundles the CPU runtime dependencies for `faster-whisper`; the CUDA GPU build also bundles NVIDIA CUDA 12 runtime. Model files are still downloaded lazily by `faster-whisper` on first transcription and are not bundled in the release.

When running from source/dev mode, select **faster-whisper** in the Web UI and either allow automatic ASR dependency installation before conversion or click the install button. The installer uses the same Python environment that is running this tool.

Manual install:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-asr.txt
```

Common models:

- `tiny`, `base`, `small`, `medium`
- `large-v2`, `large-v3`
- `turbo`
- `distil-large-v3`

When the device is set to `auto`, the tool prefers a usable GPU. If `cuda` is selected, or `auto` chooses GPU, the tool first tries to add available CUDA 12 DLL directories before loading `faster-whisper`. It falls back to CPU/int8 only after GPU loading actually fails, and reports the reason in the result warning.

If the computer has an NVIDIA GPU but the standard portable build cannot load CUDA 12 runtime, use `LectureVideo2PDF-v0.5.0-windows-x64-cuda.zip`. In source/dev mode, the Web UI shows a **CUDA GPU acceleration dependencies** block under **faster-whisper** settings. Users can explicitly allow installation, and the tool will install GPU runtime dependencies in the background before conversion. These packages are large, so the tool never installs them without confirmation. Portable releases do not install CUDA runtime Python packages at runtime; to rebuild a GPU portable package yourself, install the dependencies in source/dev mode and run `.\scripts\build_portable.ps1 -IncludeCudaRuntime -DistPath dist-gpu`. Builds do not overwrite existing output; choose a fresh `-DistPath` when rebuilding.

Manual CUDA runtime install:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-asr-cuda.txt
```

The generated `transcript.srt` is formatted for video players with short subtitle cues, defaulting to at most two lines per cue. The complete transcript remains available in `transcript.txt`.

The language selector includes `Auto detect (Traditional Chinese for Chinese)`, `Traditional Chinese`, and `Simplified Chinese`. In auto mode, if ASR detects Chinese or the returned text looks Chinese, the tool prefers Traditional Chinese output. Select `Simplified Chinese` explicitly when simplified output is desired.

## OpenAI-compatible Endpoint

For OpenAI-compatible ASR endpoints, configure `base_url`, `api_key/token`, `model`, language, `response_format`, upload strategy, maximum chunk size, and chunk duration in the Web UI.

### Provider Profiles and Models

Provider profiles are available in both source/dev and portable editions from v0.3.0.

1. Select Groq, OpenAI, Gemini, local QwenASR, or a new custom endpoint. Built-in providers populate the URL automatically.
2. Enter the API key and test the connection to refresh transcription models. Chat/TTS models are excluded. Custom endpoints also support manually entered model IDs.
3. To remember the key, check the Windows Credential Manager option and click Save settings. Without that checkbox, only non-secret preferences are saved; the key stays temporary.
4. Subsequent launches restore provider, model, language, format and chunk settings. Saved keys are not returned to the browser. Leave the key field empty to use the saved credential, or remove it with the dedicated button.

| Provider / model | Transcript and subtitles |
| --- | --- |
| Groq: `whisper-large-v3-turbo`, `whisper-large-v3` | TXT and timestamped SRT |
| OpenAI: `gpt-transcribe` (default for new profiles) | TXT only; no SRT or slide-time mapping |
| OpenAI: `whisper-1`, `gpt-4o-transcribe-diarize` | TXT and timestamped SRT; OpenAI schedules shutdown for **2027-02-26** |
| OpenAI: `gpt-4o-transcribe`, `gpt-4o-mini-transcribe` | TXT only; same scheduled shutdown |
| Gemini: `gemini-transcribe-1` (default for new profiles), `gemini-3.5-transcribe` (legacy / compatibility) | TXT or SRT built from Google's native word offsets. Existing profiles retain their selected model. No Cloud Speech-to-Text / Chirp 3 required. |

Google's new model supports word timings for up to 8 hours. Lecture Studio uses synchronous calls capped at 60 minutes per request for the new model, and 30 minutes for timed output with the older model. Auto mode splits by size or duration and places subtitles on the original timeline. Use Auto for long files.

Select Gemini and enter your **Gemini Developer API** key. TXT mode does not request word timing. SRT mode uses the Files and Interactions APIs, groups word offsets into subtitle cues, and adds each chunk's offset on the original media timeline. When splitting is needed, Auto mode defaults to 10-minute chunks. Gemini chunks do not overlap; the tool requests non-stored interactions and attempts to delete temporary Google uploads after each request. If timestamped speech is requested and the endpoint returns text but no timecodes, the tool fails instead of making up SRT timings. Google's transcription language list does not explicitly name Taiwanese Traditional Mandarin; existing Chinese conversion settings change the text, not its timing.

The `text` and `json` choices write local TXT, not raw JSON. Use `srt` or `verbose_json` when timecodes are required. Presets do not guarantee account access; connection tests only check the endpoint or model listing and do not upload test audio. Actual transcription is subject to provider permissions, quotas, and charges. Use the correct key for each service. See [Groq Speech-to-Text](https://console.groq.com/docs/speech-to-text), [OpenAI deprecations](https://developers.openai.com/api/docs/deprecations), and [Gemini file transcription](https://ai.google.dev/gemini-api/docs/transcribe).

Local connection tests try `/health` first; cloud providers use common `/models` endpoints. Server-managed endpoints such as QwenASR use `default (configured by endpoint)` rather than implying that the client can switch loaded models. Create a custom profile for a different local port.

For a portable [QwenASRMiniTool](https://github.com/dseditor/QwenASRMiniTool) installation, start its OpenAI-compatible transcription endpoint and enter the endpoint URL in this tool. To let the Web UI show local QwenASR installation status, set `LECTURE_VIDEO_TO_PDF_QWEN_ASR_ROOT` or `QWEN_ASR_HOME` to the QwenASR root directory.

If another local tool provides CUDA runtime DLLs but they are not on the system `PATH`, set `LECTURE_VIDEO_TO_PDF_EXTERNAL_CUDA_DIRS` to the extra DLL directories. Use the operating system path separator for multiple directories.

Groq Speech-to-Text currently supports `json`, `verbose_json`, and `text`. If SRT output is needed, this tool requests `verbose_json` and generates `transcript.srt` locally.

The default upload strategy is `Auto`:

- Cloud endpoints: when the media exceeds the configured size, the tool extracts 16 kHz mono FLAC audio locally and splits it by duration and size.
- Local endpoints (`localhost`, `127.0.0.1`, or `::1`): upload directly by default and let the local service handle the media.
- `Always chunk`: useful for endpoints with a known attachment limit.
- `Direct upload`: useful for local QwenASR or services known to accept large files.

The default limit is 10 minutes and 20 MB per chunk. A short overlap around each boundary reduces clipped words. OpenAI-compatible chunks are submitted sequentially, with retries for temporary network failures, `429`, and common `5xx` responses. Segment timestamps are then converted back to the original media timeline and merged into complete TXT/SRT files. Temporary audio chunks are removed after success. `transcription_manifest.json` retains chunk status and retry counts but never contains the API key.

### Credentials and Privacy

- Non-secret preferences live in `%LOCALAPPDATA%\LectureVideo2PDF\preferences.json`, outside the repository, portable folder and outputs. Custom names and URLs may still disclose internal services; do not publish this file.
- Opt-in saved keys use Windows Credential Manager, scoped to the current Windows user and bound to the profile and endpoint. No plaintext key file, browser localStorage, metadata, chunk manifest or `config.yaml` is written. Re-enter keys when moving to another computer.
- Temporary keys remain in the page, request and job memory; completed jobs release their key. Credential store failures never fall back to plaintext. Non-Windows platforms currently support temporary keys only.
- Changing a custom endpoint cannot reuse its saved key; saving the new URL removes the old credential binding. Cloud endpoints must use HTTPS; HTTP is limited to loopback.
- The Web UI accepts loopback hosts only. API access requires an HttpOnly/SameSite session cookie; mutations also require a token and cross-site origins are rejected. Programmatic clients must GET `/` and retain cookies, GET `/api/meta` for `csrf_token`, then supply `X-Studio-Token` on POST requests.
- Windows credentials prevent accidental plaintext packaging or Git publication, but are not protection against malware running as the same Windows user. Do not share the application user-data directory.

OpenAI text-only models use non-overlapping chunks and concatenate TXT in media order, without generating SRT or `slide_map.md`. Timestamp-capable models retain the existing subtitle merge behavior.

## Output

PDF mode:

```text
output/
  video_name_YYYYMMDD_HHMMSS/
    result.pdf
    metadata.json
    slides/
    thumbs/
    transcript.txt      # PDF + ASR only
    transcript.srt      # PDF + ASR only
    transcription_manifest.json  # cloud chunked ASR only
    slide_map.md        # PDF + ASR only
```

Transcription mode:

```text
output/
  media_name_YYYYMMDD_HHMMSS/
    transcript.txt
    transcript.srt
    metadata.json
```

## References And License

This project is released under the MIT License. When using external models, FFmpeg, ASR endpoints, or cloud APIs, follow their respective licenses and terms.

References:

- LearnOpenCV background subtraction workflow: https://learnopencv.com/video-to-slides-converter-using-background-subtraction/
- PySceneDetect: https://www.scenedetect.com/docs/latest/cli.html
- faster-whisper: https://github.com/SYSTRAN/faster-whisper
- Qwen3-ASR: https://github.com/QwenLM/Qwen3-ASR
- WhisperX: https://github.com/m-bain/whisperX

## Author

- Arthur Tao
- Blog: https://taoyutsun.blogspot.com/
- Facebook: https://facebook.com/arthurtaoyutsun
- Source code: https://github.com/taoyutsun/lecture-video-to-pdf-transcription-studio

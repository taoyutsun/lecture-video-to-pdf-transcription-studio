"""Windows adapter for Handy transcribe.cpp 0.6.0. See upstream include/transcribe.h."""


# Adapted from Arthur Tao's agent-audio-transcription-workflow (MIT).
import ctypes as c
import os
from pathlib import Path
import re

P, C_INT, U, S, B = c.c_void_p, c.c_int, c.c_uint64, c.c_char_p, c.c_bool


class Device(c.Structure):
    _fields_ = [
        ("size", U),
        ("name", S),
        ("desc", S),
        ("kind", S),
        ("id", S),
        ("total", U),
        ("free", U),
        ("type", C_INT),
        ("uuid", S),
    ]


class Load(c.Structure):
    _fields_ = [
        ("size", U),
        ("backend", C_INT),
        ("device", P),
        ("no_mmap", B),
        ("metadata", B),
    ]


class Run(c.Structure):
    _fields_ = [
        ("size", U),
        ("task", C_INT),
        ("timestamps", C_INT),
        ("pnc", C_INT),
        ("itn", C_INT),
        ("diarize", C_INT),
        ("language", S),
        ("target", S),
        ("special", B),
        ("family", P),
        ("drafts", C_INT),
        ("vocab", P),
        ("count", C_INT),
        ("prompt", S),
        ("prefix", S),
        ("style", C_INT),
    ]


class Word(c.Structure):
    _fields_ = [
        ("size", U),
        ("start", c.c_int64),
        ("end", c.c_int64),
        ("seg", C_INT),
        ("first", C_INT),
        ("n", C_INT),
        ("text", S),
    ]


class ASR:
    def __init__(self, model: Path, folder: Path, cpu=False):
        self.directory = os.add_dll_directory(str(folder))
        self.dll = c.CDLL(str(folder / "transcribe.dll"))

        def bind(name, ret, *args):
            f = getattr(self.dll, "transcribe_" + name)
            f.restype, f.argtypes = ret, args
            setattr(self, name, f)

        bind("version", S)
        if self.version() != b"0.6.0":
            raise RuntimeError("ABI version")
        bind("status_string", S, C_INT)
        bind("init_backends", C_INT, S)
        bind("device_count", C_INT)
        bind("device_get", P, C_INT)
        bind("device_get_info", C_INT, P, P)
        bind("open", C_INT, S, P, P, P)
        bind("get_model", P, P)
        bind("model_backend", S, P)
        bind("model_supports", B, P, C_INT)
        bind("run", C_INT, P, P, C_INT, P)
        bind("was_truncated", B, P)
        bind("returned_timestamp_kind", C_INT, P)
        bind("full_text", S, P)
        bind("n_words", C_INT, P)
        bind("get_word", C_INT, P, C_INT, P)
        bind("close", None, P)
        for name in ["device_info", "model_load_params", "run_params", "word"]:
            bind(name + "_init", None, P)
        self.check(self.init_backends(str(folder).encode()))
        load = self.init(Load, self.model_load_params_init)
        load.backend = 1 if cpu else 3
        if not cpu:
            choices = []
            for i in range(self.device_count()):
                dev = self.device_get(i)
                info = self.init(Device, self.device_info_init)
                self.check(self.device_get_info(dev, c.byref(info)))
                if info.kind and info.kind.lower() == b"vulkan" and info.type == 1:
                    choices.append((info.free, info.total, i, dev, info.desc.decode()))
            if not choices:
                raise RuntimeError("No discrete Vulkan GPU")
            _, _, _, load.device, self.device_name = max(choices)
        self.s = P()
        self.check(self.open(str(model).encode(), c.byref(load), None, c.byref(self.s)))
        m = self.get_model(self.s)
        self.backend = self.model_backend(m).decode()
        if not cpu and "vulkan" not in self.backend.lower():
            self.finish()
            raise RuntimeError("Vulkan device could not be activated")

    def init(self, typ, fn):
        buf = c.create_string_buffer(512)
        fn(buf)
        obj = typ.from_buffer(buf)
        if obj.size != c.sizeof(typ):
            raise ValueError((typ.__name__, obj.size, c.sizeof(typ)))
        return obj

    def check(self, code):
        if code:
            raise RuntimeError(self.status_string(code).decode())

    def decode(self, pcm, lang="auto", timed=True, clean=False):
        p = self.init(Run, self.run_params_init)
        if clean:
            p.style = 2
        p.timestamps = 3 if timed else 0
        if lang != "auto":
            p.language = lang.encode()
        self.check(self.run(self.s, pcm, len(pcm) // 4, c.byref(p)))
        if self.was_truncated(self.s):
            raise RuntimeError("truncated")
        txt = self.full_text(self.s).decode()
        words = []
        if timed:
            if self.returned_timestamp_kind(self.s) < 3 and txt.strip():
                raise RuntimeError("no timestamps")
            w = self.init(Word, self.word_init)
            for i in range(self.n_words(self.s)):
                self.check(self.get_word(self.s, i, c.byref(w)))
                words.append([w.start, w.end, w.text.decode()])
        return txt, words

    def finish(self):
        if self.s:
            self.close(self.s)
            self.s = None


def align(text, words):
    """Use the full transcript, with actual word starts as cue anchors."""
    if not text.strip():
        return []
    if not words:
        raise ValueError("No word timestamps")
    tokens = []
    pos = 0
    for start, end, token in words:
        if not token.strip():
            continue
        j = text.find(token, pos)
        if (
            j < 0
            or start < 0
            or end - start > 9000
            or start >= end
            or (tokens and start < tokens[-1][1])
        ):
            raise ValueError("Unmatched timed word")
        tokens.append((start, end, j, j + len(token)))
        pos = j + len(token)
    if not tokens:
        raise ValueError("Empty timestamps")

    def clean(s):
        return re.sub(r"[\W_]", "", s).casefold()

    total = len(clean(text))
    covered = sum(len(clean(text[i:j])) for _, _, i, j in tokens)
    if covered < 0.85 * total:
        raise ValueError("Insufficient timestamps")
    for i, (_, _, a, b) in enumerate(tokens):
        gap = text[tokens[i - 1][3] if i else 0 : a]
        if len(clean(gap)) > 12:
            raise ValueError("Long unaligned passage")
    if len(clean(text[tokens[-1][3] :])) > 12:
        raise ValueError("Long unaligned tail")
    cues = []
    lo = 0
    first = 0
    for i in range(1, len(tokens)):
        t, _, j, _ = tokens[i]
        _, last, _, prev = tokens[i - 1]
        duration = last - tokens[first][0]
        gap = text[prev:j]
        sep = re.match(r"^[\s。！？；：，、.?!,:;」』”）]*", gap)[0]
        split = prev + len(sep)
        if (
            (duration >= 1200 and sep.strip())
            or duration >= 4800
            or split - lo > 27
            or t - last >= 750
        ):
            cues.append([tokens[first][0] / 1000, last / 1000, text[lo:split].strip()])
            first, lo = i, split
    cues.append([tokens[first][0] / 1000, tokens[-1][1] / 1000, text[lo:].strip()])
    if (
        len(cues) > 1
        and cues[-1][1] - cues[-1][0] < 0.65
        and cues[-1][0] - cues[-2][1] < 0.6
    ):
        a, b = cues[-2:]
        cues[-2:] = [[a[0], b[1], a[2] + " " + b[2]]]
    if re.sub(r"\s", "", "".join(c[2] for c in cues)) != re.sub(r"\s", "", text):
        raise ValueError("Transcript mismatch")
    return cues

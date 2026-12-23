from contextlib import ExitStack
from pathlib import Path
from threading import Lock

import av
import numpy as np
from huggingface_hub import hf_hub_download

from modules.utils.paths import LIVE_TRANSCRIPTION_MODELS_DIR
from modules.whisper.cohere_inference import _select_backend, _subtitles, _timed_words
from modules.whisper.data_classes import Segment


NEMOTRON = "Nemotron 3.5 ASR Streaming 0.6B"
LIVE_MODELS = {
    NEMOTRON: "nemotron-3.5-asr-streaming-0.6b",
    "Moonshine Streaming Medium": "moonshine-streaming-medium",
    "Moonshine Streaming Small": "moonshine-streaming-small",
    "Moonshine Streaming Tiny": "moonshine-streaming-tiny",
}
# Nemotron uses locale codes, including separate regional variants.
NEMOTRON_LANGUAGES = [
    ("Arabic", "ar-AR"), ("Bulgarian", "bg-BG"), ("Chinese (Mandarin)", "zh-CN"),
    ("Croatian", "hr-HR"), ("Czech", "cs-CZ"), ("Danish", "da-DK"), ("Dutch", "nl-NL"),
    ("English (UK)", "en-GB"), ("English (US)", "en-US"), ("Estonian", "et-EE"),
    ("Finnish", "fi-FI"), ("French (Canada)", "fr-CA"), ("French (France)", "fr-FR"),
    ("German", "de-DE"), ("Hindi", "hi-IN"), ("Hungarian", "hu-HU"), ("Italian", "it-IT"),
    ("Japanese", "ja-JP"), ("Korean", "ko-KR"), ("Norwegian (Bokmål)", "nb-NO"),
    ("Polish", "pl-PL"), ("Portuguese (Brazil)", "pt-BR"), ("Portuguese (Portugal)", "pt-PT"),
    ("Romanian", "ro-RO"), ("Russian", "ru-RU"), ("Slovak", "sk-SK"), ("Spanish (Spain)", "es-ES"),
    ("Spanish (US)", "es-US"), ("Swedish", "sv-SE"), ("Turkish", "tr-TR"),
    ("Ukrainian", "uk-UA"), ("Vietnamese", "vi-VN"),
]
_download_locks = {name: Lock() for name in LIVE_MODELS}
SAMPLE_RATE = 16000


def live_model_path(model_name: str) -> str:
    name = LIVE_MODELS[model_name]
    filename = f"{name}-Q8_0.gguf"
    path = Path(LIVE_TRANSCRIPTION_MODELS_DIR) / filename
    with _download_locks[model_name]:
        if path.is_file():
            return str(path)
        return hf_hub_download(f"handy-computer/{name}-gguf", filename, local_dir=LIVE_TRANSCRIPTION_MODELS_DIR)


def _nemotron_segments(result, duration):
    # Streaming Nemotron supplies token timings without word or segment rows.
    # Join subwords before applying the same caption rules used for Cohere.
    words = []
    space_delimited = " " in result.text.strip()
    for piece in _timed_words(result.text, result.tokens):
        if words and space_delimited and not piece.word[0].isspace():
            words[-1].word += piece.word
            words[-1].end = piece.end
        else:
            words.append(piece)
    if words:
        return list(_subtitles(words))
    return [Segment(text=result.text.strip(), start=0, end=duration)] if result.text.strip() else []


class LiveRecording:
    """One browser recording owns its model, decoder and continuous audio resampler."""

    def __init__(self, model_name: str, language: str, lookahead_ms: int):
        self.model_name = model_name
        self.language = language
        self.lookahead_ms = lookahead_ms
        self.lock = Lock()
        self.model = self.session = self.stream = None
        self.resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        self.segments = []
        self.samples = 0
        self.limit = 0
        self.closed = False
        self.last_chunk = None

    def _start_stream(self):
        import transcribe_cpp as tc

        if self.model is None:
            self.model = tc.Model(live_model_path(self.model_name), backend=_select_backend(tc))
            self.limit = self.model.capabilities.max_audio_ms * SAMPLE_RATE // 1000
            self.session = self.model.session()

        options = {}
        if self.model_name == NEMOTRON:
            options = dict(language=self.language, timestamps="token",
                           family=tc.ParakeetStreamOptions(att_context_right=self.lookahead_ms // 80))
        self.stream = self.session.stream(**options)
        self.samples = 0

    def _finish_stream(self):
        if self.stream is None:
            return
        self.stream.finalize()
        result = self.stream.snapshot()
        if self.model_name == NEMOTRON:
            self.segments.extend(_nemotron_segments(result, self.samples / SAMPLE_RATE))
        elif result.text.strip():
            self.segments.append(Segment(text=result.text.strip()))
        self.stream.reset()
        self.stream = None

    def _feed(self, pcm):
        while pcm.size:
            if self.stream is None:
                self._start_stream()
            # Moonshine ignores audio beyond its 81.92 second window. Prefer
            # a quiet boundary and split exactly at the limit for nonstop speech.
            size = min(pcm.size, self.limit - self.samples) if self.limit else pcm.size
            part, pcm = pcm[:size], pcm[size:]
            self.stream.feed(part)
            self.samples += size
            if self.limit and (self.samples >= self.limit or
                               (self.samples >= 15 * SAMPLE_RATE and np.max(np.abs(part)) < 0.01)):
                self._finish_stream()

    def feed(self, audio, chunk_id=None):
        with self.lock:
            if self.closed or audio is None or (chunk_id is not None and chunk_id == self.last_chunk):
                return None
            self.last_chunk = chunk_id
            rate, samples = audio
            if not samples.size:
                return None
            try:
                pcm = samples.astype(np.float32)
                if np.issubdtype(samples.dtype, np.integer):
                    pcm /= -np.iinfo(samples.dtype).min
                if pcm.ndim == 2:
                    pcm = pcm.mean(axis=1)
                frame = av.AudioFrame.from_ndarray(pcm[None, :], format="flt", layout="mono")
                frame.sample_rate = rate
                for output in self.resampler.resample(frame):
                    self._feed(output.to_ndarray()[0])
                lines = [segment.text for segment in self.segments]
                if self.stream is not None:
                    lines.append(self.stream.text().display)
                return "\n".join(lines)
            except Exception:
                self._close()
                raise

    def finish(self) -> list[Segment]:
        with self.lock:
            if not self.closed:
                try:
                    for output in self.resampler.resample(None):
                        self._feed(output.to_ndarray()[0])
                    self._finish_stream()
                finally:
                    self._close()
            return self.segments

    def close(self):
        with self.lock:
            self._close()

    def _close(self):
        self.closed = True
        # Release in reverse order, including when an earlier cleanup fails.
        with ExitStack() as cleanup:
            if self.model is not None:
                cleanup.callback(self.model.close)
            if self.session is not None:
                cleanup.callback(self.session.close)
            if self.stream is not None:
                cleanup.callback(self.stream.reset)
            self.stream = self.session = self.model = None

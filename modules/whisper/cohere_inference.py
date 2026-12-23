from pathlib import Path
from threading import Lock

import numpy as np
from faster_whisper.audio import decode_audio
from huggingface_hub import hf_hub_download
from whisper.tokenizer import LANGUAGES

from modules.utils.paths import COHERE_MODELS_DIR
from modules.whisper.data_classes import Segment, Word


COHERE_MODELS = {
    label + suffix: (f"handy-computer/{name}-gguf", f"{name}-{precision}.gguf")
    for label, name in (
        ("Cohere Transcribe 2", "cohere-transcribe-2.0"),
        ("Cohere Transcribe 2 Nano", "cohere-transcribe-2.0-nano"),
    )
    for suffix, precision in (("", "BF16"), (" (Q8)", "Q8_0"), (" (Q4)", "Q4_K_M"))
}
COHERE_LANGUAGES = sorted(
    LANGUAGES[code] for code in ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")
)
_download_locks = {name: Lock() for name in COHERE_MODELS}


def cohere_model_path(model_name: str) -> str:
    repo_id, filename = COHERE_MODELS[model_name]
    path = Path(COHERE_MODELS_DIR) / filename
    # Transcription can start while the dropdown's download is still in progress.
    with _download_locks[model_name]:
        if path.is_file():
            return str(path)
        return hf_hub_download(repo_id=repo_id, filename=filename, local_dir=COHERE_MODELS_DIR)


def _timed_words(text, timings) -> list[Word]:
    # Subtitle writers join words directly. Keep the transcript's spacing and punctuation.
    words = []
    cursor = 0
    for timing in timings:
        token = timing.text.strip()
        if not token:
            continue
        index = text.find(token, cursor)
        if index < 0:
            return []
        if words:
            punctuation = text[cursor:index].rstrip()
            words[-1].word += punctuation
            cursor += len(punctuation)
        end = index + len(token)
        words.append(Word(word=text[cursor:end], start=timing.t0_ms / 1000, end=timing.t1_ms / 1000))
        cursor = end
    if words:
        words[-1].word += text[cursor:]
    return words


def _subtitles(words: list[Word]):
    # Native segments can span 35 seconds. Break them at sentences, pauses or a length limit.
    line = []
    text = ""
    for word in words:
        if line and (
            text.endswith((".", "!", "?", "。", "！", "？", "؟"))
            or word.start - line[-1].end >= 0.8
            or word.end - line[0].start > 6
            or len(text) + len(word.word) > 84
        ):
            yield Segment(text=text.strip(), start=line[0].start, end=line[-1].end, words=line)
            line = []
            text = ""
        line.append(word)
        text += word.word
    if line:
        yield Segment(text=text.strip(), start=line[0].start, end=line[-1].end, words=line)


def _segments(result, duration: float) -> list[Segment]:
    segments = []
    for piece in result.segments:
        if not piece.text.strip():
            continue
        timings = result.words[piece.first_word:piece.first_word + piece.n_words]
        words = _timed_words(piece.text, timings)
        if words:
            segments.extend(_subtitles(words))
        else:
            # Alignment can fail for an individual piece. Preserve its text and coarse times.
            segments.append(Segment(text=piece.text.strip(), start=piece.t0_ms / 1000, end=piece.t1_ms / 1000))
    if not segments and result.text.strip():
        words = _timed_words(result.text, result.words)
        segments = list(_subtitles(words)) or [Segment(text=result.text.strip(), start=0, end=duration)]
    return segments


def _select_backend(runtime) -> str:
    if not runtime.backend_available("cuda"):
        return "auto"
    if runtime.native_provider() == "transcribe-cpp-native-cu12":
        # The CUDA 12 wheel can enumerate GPUs older than its compiled kernels.
        import torch

        if torch.version.cuda and torch.cuda.is_available() and torch.cuda.get_device_capability(0) < (7, 5):
            return "vulkan" if runtime.backend_available("vulkan") else "cpu"
    return "cuda"


class CohereInference:
    def __init__(self, model_name: str):
        import transcribe_cpp

        self.model = transcribe_cpp.Model(cohere_model_path(model_name), backend=_select_backend(transcribe_cpp))

    def transcribe(self, audio, language: str | None) -> list[Segment]:
        if not isinstance(audio, np.ndarray):
            audio = decode_audio(audio, sampling_rate=16000)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        pcm = np.ascontiguousarray(audio, dtype=np.float32)
        if pcm.size < 320:
            return []
        with self.model.session() as session:
            result = session.run(pcm, language=language, timestamps="word")
        return _segments(result, len(pcm) / 16000)

    def close(self):
        self.model.close()

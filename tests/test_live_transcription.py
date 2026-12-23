import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from modules.utils.subtitle_manager import generate_file
from modules.whisper import live_transcription as live


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    """Exercise the real audio and recording lifecycle without fetching weights."""
    monkeypatch.setattr(live, "LIVE_TRANSCRIPTION_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(live, "hf_hub_download", Mock(return_value="local.gguf"))
    tc = Mock()
    tc.backend_available.return_value = False
    monkeypatch.setitem(sys.modules, "transcribe_cpp", tc)
    model = tc.Model.return_value
    model.capabilities.max_audio_ms = 0
    stream = model.session.return_value.stream.return_value
    stream.text.return_value.display = "Work in progress"
    stream.snapshot.return_value = SimpleNamespace(text="Final text.", tokens=[])
    return tc


@pytest.mark.parametrize("name", live.LIVE_MODELS)
def test_live_model_path(runtime, tmp_path, name):
    slug = live.LIVE_MODELS[name]
    filename = f"{slug}-Q8_0.gguf"
    assert live.live_model_path(name) == "local.gguf"
    live.hf_hub_download.assert_called_once_with(f"handy-computer/{slug}-gguf", filename, local_dir=str(tmp_path))
    (tmp_path / filename).touch()
    assert live.live_model_path(name) == str(tmp_path / filename)
    live.hf_hub_download.assert_called_once()


def test_stream_resamples_and_flushes_once(runtime):
    recording = live.LiveRecording(live.NEMOTRON, "fr-CA", 240)
    audio = np.tile(np.array([16384, 0], dtype=np.int16), (4800, 1))
    assert recording.feed((48000, audio), 1) == "Work in progress"
    assert recording.feed((48000, audio), 1) is None
    assert recording.feed((48000, audio), 2) == "Work in progress"
    result = recording.finish()
    assert recording.finish() == result
    assert recording.feed((48000, audio), 3) is None
    assert result[0].text == "Final text."
    assert result[0].end == pytest.approx(0.2)
    runtime.Model.assert_called_once()
    model = runtime.Model.return_value
    session = model.session.return_value
    runtime.ParakeetStreamOptions.assert_called_once_with(att_context_right=3)
    session.stream.assert_called_once_with(language="fr-CA", timestamps="token",
                                           family=runtime.ParakeetStreamOptions.return_value)
    stream = session.stream.return_value
    pcm = np.concatenate([call.args[0] for call in stream.feed.call_args_list])
    assert pcm.shape == (3200,)
    assert pcm.dtype == np.float32
    assert np.mean(pcm) == pytest.approx(0.25, abs=0.001)
    stream.finalize.assert_called_once()
    stream.reset.assert_called_once()
    session.close.assert_called_once()
    model.close.assert_called_once()


def test_moonshine_continues_after_window_limit(runtime):
    model = runtime.Model.return_value
    model.capabilities.max_audio_ms = 1000
    session = model.session.return_value
    stream = session.stream.return_value
    stream.snapshot.side_effect = [SimpleNamespace(text="First."), SimpleNamespace(text="Second.")]
    recording = live.LiveRecording("Moonshine Streaming Tiny", "en", 240)
    audio = np.ones(24000, dtype=np.float32)
    assert recording.feed((16000, audio), 1) == "First.\nWork in progress"
    result = recording.finish()
    assert [s.text for s in result] == ["First.", "Second."]
    assert all(s.start is None and s.end is None for s in result)
    assert [len(call.args[0]) for call in stream.feed.call_args_list] == [16000, 8000]
    assert stream.finalize.call_count == 2
    assert session.stream.call_count == 2
    session.stream.assert_called_with()
    runtime.Model.assert_called_once()


def test_nemotron_token_timing_and_subtitle_export(tmp_path):
    tokens = [SimpleNamespace(text=text, t0_ms=start, t1_ms=start + 80)
              for text, start in [(" Hel", 200), ("lo", 280), (".", 360), (" ", 1280), ("Again", 1280)]]
    result = SimpleNamespace(text="Hello. Again", tokens=tokens)
    segments = live._nemotron_segments(result, 2)
    assert [segment.text for segment in segments] == ["Hello.", "Again"]
    assert segments[0].words[0].word == "Hello."
    srt, _ = generate_file("SRT", str(tmp_path), segments, "Live Transcription", add_timestamp=False)
    assert "00:00:00,200 --> 00:00:00,440\nHello." in srt
    assert "00:00:01,280 --> 00:00:01,360\nAgain" in srt


def test_empty_recording_and_failure_release_resources(runtime):
    recording = live.LiveRecording(live.NEMOTRON, "auto", 240)
    assert recording.finish() == []
    runtime.Model.assert_not_called()
    model = runtime.Model.return_value
    stream = model.session.return_value.stream.return_value
    stream.feed.side_effect = RuntimeError("Failed to decode")
    recording = live.LiveRecording(live.NEMOTRON, "auto", 240)
    with pytest.raises(RuntimeError, match="Failed to decode"):
        recording.feed((16000, np.ones(1600, dtype=np.int16)), 1)
    recording.close()
    model.close.assert_called_once()
    stream.reset.assert_called_once()


def test_disconnect_releases_only_the_active_recording(runtime):
    first, second = Mock(), Mock()
    for model in (first, second):
        model.capabilities.max_audio_ms = 0
        model.session.return_value.stream.return_value.text.return_value.display = "Partial"
    runtime.Model.side_effect = [first, second]
    a = live.LiveRecording(live.NEMOTRON, "auto", 240)
    b = live.LiveRecording(live.NEMOTRON, "en-US", 480)
    audio = (16000, np.ones(3200, dtype=np.float32))
    assert a.feed(audio, 1) == b.feed(audio, 1) == "Partial"
    first.session.return_value.stream.return_value.reset.side_effect = RuntimeError("Reset failed")
    with pytest.raises(RuntimeError, match="Reset failed"):
        a.close()
    first.session.return_value.close.assert_called_once()
    first.close.assert_called_once()
    assert a.feed(audio, 2) is None
    assert b.feed(audio, 2) == "Partial"
    second.close.assert_not_called()
    b.close()
    second.close.assert_called_once()

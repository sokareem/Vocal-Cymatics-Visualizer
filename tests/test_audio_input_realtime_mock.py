import threading
import time

import numpy as np


def test_realtime_audio_input_start_stop_with_mock_inputstream(monkeypatch):
    from modules.audio_input import RealtimeAudioInput

    created = {}

    class DummyStream:
        def __init__(self, **kwargs):
            created["kwargs"] = kwargs
            self.started = False
            self.stopped = False
            self.closed = False

        def start(self):
            self.started = True

        def stop(self):
            self.stopped = True

        def close(self):
            self.closed = True

    # Patch sounddevice.InputStream used by the module.
    import modules.audio_input as audio_input_module

    monkeypatch.setattr(audio_input_module.sd, "InputStream", lambda **kwargs: DummyStream(**kwargs))

    cfg = {"audio": {"sample_rate": 8000, "buffer_size": 128, "channels": 1}}

    def sink(_chunk: np.ndarray, _sr: int):
        return None

    rt = RealtimeAudioInput(config=cfg, callback=sink)
    rt.start()
    assert rt.is_running
    assert hasattr(rt, "stream")
    assert rt.stream.started is True

    rt.stop()
    assert rt.is_running is False
    assert rt.stream.stopped is True
    assert rt.stream.closed is True

    assert created["kwargs"]["samplerate"] == 8000
    assert created["kwargs"]["channels"] == 1
    assert created["kwargs"]["blocksize"] == 128
    assert callable(created["kwargs"]["callback"])


def test_realtime_audio_input_audio_callback_and_processing_invokes_user_callback():
    from modules.audio_input import RealtimeAudioInput

    received = []

    def on_audio(samples: np.ndarray, sample_rate: int):
        received.append((samples, sample_rate))

    cfg = {"audio": {"sample_rate": 8000, "buffer_size": 16, "channels": 2}}
    rt = RealtimeAudioInput(config=cfg, callback=on_audio)
    rt.is_running = True

    # Simulate an audio callback delivering stereo data; the implementation should
    # downmix to mono.
    stereo = np.stack([np.arange(16, dtype=np.float32), np.arange(16, dtype=np.float32)], axis=1)
    rt._audio_callback(stereo, frames=16, time=None, status="ok")

    t = threading.Thread(target=rt._process_audio, daemon=True)
    t.start()
    # Give the worker time to consume one buffer.
    time.sleep(0.05)
    rt.is_running = False
    t.join(timeout=1.0)

    assert len(received) >= 1
    samples0, sr0 = received[0]
    assert sr0 == 8000
    assert samples0.ndim == 1
    assert samples0.shape[0] == 16
    assert np.allclose(samples0, np.arange(16, dtype=np.float32))

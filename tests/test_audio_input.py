import numpy as np

from modules.audio_input import AudioBufferManager, FileAudioLoader
from utils.config import load_config


def test_audio_buffer_manager_wraparound_and_latest():
    sr = 10
    buf = AudioBufferManager(buffer_duration=1.0, sample_rate=sr)  # 10 samples

    buf.add_audio(np.arange(6, dtype=np.float32))
    latest = buf.get_latest(0.5)  # 5 samples
    assert latest.shape[0] == 5
    assert np.allclose(latest, np.array([1, 2, 3, 4, 5], dtype=np.float32))

    # Add enough samples to force wrap
    buf.add_audio(np.arange(10, 16, dtype=np.float32))
    full = buf.get_buffer()
    assert full.shape[0] == 10
    # Should be the last 10 samples of the stream. We appended 0..5 then 10..15,
    # so the last 10 are [2,3,4,5,10..15].
    assert np.allclose(full, np.array([2, 3, 4, 5, 10, 11, 12, 13, 14, 15], dtype=np.float32))


def test_file_audio_loader_info_and_chunks(tmp_path):
    import soundfile as sf

    config = load_config("config.yaml")
    sr = int(config["audio"]["sample_rate"])

    # small wav
    y = (0.1 * np.sin(2 * np.pi * 220.0 * (np.arange(sr, dtype=np.float32) / sr))).astype(np.float32)
    p = tmp_path / "a.wav"
    sf.write(str(p), y, sr)

    loader = FileAudioLoader(config)
    info = loader.get_audio_info(str(p))
    assert info["duration"] > 0

    y2, sr2 = loader.load_audio(str(p), offset=0.0, duration=0.5)
    assert sr2 == sr
    assert y2.size > 0

    chunks = loader.load_audio_chunks(str(p), chunk_duration=0.25)
    assert len(chunks) >= 3

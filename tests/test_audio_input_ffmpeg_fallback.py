import numpy as np


def test_file_audio_loader_ffmpeg_fallback_used_when_librosa_fails(monkeypatch, tmp_path):
    import modules.audio_input as audio_input_module
    from modules.audio_input import FileAudioLoader

    cfg = {"audio": {"sample_rate": 8000, "channels": 1}}
    loader = FileAudioLoader(cfg)

    # Force librosa.load to fail (simulating missing backend for .m4a)
    monkeypatch.setattr(audio_input_module.librosa, "load", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("decode fail")))

    # Mock ffmpeg decoder helper to return known samples
    expected = np.linspace(-1.0, 1.0, 16, dtype=np.float32)

    def fake_decode(filepath, target_sr, mono, offset=0.0, duration=None):
        assert filepath.endswith(".m4a")
        assert target_sr == 8000
        assert mono is True
        assert offset == 0.0
        return expected.copy(), target_sr

    monkeypatch.setattr(audio_input_module, "_decode_audio_with_ffmpeg", fake_decode)

    f = tmp_path / "x.m4a"
    f.write_bytes(b"not really audio")
    y, sr = loader.load_audio(str(f), offset=0.0, duration=1.0)

    assert sr == 8000
    assert y.dtype == np.float32
    assert np.allclose(y, expected)


def test_file_audio_loader_non_ffmpeg_ext_raises_original(monkeypatch, tmp_path):
    import modules.audio_input as audio_input_module
    from modules.audio_input import FileAudioLoader

    cfg = {"audio": {"sample_rate": 8000, "channels": 1}}
    loader = FileAudioLoader(cfg)

    monkeypatch.setattr(audio_input_module.librosa, "load", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("decode fail")))
    f = tmp_path / "x.wav"
    f.write_bytes(b"not really audio")

    try:
        loader.load_audio(str(f))
    except RuntimeError as e:
        assert "Failed to load audio file" in str(e)
        assert "decode fail" in str(e)
    else:
        raise AssertionError("Expected RuntimeError")

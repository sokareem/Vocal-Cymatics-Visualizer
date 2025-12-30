def test_realtime_audio_input_get_device_info(monkeypatch):
    from modules.audio_input import RealtimeAudioInput
    import modules.audio_input as audio_input_module

    cfg = {"audio": {"sample_rate": 8000, "buffer_size": 128, "channels": 1}}

    def sink(_chunk, _sr):
        return None

    def fake_query_devices(kind=None):
        if kind == "input":
            return {"name": "default-in"}
        if kind == "output":
            return {"name": "default-out"}
        return [{"name": "dev0"}, {"name": "dev1"}]

    monkeypatch.setattr(audio_input_module.sd, "query_devices", fake_query_devices)

    rt = RealtimeAudioInput(config=cfg, callback=sink)
    info = rt.get_device_info()
    assert "devices" in info
    assert info["default_input"]["name"] == "default-in"
    assert info["default_output"]["name"] == "default-out"

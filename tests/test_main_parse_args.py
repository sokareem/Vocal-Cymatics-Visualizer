import sys

from main import parse_args


def test_parse_args_smoke(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py", "--file", "x.wav", "--out", "o.html", "--config", "config.yaml"])
    args = parse_args()
    assert args.file == "x.wav"
    assert args.out == "o.html"
    assert args.config == "config.yaml"

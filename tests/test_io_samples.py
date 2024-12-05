"""WAV input/output and the sample manager."""

import hashlib
import wave

import numpy as np
import pytest
from scipy.io import wavfile

from dspbook import samples
from dspbook.core.io import read_wav, write_wav
from dspbook.core.signal import Signal

SR = 48000


@pytest.mark.parametrize("subtype,bits", [("int16", 16), ("int32", 32)])
def test_integer_roundtrip_is_bit_exact(tmp_path, subtype, bits):
    q = np.random.default_rng(0).integers(-2 ** (bits - 1), 2 ** (bits - 1), (1000, 2))
    x = q / 2.0 ** (bits - 1)
    path = tmp_path / "x.wav"
    write_wav(path, Signal(x, SR), subtype)
    back = read_wav(path)
    assert back.sr == SR and np.array_equal(back.samples, x)


def test_unity_pass_is_transparent(tmp_path):
    q = np.arange(-32768, 32768, 7, dtype=np.int16)
    src, dst = tmp_path / "a.wav", tmp_path / "b.wav"
    wavfile.write(src, SR, q)
    write_wav(dst, read_wav(src))
    assert np.array_equal(wavfile.read(dst)[1], q)


def test_float32_and_clipping(tmp_path):
    x = np.array([0.5, -0.25, 1.5, -1.5])
    write_wav(tmp_path / "f.wav", Signal(x, SR), "float32")
    assert np.allclose(read_wav(tmp_path / "f.wav").samples, x)
    write_wav(tmp_path / "i.wav", Signal(x, SR), "int16")
    assert list(wavfile.read(tmp_path / "i.wav")[1]) == [16384, -8192, 32767, -32768]
    with pytest.raises(ValueError):
        write_wav(tmp_path / "z.wav", Signal(x, SR), "int24")


def test_read_8bit(tmp_path):
    wavfile.write(tmp_path / "u8.wav", 8000, np.array([0, 128, 255], dtype=np.uint8))
    assert np.allclose(read_wav(tmp_path / "u8.wav").samples, [-1.0, 0.0, 127 / 128])


def test_read_24bit(tmp_path):
    values = [-2 ** 23, -1, 0, 1, 2 ** 23 - 1]
    raw = b"".join(v.to_bytes(3, "little", signed=True) for v in values)
    with wave.open(str(tmp_path / "s24.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(3)
        w.setframerate(SR)
        w.writeframes(raw)
    x = read_wav(tmp_path / "s24.wav").samples
    assert np.allclose(x, np.array(values) / 2 ** 23)


# --- samples --------------------------------------------------------------

class FakeResponse:
    def __init__(self, data):
        self.data = data

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def make_manifest(monkeypatch, tmp_path, data=b"RIFF fake wav", fail=False, **overrides):
    entry = {"name": "clip", "url": "https://example.org/files/clip.wav?dl=1",
             "license": "CC0-1.0", "source": "test", "sha256": hashlib.sha256(data).hexdigest()}
    entry.update(overrides)
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        if fail:
            raise OSError("connection refused")
        return FakeResponse(data)

    monkeypatch.setattr(samples, "manifest", lambda: [entry])
    monkeypatch.setattr(samples.urllib.request, "urlopen", urlopen)
    return calls


def test_fetch_verifies_and_strips_query(monkeypatch, tmp_path):
    calls = make_manifest(monkeypatch, tmp_path)
    paths = samples.fetch(tmp_path / "out")
    assert [p.name for p in paths] == ["clip.wav"]
    assert samples.fetch(tmp_path / "out") == paths            # existing file re-verified
    assert len(calls) == 1                                     # ...without downloading again


def test_fetch_checksum_mismatch(monkeypatch, tmp_path):
    make_manifest(monkeypatch, tmp_path, sha256="0" * 64)
    with pytest.raises(ValueError, match="checksum"):
        samples.fetch(tmp_path / "out")
    assert not (tmp_path / "out" / "clip.wav").exists()


def test_fetch_detects_corrupted_existing_file(monkeypatch, tmp_path):
    make_manifest(monkeypatch, tmp_path)
    samples.fetch(tmp_path / "out")
    (tmp_path / "out" / "clip.wav").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        samples.fetch(tmp_path / "out")


@pytest.mark.parametrize("name", ["../evil", "a/b", ".hidden", ""])
def test_fetch_rejects_unsafe_names(monkeypatch, tmp_path, name):
    make_manifest(monkeypatch, tmp_path, name=name)
    with pytest.raises(ValueError, match="unsafe"):
        samples.fetch(tmp_path / "out")


def test_fetch_network_error_names_the_sample(monkeypatch, tmp_path):
    make_manifest(monkeypatch, tmp_path, fail=True)
    with pytest.raises(OSError, match="clip.*connection refused"):
        samples.fetch(tmp_path / "out")


def test_demo_kit():
    kit = samples.demo_kit(SR)
    assert {"sine-440", "guitar-strum", "drum-loop-120", "noisy-chord"} <= set(kit)
    for sig in kit.values():
        assert sig.sr == SR and np.max(np.abs(sig.samples)) <= 1.0


def test_drum_loop_has_clean_onsets():
    """2 bars of eighth notes at 120 BPM = 16 hits, 0.25 s apart (no clicks from cut-off sounds)."""
    from dspbook.dsp import onset
    x = samples.demo_kit(SR)["drum-loop-120"].samples
    found = onset.onsets(x, SR)
    assert len(found) == 16
    assert np.allclose(np.diff(found), 0.25, atol=0.01)

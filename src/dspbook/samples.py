"""Example sounds: a generated demo kit and a manifest of free recordings.

Generated sounds need no license and have known properties, so the book
uses them by default. Real recordings are listed in ``samples_manifest.json``
with their URL, SHA-256 and license; add an entry only after checking the
license on the source page yourself.

Manifest entry::

    {
      "name": "violin-a4",
      "url": "https://...",
      "sha256": "…",
      "license": "CC0-1.0",
      "source": "https://freesound.org/s/…",
      "attribution": "Author name (only for CC-BY)"
    }
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.parse
import urllib.request
from importlib.resources import files
from pathlib import Path

import numpy as np

from .core.io import write_wav
from .core.registry import create
from .core.signal import Signal

DEFAULT_DIR = Path("samples")


def manifest() -> list[dict]:
    text = files("dspbook").joinpath("samples_manifest.json").read_text(encoding="utf-8")
    return json.loads(text)["samples"]


SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(dest: Path = DEFAULT_DIR, names: list[str] | None = None) -> list[Path]:
    """Download manifest entries into ``dest`` and verify their SHA-256.

    Files already present are verified too; a mismatch is an error (delete the
    file to download it again).
    """
    dest.mkdir(parents=True, exist_ok=True)
    fetched = []
    for entry in manifest():
        name = entry["name"]
        if names and name not in names:
            continue
        if not SAFE_NAME.match(name):
            raise ValueError(f"unsafe sample name {name!r} in the manifest")
        suffix = Path(urllib.parse.urlparse(entry["url"]).path).suffix or ".wav"
        path = dest / f"{name}{suffix}"
        if path.exists():
            data = path.read_bytes()
        else:
            try:
                with urllib.request.urlopen(entry["url"], timeout=60) as r:
                    data = r.read()
            except OSError as e:
                raise OSError(f"{name}: download from {entry['url']} failed: {e}") from e
        digest = _sha256(data)
        if digest != entry["sha256"]:
            raise ValueError(f"{name}: checksum mismatch ({digest}); "
                             f"expected {entry['sha256']}")
        if not path.exists():
            path.write_bytes(data)
        fetched.append(path)
    return fetched


def _gen(name: str, sr: int, duration: float, **params) -> np.ndarray:
    return create(name, sr, **params).generate(duration).samples


def demo_kit(sr: int = 48000) -> dict[str, Signal]:
    """Synthetic sounds used throughout the book's examples."""
    kit: dict[str, np.ndarray] = {
        "sine-440": _gen("sine", sr, 2.0, freq=440.0, amp=0.5),
        "sine-1k-full-scale": _gen("sine", sr, 1.0, freq=1000.0, amp=0.99),
        "chirp-20-20k": _gen("chirp", sr, 5.0, f0=20.0, f1=20000.0),
        "exp-sweep-20-20k": _gen("exp-sweep", sr, 5.0, f0=20.0, f1=20000.0),
        "white-noise": _gen("white-noise", sr, 3.0, amp=0.1),
        "pink-noise": _gen("pink-noise", sr, 3.0, amp=0.1),
        "impulse": _gen("impulse", sr, 1.0),
        "square-naive-1k": _gen("square-naive", sr, 1.0, freq=1000.0, amp=0.5),
        "saw-polyblep-110": _gen("polyblep", sr, 2.0, freq=110.0, wave="saw"),
        "chord-c-major": _gen("chord", sr, 2.0, notes="C4+E4+G4"),
        "fm-bell": _gen("fm", sr, 3.0, freq=200.0, ratio=1.4, index=8.0,
                        attack=0.002, decay=1.5, sustain=0.0, release=1.0),
        "fm-brass": _gen("fm", sr, 1.5, freq=220.0, ratio=1.0, index=4.0,
                         attack=0.08, decay=0.2, sustain=0.6, release=0.2),
    }
    # Plucked G-major strum, Karplus–Strong, strings 20 ms apart.
    strum = np.zeros(int(3.0 * sr))
    for i, hz in enumerate((98.0, 123.47, 146.83, 196.0, 246.94, 392.0)):
        s = _gen("karplus-strong", sr, 3.0 - 0.02 * i, freq=hz, seed=i)
        strum[int(0.02 * i * sr):][: len(s)] += s
    kit["guitar-strum"] = 0.9 * strum / np.max(np.abs(strum))
    # A simple drum loop at 120 BPM: kick (pitch-dropping sine) + noise hats.
    kit["drum-loop-120"] = _drum_loop(sr, bpm=120.0, bars=2)
    # Sine + noise with a noise-only intro, for the noise-reduction chapter.
    rng = np.random.default_rng(1)
    tone = np.concatenate([np.zeros(sr // 2), _gen("chord", sr, 2.5, notes="A3+E4+A4", amp=0.4)])
    kit["noisy-chord"] = tone + 0.05 * rng.standard_normal(len(tone))
    return {k: Signal(v, sr, {"name": k}) for k, v in kit.items()}


def _fade_out(n: int, m: int) -> np.ndarray:
    """Ones, ending in a half-cosine fade of m samples."""
    w = np.ones(n)
    w[n - m:] = 0.5 * (1 + np.cos(np.pi * np.arange(1, m + 1) / m))
    return w


def _drum_loop(sr: int, bpm: float, bars: int) -> np.ndarray:
    beat = 60.0 / bpm
    n = int(bars * 4 * beat * sr)
    out = np.zeros(n)
    rng = np.random.default_rng(7)
    t = np.arange(int(0.4 * sr)) / sr
    kick = np.sin(2 * np.pi * (50 * t + 60 * 0.03 * (1 - np.exp(-t / 0.03)))) * np.exp(-t / 0.15)
    th = np.arange(int(0.05 * sr)) / sr
    hat = rng.standard_normal(len(th)) * np.exp(-th / 0.01)
    hat = np.diff(hat, prepend=0.0)                      # crude high-pass
    # Fade both sounds out at the end: cutting a decaying sound abruptly clicks,
    # and the click shows up as an extra onset.
    kick *= _fade_out(len(kick), int(0.05 * sr))
    hat *= _fade_out(len(hat), int(0.01 * sr))
    for i in range(bars * 8):                            # eighth notes
        start = int(i * beat / 2 * sr)
        if i % 2 == 0:
            seg = kick[: n - start]
            out[start : start + len(seg)] += seg
        seg = 0.3 * hat[: n - start]
        out[start : start + len(seg)] += seg
    return 0.9 * out / np.max(np.abs(out))


def generate(dest: Path = DEFAULT_DIR, sr: int = 48000) -> list[Path]:
    paths = []
    for name, sig in demo_kit(sr).items():
        path = dest / "generated" / f"{name}.wav"
        write_wav(path, sig, "int16")
        paths.append(path)
    return paths

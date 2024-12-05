"""WAV file input/output.

Integer PCM is scaled by 2^(bits-1) in both directions (see dsp.pcm), so
reading and writing a file without processing is bit-exact.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import wavfile

from ..dsp.pcm import float_to_int, int_to_float
from .signal import Signal

SUBTYPES = {"int16": (np.int16, 16), "int32": (np.int32, 32), "float32": (np.float32, None)}


def read_wav(path: str | Path) -> Signal:
    """Read 8/16/24/32-bit integer or 32/64-bit float WAV as float64."""
    sr, data = wavfile.read(str(path))
    if data.dtype == np.uint8:                     # 8-bit WAV is unsigned
        x = (data.astype(np.float64) - 128.0) / 128.0
    elif np.issubdtype(data.dtype, np.integer):    # 24-bit arrives left-justified in int32
        x = int_to_float(data, 8 * data.dtype.itemsize)
    else:
        x = data.astype(np.float64)
    return Signal(x, sr, {"path": str(path)})


def write_wav(path: str | Path, signal: Signal, subtype: str = "int16") -> None:
    if subtype not in SUBTYPES:
        raise ValueError(f"subtype must be one of {tuple(SUBTYPES)}")
    dtype, bits = SUBTYPES[subtype]
    if bits is None:
        data = signal.samples.astype(dtype)
    else:
        data = float_to_int(signal.samples, bits).astype(dtype)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(path), signal.sr, data)

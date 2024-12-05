"""Building blocks for real-time processing (Chapter 11).

The sound card calls our code every B samples. Everything
that must survive between calls (signal history, filter
state, the current value of a parameter) is kept in
objects, not in local variables of a function.
"""

import queue

import numpy as np

TINY = 1e-30


def flush_denormals(x, tiny=TINY):
    """Zeroes (in place) the values smaller in magnitude
    than `tiny`. Decaying feedback loops (reverb, IIR)
    sink into denormal numbers, on which many processors
    compute tens of times more slowly.
    """
    x[np.abs(x) < tiny] = 0.0
    return x


class RingBuffer:
    """Ring buffer: writing a block and a delayed read.

    Indices are taken modulo the capacity, so a write and
    a read cost O(block length), no matter how long
    the delay is.
    """

    def __init__(self, capacity):
        self.buf = np.zeros(int(capacity))
        self.head = 0                    # next write position

    def write(self, x):
        C = len(self.buf)                # capacity
        idx = (self.head + np.arange(len(x))) % C
        self.buf[idx] = x
        self.head = (self.head + len(x)) % C

    def read(self, delay, n):
        """n samples delayed by `delay` relative to
        the n most recently written samples."""
        if delay + n > len(self.buf):  # validation
            raise ValueError("delay exceeds the buffer")
        start = self.head - n - delay
        idx = (start + np.arange(n)) % len(self.buf)
        return self.buf[idx]


class LinearRamp:
    """Parameter smoothing: instead of a jump (a click,
    "zipper noise") the value moves linearly to the target
    over `ramp_s`, block by block."""

    def __init__(self, value, sr, ramp_s=0.02):
        self.current = self.target = float(value)
        self.steps = max(1, int(round(ramp_s * sr)))
        self.step = 0.0
        self.remaining = 0

    def set(self, target):
        self.target = float(target)
        self.remaining = self.steps
        diff = self.target - self.current
        self.step = diff / self.steps

    def next_block(self, n):
        k = min(n, self.remaining)
        steps = np.arange(1, k + 1)
        ramp = self.current + self.step * steps
        self.remaining -= k
        if k:
            done = self.remaining == 0
            self.current = self.target if done else ramp[-1]
        rest = np.full(n - k, self.current)
        return np.concatenate([ramp, rest])


class ParamQueue:
    """Passing parameter changes from the GUI thread to the
    audio thread. The GUI only puts changes in the queue;
    the audio thread takes them out at the start of a block,
    so parameters do not change while a block is computed.
    """

    def __init__(self):
        self.q = queue.SimpleQueue()   # thread-safe

    def push(self, name, value):
        self.q.put((name, value))

    def drain(self):
        """All pending changes; of several changes to the
        same parameter, the last one is kept."""
        changes = {}
        while True:
            try:
                name, value = self.q.get_nowait()
            except queue.Empty:
                return list(changes.items())
            changes.pop(name, None)
            changes[name] = value

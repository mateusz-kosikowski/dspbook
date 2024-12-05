"""Analyzers (chapters 1, 6, 7, 15, 20)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.lang import tr
from ..core.plugin import Analyzer, Param, Processor
from ..core.registry import register
from ..core.signal import Signal
from ..dsp import loudness, lpc, mel, onset, pitch, spectrum, stft
from ..dsp.resample import resample
from ..dsp.generators import NOTE_NAMES
from ..dsp.windows import get_window

FFT = Param("n_fft", 2048, "FFT size", min=64)
HOP = Param("hop", 512, "hop size", min=1)


def measure_response(proc: Processor, n: int = 8192) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Impulse response and frequency response of any Processor.

    Only meaningful for linear time-invariant processors (filters, linear
    reverbs); for anything else it shows the response to one impulse.
    """
    proc.reset()
    x = np.zeros(n)
    x[0] = 1.0
    h = proc.process(x)
    if h.ndim == 2:                      # multichannel output: first channel
        h = h[:, 0]
    H = np.fft.rfft(h)
    f = np.fft.rfftfreq(n, 1 / proc.sr)
    return h, f, H


@register
class Levels(Analyzer):
    name = "levels"
    summary = "Peak, RMS, crest factor and DC offset"
    chapter = 1

    def analyze(self, signal: Signal) -> dict[str, Any]:
        x = signal.mono().samples
        peak = float(np.max(np.abs(x))) if len(x) else 0.0
        rms = float(np.sqrt(np.mean(x**2))) if len(x) else 0.0
        return {
            "duration_s": signal.duration,
            "sr": signal.sr,
            "channels": signal.channels,
            "peak_dbfs": float(spectrum.to_db(peak)),
            "rms_dbfs": float(spectrum.to_db(rms)),
            "crest_db": float(spectrum.to_db(peak) - spectrum.to_db(rms)),
            "dc_offset": float(np.mean(x)) if len(x) else 0.0,
        }


@register
class Spectrum(Analyzer):
    name = "spectrum"
    summary = "Amplitude spectrum of the whole signal (or of its first max_samples samples)"
    chapter = 6
    params = (
        Param("window", "hann", "window", choices=("hann", "hamming", "blackman", "rectangular")),
        Param("max_samples", 0, "analyze only the first N samples (0 = all)", min=0),
    )

    def analyze(self, signal: Signal) -> dict[str, Any]:
        x = signal.mono().samples
        if self.p.max_samples:
            x = x[: self.p.max_samples]
        f, mag = spectrum.amplitude_spectrum(x, signal.sr, self.p.window)
        k = int(np.argmax(mag[1:])) + 1
        return {"freqs": f, "magnitude": mag, "peak_hz": float(f[k]), "peak_db": float(spectrum.to_db(mag[k]))}

    def plot(self, result, ax) -> None:
        ax.semilogx(result["freqs"][1:], spectrum.to_db(result["magnitude"][1:]))
        ax.set_xlabel(tr("Częstotliwość [Hz]", "Frequency [Hz]"))
        ax.set_ylabel(tr("Amplituda [dB]", "Amplitude [dB]"))


@register
class PSD(Analyzer):
    name = "psd"
    summary = "Power spectral density (Welch)"
    chapter = 6
    params = (Param("n_fft", 2048, "segment length", min=64),)

    def analyze(self, signal: Signal) -> dict[str, Any]:
        f, P = spectrum.welch_psd(signal.mono().samples, signal.sr, self.p.n_fft)
        return {"freqs": f, "psd": P}

    def plot(self, result, ax) -> None:
        ax.semilogx(result["freqs"][1:], spectrum.power_to_db(result["psd"][1:]))
        ax.set_xlabel(tr("Częstotliwość [Hz]", "Frequency [Hz]"))
        ax.set_ylabel(tr("Gęstość mocy [dB/Hz]", "Power density [dB/Hz]"))


@register
class Spectrogram(Analyzer):
    name = "spectrogram"
    summary = "STFT magnitude in dB"
    chapter = 7
    params = (FFT, HOP, Param("window", "hann", "window", choices=("hann", "hamming", "blackman")))

    def analyze(self, signal: Signal) -> dict[str, Any]:
        p = self.p
        S = stft.stft(signal.mono().samples, p.n_fft, p.hop, p.window)
        return {
            "times": stft.frame_times(len(S), p.hop, signal.sr),
            "freqs": np.arange(S.shape[1]) * signal.sr / p.n_fft,
            "db": spectrum.to_db(np.abs(S) / (np.sum(get_window(p.window, p.n_fft)) / 2)),
        }

    def plot(self, result, ax) -> None:
        db = result["db"]
        vmax = float(db.max())
        ax.pcolormesh(result["times"], result["freqs"], db.T, shading="auto",
                      vmin=vmax - 90, vmax=vmax, cmap="gray_r", rasterized=True)
        ax.set_xlabel(tr("Czas [s]", "Time [s]"))
        ax.set_ylabel(tr("Częstotliwość [Hz]", "Frequency [Hz]"))


@register
class MelSpectrogram(Analyzer):
    name = "mel-spectrogram"
    summary = "Power in mel bands (dB)"
    chapter = 20
    params = (Param("n_mels", 64, "number of mel bands", min=4), FFT, HOP)

    def analyze(self, signal: Signal) -> dict[str, Any]:
        p = self.p
        M = mel.mel_spectrogram(signal.mono().samples, signal.sr, p.n_mels, p.n_fft, p.hop)
        return {"times": stft.frame_times(len(M), p.hop, signal.sr), "db": spectrum.power_to_db(M)}

    def plot(self, result, ax) -> None:
        db = result["db"]
        ax.imshow(db.T, origin="lower", aspect="auto", cmap="gray_r",
                  extent=(result["times"][0], result["times"][-1], 0, db.shape[1]),
                  vmin=db.max() - 80, vmax=db.max())
        ax.set_xlabel(tr("Czas [s]", "Time [s]"))
        ax.set_ylabel("Pasmo melowe")


@register
class MFCC(Analyzer):
    name = "mfcc"
    summary = "Mel-frequency cepstral coefficients"
    chapter = 20
    params = (Param("n_mfcc", 13, "coefficients", min=1), Param("n_mels", 40, "mel bands", min=4),
              Param("n_fft", 1024, "FFT size", min=64), Param("hop", 256, "hop size", min=1))

    def analyze(self, signal: Signal) -> dict[str, Any]:
        p = self.p
        C = mel.mfcc(signal.mono().samples, signal.sr, p.n_mfcc, p.n_mels, p.n_fft, p.hop)
        return {"times": stft.frame_times(len(C), p.hop, signal.sr), "mfcc": C, "mean": C.mean(axis=0)}

    def plot(self, result, ax) -> None:
        C = result["mfcc"]
        ax.imshow(C.T, origin="lower", aspect="auto", cmap="gray_r",
                  extent=(result["times"][0], result["times"][-1], 0, C.shape[1]))
        ax.set_xlabel(tr("Czas [s]", "Time [s]"))
        ax.set_ylabel(tr("Współczynnik MFCC", "MFCC coefficient"))


@register
class Chroma(Analyzer):
    name = "chroma"
    summary = "Chromagram: energy per pitch class"
    chapter = 20
    params = (Param("n_fft", 4096, "FFT size", min=256), Param("hop", 1024, "hop size", min=1))

    def analyze(self, signal: Signal) -> dict[str, Any]:
        C = mel.chroma(signal.mono().samples, signal.sr, self.p.n_fft, self.p.hop)
        mean = C.mean(axis=0)
        return {"times": stft.frame_times(len(C), self.p.hop, signal.sr), "chroma": C,
                "dominant": NOTE_NAMES[int(np.argmax(mean))]}

    def plot(self, result, ax) -> None:
        C = result["chroma"]
        ax.imshow(C.T, origin="lower", aspect="auto", cmap="gray_r",
                  extent=(result["times"][0], result["times"][-1], -0.5, 11.5))
        ax.set_yticks(range(12), NOTE_NAMES)
        ax.set_xlabel(tr("Czas [s]", "Time [s]"))


@register
class Pitch(Analyzer):
    name = "pitch"
    summary = "Fundamental-frequency track (YIN)"
    chapter = 20
    params = (
        Param("fmin", 50.0, "lowest f0", "Hz", min=10.0),
        Param("fmax", 1000.0, "highest f0", "Hz", min=20.0),
        Param("frame", 2048, "frame length", min=128),
        Param("hop", 512, "hop size", min=1),
    )

    def analyze(self, signal: Signal) -> dict[str, Any]:
        p = self.p
        t, f0 = pitch.track_pitch(signal.mono().samples, signal.sr, p.frame, p.hop, p.fmin, p.fmax)
        voiced = f0[~np.isnan(f0)]
        return {"times": t, "f0": f0, "median_hz": float(np.median(voiced)) if len(voiced) else float("nan")}

    def plot(self, result, ax) -> None:
        ax.plot(result["times"], result["f0"], ".", ms=2)
        ax.set_xlabel(tr("Czas [s]", "Time [s]"))
        ax.set_ylabel("f0 [Hz]")


@register
class Onsets(Analyzer):
    name = "onsets"
    summary = "Note onsets (spectral flux) and tempo"
    chapter = 20
    params = (Param("delta", 0.1, "peak-picking threshold", min=0.0, max=1.0),
              Param("hop", 256, "hop size", min=1))

    def analyze(self, signal: Signal) -> dict[str, Any]:
        x = signal.mono().samples
        odf = onset.spectral_flux(x, hop=self.p.hop)
        return {
            "odf": odf,
            "odf_times": stft.frame_times(len(odf), self.p.hop, signal.sr),
            "onsets_s": onset.onsets(x, signal.sr, hop=self.p.hop, delta=self.p.delta),
            "tempo_bpm": float(onset.tempo(x, signal.sr, hop=self.p.hop)),
        }

    def plot(self, result, ax) -> None:
        ax.plot(result["odf_times"], result["odf"] / (result["odf"].max() or 1))
        for t in result["onsets_s"]:
            ax.axvline(t, ls="--", lw=0.6, color="k")
        ax.set_xlabel(tr("Czas [s]", "Time [s]"))
        ax.set_ylabel(tr("Strumień widmowy", "Spectral flux"))


@register
class Formants(Analyzer):
    name = "formants"
    summary = "LPC formant estimate of one frame (analysed at ~11 kHz)"
    chapter = 20
    params = (
        Param("at", 0.0, "frame start", "s", min=0.0),
        Param("frame_ms", 30.0, "frame length", "ms", min=5.0, max=1000.0),
        Param("order", 0, "LPC order (0 = 2 + analysis rate in kHz)", min=0, max=100),
    )
    ANALYSIS_SR = 11025      # formants of speech lie below ~5 kHz

    def analyze(self, signal: Signal) -> dict[str, Any]:
        x = signal.mono().samples
        s = int(self.p.at * signal.sr)
        n = int(self.p.frame_ms * signal.sr / 1000)
        if s + n > len(x):
            raise ValueError(f"frame at {self.p.at:g} s + {self.p.frame_ms:g} ms is past the "
                             f"end of the signal ({signal.duration:.3f} s)")
        frame = x[s : s + n]
        sr = signal.sr
        if sr > self.ANALYSIS_SR:
            frame, sr = resample(frame, sr, self.ANALYSIS_SR), self.ANALYSIS_SR
        frame = np.append(frame[0], frame[1:] - 0.97 * frame[:-1])      # pre-emphasis
        order = self.p.order or 2 + sr // 1000
        a, _ = lpc.lpc(frame, order)
        f, bw = lpc.formants(a, sr)
        return {"lpc": a, "analysis_sr": sr, "formants_hz": f, "bandwidths_hz": bw}


@register
class Loudness(Analyzer):
    name = "loudness"
    summary = "Integrated loudness (LUFS, BS.1770 / EBU R 128) and true peak (dBTP)"
    chapter = 15

    def analyze(self, signal: Signal) -> dict[str, Any]:
        x = signal.samples
        momentary = loudness.momentary_loudness(x, signal.sr)
        short = loudness.short_term_loudness(x, signal.sr)
        finite = lambda v: float(np.max(v)) if len(v) and np.isfinite(np.max(v)) else float("-inf")
        return {
            "integrated_lufs": loudness.integrated_loudness(x, signal.sr),
            "momentary_max_lufs": finite(momentary),
            "short_term_max_lufs": finite(short),
            "true_peak_dbtp": loudness.true_peak(x, signal.sr),
            "sample_peak_dbfs": float(spectrum.to_db(np.max(np.abs(x)))) if signal.n else float("-inf"),
            "momentary": momentary,
        }

    def plot(self, result, ax) -> None:
        m = result["momentary"]
        ax.plot(np.arange(len(m)) * 0.1 + 0.4, m)
        ax.axhline(result["integrated_lufs"], ls="--", lw=0.6, color="k")
        ax.set_xlabel(tr("Czas [s]", "Time [s]"))
        ax.set_ylabel(tr("Głośność chwilowa [LUFS]", "Momentary loudness [LUFS]"))

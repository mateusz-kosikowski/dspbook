"""Command-line interface: happy paths and error exits."""

import numpy as np
import pytest

from dspbook.cli import device_arg, main
from dspbook.core.io import read_wav, write_wav
from dspbook.core.signal import Signal

SR = 48000


@pytest.fixture
def tone_wav(tmp_path):
    path = tmp_path / "tone.wav"
    main(["gen", "sine", "-o", str(path), "-d", "0.5", "-p", "freq=1000"])
    return path


def test_end_to_end(tmp_path, tone_wav, capsys):
    main(["run", "biquad", "-i", str(tone_wav), "-o", str(tmp_path / "f.wav"),
          "-p", "kind=lowpass", "-p", "f0=200"])
    main(["chain", "gain:db=-6 | compressor", "-i", str(tone_wav), "-o", str(tmp_path / "c.wav")])
    main(["analyze", "spectrum", "-i", str(tone_wav), "--plot", str(tmp_path / "s.png")])
    main(["analyze", "loudness", "-i", str(tone_wav)])
    main(["response", "butterworth", "-p", "order=2"])
    main(["info", "fdn-reverb"])
    main(["list", "--category", "spatial"])
    main(["bench", "gain", "--seconds", "0.05"])
    main(["gen", "polysynth", "-o", str(tmp_path / "p.wav"), "-d", "1"])
    out = capsys.readouterr().out
    assert "peak_hz: 1000.0" in out and "binaural" in out and "integrated_lufs" in out
    assert (tmp_path / "s.png").exists()
    filtered = read_wav(tmp_path / "f.wav").samples
    assert np.max(np.abs(filtered[1000:SR // 2])) < 0.1


def test_samples_generate(tmp_path, capsys):
    main(["samples", "generate", "--dir", str(tmp_path)])
    assert len(list((tmp_path / "generated").glob("*.wav"))) >= 10
    main(["samples", "list"])
    assert "manifest is empty" in capsys.readouterr().out


def test_plugins_option(tmp_path, tone_wav):
    f = tmp_path / "plug.py"
    f.write_text(
        "from dspbook import Processor, register\n"
        "@register\n"
        "class Silence(Processor):\n"
        "    name = 'test-cli-silence'\n"
        "    def process_block(self, block):\n"
        "        return 0 * block\n"
    )
    out = tmp_path / "s.wav"
    main(["--plugins", str(f), "run", "test-cli-silence", "-i", str(tone_wav), "-o", str(out)])
    assert np.all(read_wav(out).samples == 0)


@pytest.mark.parametrize("argv,message", [
    (["info", "does-not-exist"], "no plugin named 'does-not-exist'"),
    (["response", "sine"], "not a processor"),
    (["run", "sine", "-i", "{tone}", "-o", "{tmp}/x.wav"], "use `analyze` or `gen`"),
    (["run", "gain", "-i", "{tmp}/missing.wav", "-o", "{tmp}/x.wav"], "missing.wav"),
    (["chain", "sine", "-i", "{tone}", "-o", "{tmp}/x.wav"], "cannot be chained"),
    (["analyze", "formants", "-i", "{tone}", "-p", "at=5"], "past the end"),
    (["analyze", "levels", "-i", "{tone}", "--plot", "{tmp}/l.png"], "has no plot"),
    (["list", "--category", "nonsense"], "unknown category"),
    (["run", "biquad", "-i", "{tone}", "-o", "{tmp}/x.wav", "-p", "f0=nan"], "f0"),
    (["run", "biquad", "-i", "{tone}", "-o", "{tmp}/x.wav", "-p", "f0=30000"], "f0"),
    (["run", "gain", "-i", "{tone}", "-o", "{tmp}"], "error"),            # output is a directory
    (["--plugins", "{tmp}/nope.py", "list"], "does not exist"),
])
def test_errors_exit_with_message(argv, message, tmp_path, tone_wav):
    argv = [a.format(tone=tone_wav, tmp=tmp_path) for a in argv]
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert message in str(e.value) and str(e.value).startswith("error:") or message in str(e.value)
    assert '"' not in str(e.value).split(":", 1)[-1][:3]       # no double-quoted KeyError text


@pytest.mark.parametrize("argv", [
    ["response", "biquad", "-n", "0"],
    ["run", "gain", "-i", "x.wav", "-o", "y.wav", "--block", "-1"],
    ["run", "gain", "-i", "x.wav", "-o", "y.wav", "--block", "0"],
    ["gen", "sine", "-o", "y.wav", "-d", "-1"],
    ["gen", "sine", "-o", "y.wav", "-d", "inf"],
    ["bench", "gain", "--seconds", "0"],
])
def test_invalid_numbers_are_rejected_by_argparse(argv, capsys):
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert e.value.code == 2


def test_empty_output_is_an_error(tmp_path):
    src = tmp_path / "empty.wav"
    write_wav(src, Signal(np.zeros(0), SR))
    with pytest.raises(SystemExit, match="empty"):
        main(["run", "gain", "-i", str(src), "-o", str(tmp_path / "o.wav")])


def test_device_arg():
    assert device_arg("3") == 3
    assert device_arg("MacBook Pro Microphone") == "MacBook Pro Microphone"

"""Command line interface: ``dspbook <command> ...``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import samples
from .core.chain import build_chain, run_chain
from .core.io import read_wav, write_wav
from .core.lang import tr
from .core.plugin import Analyzer, Generator, Processor, Transform
from .core.registry import available, get, load_plugin_file


def positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}")
    return value


def positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive number, got {text!r}") from None
    if not np.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive number, got {text!r}")
    return value


def device_arg(text: str) -> int | str:
    """sounddevice takes an index (int) or a name substring (str)."""
    return int(text) if text.strip().isdigit() else text


def _params(pairs: list[str] | None) -> dict[str, str]:
    out = {}
    for kv in pairs or []:
        key, sep, value = kv.partition("=")
        if not sep:
            raise SystemExit(f"parameter must be key=value, got {kv!r}")
        out[key] = value
    return out


def cmd_list(args) -> None:
    current = None
    plugins = available(args.category)
    for cls in plugins:
        if cls.category != current:
            current = cls.category
            print(f"\n[{current}]")
        ch = f"ch.{cls.chapter:>2}" if cls.chapter else "     "
        print(f"  {cls.name:<22} {ch}  {cls.summary}")


def cmd_info(args) -> None:
    cls = get(args.name)
    print(f"{cls.name} ({cls.category}, chapter {cls.chapter})\n{cls.summary}\n")
    for p in cls.params:
        print("  " + p.describe())


def cmd_gen(args) -> None:
    cls = get(args.name)
    if not issubclass(cls, Generator):
        raise SystemExit(f"{args.name} is not a generator")
    sig = cls(args.sr, **_params(args.param)).generate(args.duration)
    write_wav(args.output, sig, args.subtype)
    print(f"wrote {args.output} ({sig.duration:.2f} s, {sig.sr} Hz)")


def cmd_run(args) -> None:
    sig = read_wav(args.input)
    cls = get(args.name)
    if not issubclass(cls, Transform):
        raise SystemExit(f"{args.name} is a {cls.category} plugin; use `analyze` or `gen`")
    plugin = cls(sig.sr, **_params(args.param))
    out = plugin.apply(sig, args.block) if isinstance(plugin, Processor) else plugin.apply(sig)
    if out.n == 0:
        raise ValueError("the output is empty; nothing written")
    _report_clip(out.samples)
    write_wav(args.output, out, args.subtype)
    print(f"wrote {args.output}")


def cmd_chain(args) -> None:
    sig = read_wav(args.input)
    out = run_chain(build_chain(args.spec, sig.sr), sig)
    _report_clip(out.samples)
    write_wav(args.output, out, args.subtype)
    print(f"wrote {args.output}")


def cmd_analyze(args) -> None:
    sig = read_wav(args.input)
    cls = get(args.name)
    if not issubclass(cls, Analyzer):
        raise SystemExit(f"{args.name} is not an analyzer")
    plugin = cls(sig.sr, **_params(args.param))
    result = plugin.analyze(sig)
    print(plugin.summary_text(result))
    if args.plot:
        if type(plugin).plot is Analyzer.plot:
            raise SystemExit(f"{args.name} has no plot")
        fig = _figure()
        plugin.plot(result, fig.gca())
        fig.savefig(args.plot)
        print(f"plot saved to {args.plot}")


def cmd_response(args) -> None:
    from .plugins.analysis import measure_response
    from .dsp.spectrum import to_db

    cls = get(args.name)
    if not issubclass(cls, Processor):
        raise SystemExit(f"{args.name} is not a processor")
    h, f, H = measure_response(cls(args.sr, **_params(args.param)), args.n)
    for hz in (31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000):
        if hz < args.sr / 2:
            k = int(round(hz * args.n / args.sr))
            print(f"{hz:>8g} Hz  {to_db(H[k]):7.2f} dB")
    if args.plot:
        fig = _figure()
        ax = fig.gca()
        ax.semilogx(f[1:], to_db(H[1:]))
        ax.set_xlabel(tr("Częstotliwość [Hz]", "Frequency [Hz]"))
        ax.set_ylabel("|H| [dB]")
        fig.savefig(args.plot)
        print(f"plot saved to {args.plot}")


def cmd_bench(args) -> None:
    from .core.realtime import bench

    cls = get(args.name)
    if not issubclass(cls, Processor):
        raise SystemExit(f"{args.name} is not a block processor and cannot run in real time")
    print(bench(cls(args.sr, **_params(args.param)), args.block, args.seconds))


def cmd_live(args) -> None:
    from .core.realtime import live

    cls = get(args.name)
    if not issubclass(cls, Processor):
        raise SystemExit(f"{args.name} is not a block processor")
    live(cls(args.sr, **_params(args.param)), args.block, args.device, args.duration, args.channels)


def cmd_preset(args) -> None:
    """A preset saved by the app: render it, or print the equivalent commands."""
    from .interactive.session import Session

    session = Session.load(args.file)
    if args.commands:
        print("\n".join(session.commands(args.output or "wynik.wav")))
        if args.output and not session.chain_spec():
            print(f"note: no active stage, so the source itself is the result; "
                  f"{args.output} is not written", file=sys.stderr)
        return
    sig = session.source.load(session.sr)
    out = session.render(sig)
    if args.output:
        _report_clip(out.samples)
        write_wav(args.output, out, args.subtype)
        print(f"wrote {args.output} ({out.duration:.2f} s)")
    if session.analyzer is not None:
        plugin, result = session.analyze(out)
        print(plugin.summary_text(result))
    elif not args.output:
        raise SystemExit("the preset has no analyzer; give -o FILE.wav to write the result")


def cmd_app(args) -> None:
    from .app import run

    # --plugins files are already loaded by main(); the app watches them for changes
    raise SystemExit(run(args.sr, args.block, args.plugin, args.plugins, args.preset))


def cmd_samples(args) -> None:
    if args.action == "generate":
        for p in samples.generate(Path(args.dir), args.sr):
            print(p)
    elif args.action == "fetch":
        for p in samples.fetch(Path(args.dir)):
            print(p)
    else:
        entries = samples.manifest()
        if not entries:
            print("manifest is empty; see src/dspbook/samples_manifest.json")
        for e in entries:
            print(f"{e['name']:<24} {e['license']:<12} {e['source']}")


def _report_clip(x: np.ndarray) -> None:
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 1.0:
        print(f"warning: output peaks at {20 * np.log10(peak):+.1f} dBFS and will clip", file=sys.stderr)


def _figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(6, 3.5), layout="constrained")
    return fig


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="dspbook", description=__doc__)
    ap.add_argument("--plugins", action="append", default=[], metavar="FILE.py",
                    help="load plugins from a Python file (repeatable)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def with_params(p):
        p.add_argument("-p", "--param", action="append", metavar="KEY=VALUE", help="plugin parameter")
        return p

    p = sub.add_parser("list", help="list plugins")
    p.add_argument("--category")
    p.set_defaults(fn=cmd_list)

    p = sub.add_parser("info", help="show a plugin's parameters")
    p.add_argument("name")
    p.set_defaults(fn=cmd_info)

    p = with_params(sub.add_parser("gen", help="generate a signal"))
    p.add_argument("name")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("-d", "--duration", type=positive_float, default=2.0)
    p.add_argument("--sr", type=positive_int, default=48000)
    p.add_argument("--subtype", default="int16", choices=("int16", "int32", "float32"))
    p.set_defaults(fn=cmd_gen)

    p = with_params(sub.add_parser("run", help="process a WAV file with one plugin"))
    p.add_argument("name")
    p.add_argument("-i", "--input", required=True)
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--block", type=positive_int, default=1024)
    p.add_argument("--subtype", default="int16", choices=("int16", "int32", "float32"))
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("chain", help="process with a chain, e.g. 'biquad:kind=highpass,f0=80 | compressor'")
    p.add_argument("spec")
    p.add_argument("-i", "--input", required=True)
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--subtype", default="int16", choices=("int16", "int32", "float32"))
    p.set_defaults(fn=cmd_chain)

    p = with_params(sub.add_parser("analyze", help="analyze a WAV file"))
    p.add_argument("name")
    p.add_argument("-i", "--input", required=True)
    p.add_argument("--plot", help="save a plot (PDF/PNG/SVG)")
    p.set_defaults(fn=cmd_analyze)

    p = with_params(sub.add_parser("response", help="impulse/frequency response of a processor"))
    p.add_argument("name")
    p.add_argument("--sr", type=positive_int, default=48000)
    p.add_argument("-n", type=positive_int, default=16384)
    p.add_argument("--plot")
    p.set_defaults(fn=cmd_response)

    p = with_params(sub.add_parser("bench", help="measure per-block time against the real-time budget"))
    p.add_argument("name")
    p.add_argument("--sr", type=positive_int, default=48000)
    p.add_argument("--block", type=positive_int, default=256)
    p.add_argument("--seconds", type=positive_float, default=5.0)
    p.set_defaults(fn=cmd_bench)

    p = with_params(sub.add_parser("live", help="run a processor on the audio interface (needs sounddevice)"))
    p.add_argument("name")
    p.add_argument("--sr", type=positive_int, default=48000)
    p.add_argument("--block", type=positive_int, default=256)
    p.add_argument("--device", type=device_arg, default=None, help="index or name")
    p.add_argument("--channels", type=positive_int, default=1)
    p.add_argument("--duration", type=positive_float, default=None)
    p.set_defaults(fn=cmd_live)

    p = sub.add_parser("app", help="desktop app: plugins, sliders, live playback (needs the app extra)")
    p.add_argument("--sr", type=positive_int, default=48000)
    p.add_argument("--block", type=positive_int, default=512)
    p.add_argument("--plugin", default="biquad", help="plugin selected at start")
    p.add_argument("--preset", metavar="FILE.json", help="open a preset saved by the app")
    p.set_defaults(fn=cmd_app)

    p = sub.add_parser("preset", help="render a preset saved by the app, or print its commands")
    p.add_argument("file", metavar="FILE.json")
    p.add_argument("-o", "--output", help="write the result (source through the chain)")
    p.add_argument("--commands", action="store_true",
                   help="print the dspbook commands that give the same result")
    p.add_argument("--subtype", default="float32", choices=("int16", "int32", "float32"))
    p.set_defaults(fn=cmd_preset)

    p = sub.add_parser("samples", help="generate the demo kit or fetch free recordings")
    p.add_argument("action", choices=("generate", "fetch", "list"))
    p.add_argument("--dir", default="samples")
    p.add_argument("--sr", type=positive_int, default=48000)
    p.set_defaults(fn=cmd_samples)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        for path in args.plugins:
            load_plugin_file(path)
        args.fn(args)
    except (LookupError, ValueError, OSError, RuntimeError) as e:
        # Expected failures (bad input, missing file, unknown plugin) get a
        # one-line message; anything else is a bug and keeps its traceback.
        raise SystemExit(f"error: {e}") from None


if __name__ == "__main__":
    main()

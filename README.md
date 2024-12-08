# dspbook

Companion program for the book *Cyfrowe przetwarzanie dźwięku* and its English
edition *Digital Audio Processing* (Mateusz Kosikowski, Flying Stork
Publishing): a Python package with every algorithm from the book, a plugin
system, a desktop app, the lessons (Jupyter notebooks, one per chapter), and a
CLI for generating, processing and analysing sound.

The code is the same in both editions of the book. The listings in the
English book have the comments you see here; the Polish book prints them
with Polish comments.

## Getting started

You need Python 3.11 or newer. Everything below is run in the repository
folder; [uv](https://docs.astral.sh/uv/) is used here, but plain
`python -m venv .venv` and `pip install -e ...` work the same.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
```

Then install the part you want. The extras can be combined, e.g.
`".[notebooks,app]"`:

| Extra       | Gives you                                             |
|-------------|-------------------------------------------------------|
| (none)      | the `dspbook` package and command line                |
| `notebooks` | JupyterLab and widgets for the lessons                |
| `app`       | the desktop app (PySide6, pyqtgraph, sounddevice)     |
| `realtime`  | live audio from the command line (`dspbook live`)     |
| `midi`      | playing the app's instruments from a MIDI keyboard    |
| `dev`       | pytest and pytest-qt                                  |

### Lessons on your computer

```sh
uv pip install -e ".[notebooks]"
jupyter lab notebooks/en/            # English; the Polish lessons: notebooks/
```

There is one notebook per chapter (`01-dzwiek.ipynb` … `21-kompresja.ipynb`),
in English in `notebooks/en/` and in Polish in `notebooks/`, with the same
file names. Each has a short recap, experiments with sliders and playback,
and exercises: fill in the lines marked **TODO**, and the `check.taskN(...)`
cell under the exercise prints "✓ Task N" (Polish: „✓ Zadanie N”) or says
what is wrong, without giving the answer away. Worked solutions are in
`notebooks/en/solutions/` and `notebooks/rozwiazania/`. The lists of lessons
and how they are built: [notebooks/en/README.md](notebooks/en/README.md)
(English), [notebooks/README.md](notebooks/README.md) (Polish).

### Lessons in Google Colab

Colab needs nothing installed on your computer. Open a lesson with its
"open" link in [notebooks/en/README.md](notebooks/en/README.md) (Polish:
„otwórz” in [notebooks/README.md](notebooks/README.md)), or in Colab:
*File → Open notebook → GitHub*, `mateusz-kosikowski/dspbook`, a file from
`notebooks/en/` or `notebooks/`. The first cell of every lesson installs the `dspbook`
package when it runs in Colab:

```python
!pip install -q "dspbook @ git+https://github.com/mateusz-kosikowski/dspbook"   # what that cell does
```

Sliders and playback work in Colab; plots are redrawn as images rather
than being interactive. Files you save in Colab disappear when the
session ends: download them from the file panel on the left to keep them.

### The desktop app

```sh
uv pip install -e ".[app]"           # add ",midi" for a MIDI keyboard
dspbook app                          # or: dspbook-app
```

The app plays a sound through a chain of the book's effects and shows it
live. Its interface is in Polish; plugin and parameter names are the ones
used in the book and on the command line (`biquad`, `f0`, …).

* **Source** (top left, „Zmień ▾”): an example sound, a WAV file (or drag
  one onto the window), a generator, an instrument, or the audio input.
  Click the source line to see its parameters.
* **Chain**: „+ Dodaj efekt…” (Ctrl+E) adds an effect; drag rows to reorder,
  untick a row to bypass it. The selected stage's parameters are shown on
  the right and change the sound while it plays. Each row shows the stage's
  share of the real-time budget.
* **Playback**: Space plays and stops, B switches between the processed and
  the original sound (A/B). The toolbar shows the block size, the load, the
  delay (sound card plus plugins), xruns and the levels.
* **Views**: waveform, spectrum, spectrogram, and the response of the
  selected stage and of the whole chain (with group delay, poles and zeros
  for filters).
* **Instruments**: choose `polysynth` as the source and play with the mouse,
  the computer keys (A S D F G H J K for the white keys, W E T Y U for the
  black ones, Z/X for the octave) or a MIDI keyboard (Odtwarzanie → Wejście
  MIDI).
* **Offline tools** (Narzędzia, Ctrl+T): analyzers (`pitch`, `loudness`,
  `onsets`, …) and whole-recording transforms (`time-stretch`, `wiener`, …)
  in their own window, on the source through the chain or on any WAV file.
* **Presets** (Plik): save and open the whole setup as JSON, or copy it as
  the equivalent `dspbook` commands. `dspbook app --preset my.json` opens
  one; `dspbook preset my.json -o out.wav` renders it without the app.
* **Your own plugins** (Plik → Wczytaj wtyczkę z pliku…, or
  `dspbook --plugins my_effect.py app`): write a plugin as in the example
  under [Plugins](#plugins), and the app reloads it every time you save the
  file, so a change to the code is heard at once. A mistake is shown in the
  status bar with its line number, and the previous version keeps playing.

The panels are docks: drag them to rearrange, stack or float them (onto a
second screen, for example), close them from the Widok menu, and get the
original layout back with Widok → Układ domyślny. The layout is remembered
between runs.

Tips:

* Use headphones with the audio input, or the speakers feed back into the
  microphone. On macOS the first use of the input asks for microphone
  permission.
* Clicks or a growing xrun count mean the computer cannot keep up: choose a
  larger block (the „Blok” box). The per-stage load shows which effect is
  heavy.
* The audio devices are chosen in Odtwarzanie → Urządzenia audio…. On Linux,
  sounddevice needs the PortAudio library (e.g. `sudo apt install
  libportaudio2`).

## Layout

```
src/dspbook/dsp/      algorithms printed in the book (NumPy)
src/dspbook/core/     Signal, plugin interfaces, registry, WAV I/O, chains, live engine
src/dspbook/interactive/  shared by the notebooks and the app: controls, sessions
src/dspbook/notebook/ helpers and exercise checks for the lessons
src/dspbook/app/      the desktop app (PySide6)
notebooks/en/         lessons in English, one per chapter (sources in notebooks/en/src/)
notebooks/            lessons in Polish (sources in notebooks/src/)
src/dspbook/plugins/  52 plugins wrapping the algorithms
src/dspbook/cli.py    the `dspbook` command
tests/                algorithms checked against numpy/scipy; plugin contract
                      tests; the lessons and the app (offscreen, no sound card)
```

## Running the tests

```sh
uv pip install -e ".[dev,notebooks,app]"
pytest                               # everything
pytest -m "not slow"                 # without running the lesson notebooks
```

The app tests need neither a screen nor a sound card (Qt's offscreen
platform and a fake audio stream).

## Using the program

```sh
dspbook list                                   # all plugins by category and chapter
dspbook info compressor                        # parameters of one plugin
dspbook samples generate                       # demo kit -> samples/generated/*.wav

dspbook gen fm -o bell.wav -d 3 -p ratio=1.4 -p index=8
dspbook run fdn-reverb -i bell.wav -o wet.wav -p rt60=2.5 -p mix=0.4
dspbook chain "biquad:kind=highpass,f0=80 | compressor:ratio=4 | limiter" -i in.wav -o out.wav
dspbook analyze pitch -i samples/generated/saw-polyblep-110.wav --plot f0.pdf
dspbook response butterworth -p order=4 -p cutoff=1000 --plot h.pdf

dspbook bench convolution-reverb --block 256   # per-block time vs. real-time budget
dspbook live flanger --block 128               # microphone -> effect -> speakers
dspbook live binaural --channels 1 --device 3  # mono mic -> binaural headphones
dspbook gen polysynth -o arp.wav -d 3 -p "notes=C4 E4 G4 C5+E5"
dspbook run echo-canceller -i call.wav -o clean.wav  # stereo in: [far-end, microphone]
dspbook --plugins my_effects.py list           # load your own plugins from a file
dspbook preset my.json -o out.wav              # render a preset saved by the app
dspbook preset my.json --commands              # ... or print the commands it stands for
```

## Plugins

There are five kinds of plugin (`src/dspbook/core/plugin.py`):

| Base class   | Contract                                              | Examples                              |
|--------------|-------------------------------------------------------|---------------------------------------|
| `Generator`  | `generate(duration) -> Signal`                        | sine, exp-sweep, fm, karplus-strong   |
| `Instrument` | a Generator with `note_on` / `note_off` / `render(n)` | polysynth                             |
| `Processor`  | stateful `process(block) -> block`, real-time safe    | biquad, compressor, fdn-reverb, pan   |
| `Transform`  | offline `apply(Signal) -> Signal`                     | time-stretch, wiener, resample        |
| `Analyzer`   | `analyze(Signal) -> dict`, optional `plot`            | spectrum, loudness, pitch, onsets     |

A `Processor` follows the real-time contract, and `tests/test_framework.py` checks
it for every registered processor:

* `process_block(block)` must give the same output whatever the block size
  (including 1 and empty blocks, which `process` passes through).
* `setup()` turns parameters into coefficients and must **not** clear state;
  `reset()` clears state. Changing a parameter while audio plays therefore keeps
  delay lines, reverb tails and filter memories.
* `set_param(name, value)` may be called from any thread (a GUI): the value is
  validated immediately and applied at the start of the next block.
* Parameters listed in `smoothed` are available as per-sample ramps through
  `self.ramp(name, n)`, so live changes do not click.
* `latency()` (samples) and `tail()` (seconds) let `apply()` align and complete
  the output; tails are capped at 30 s.
* `multichannel = True` processors receive `(n, channels)` blocks (linked
  dynamics, panning, binaural rendering); others get one channel at a time.

A minimal plugin:

```python
import numpy as np
from dspbook import Param, Processor, register

@register
class Tremolo(Processor):
    name = "tremolo"
    summary = "Amplitude modulation"
    smoothed = ("depth",)
    params = (Param("rate", 5.0, "LFO rate", "Hz", min=0.1),
              Param("depth", 0.5, "modulation depth", min=0.0, max=1.0))

    def reset(self):
        super().reset()
        self.phase = 0.0                      # state survives parameter changes

    def process_block(self, block):
        inc = self.p.rate / self.sr
        phase = self.phase + inc * np.arange(len(block))
        self.phase = (self.phase + inc * len(block)) % 1.0
        depth = self.ramp("depth", len(block))
        return block * (1 - depth * (0.5 + 0.5 * np.sin(2 * np.pi * phase)))
```

Plugins are found in three places:

* a file passed with `dspbook --plugins my_effects.py ...` (or `load_plugin_file`,
  or the app's Plik → Wczytaj wtyczkę z pliku…, which reloads it on every save);
* files listed in the `DSPBOOK_PLUGINS` environment variable (separated by `:`,
  or `;` on Windows);
* installed packages, through an entry point:

```toml
[project.entry-points."dspbook.plugins"]
tremolo = "my_effects.tremolo:Tremolo"
```

A plugin that fails to load produces a warning naming its package; it never
breaks the built-in plugins. A plugin may not reuse a built-in name.

## License

The code (`dspbook`, the lessons, tests) is under the MIT license
(`LICENSE`). The book itself is © Mateusz Kosikowski, all rights reserved.
Recordings keep the licenses listed in `src/dspbook/samples_manifest.json`.

## Sounds

`dspbook samples generate` writes synthetic sounds that need no license.
Free recordings go in `src/dspbook/samples_manifest.json` (URL, SHA-256,
license) and are downloaded with `dspbook samples fetch`. Add an entry only
after checking the license on the source page.

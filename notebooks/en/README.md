# Lab sessions (English edition)

One Jupyter notebook per chapter of the book. Each has a short recap,
experiments with sliders and listening, and exercises checked by the cell
below each exercise. The Polish notebooks are one folder up, in
`notebooks/`; the file names are the same in both editions.

| Notebook | Chapter | Colab |
|---|---|---|
| `01-dzwiek.ipynb` | 1. Sound and its digital representation | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/01-dzwiek.ipynb) |
| `02-probkowanie.ipynb` | 2. Sampling and quantization | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/02-probkowanie.ipynb) |
| `03-sygnaly-systemy.ipynb` | 3. Discrete-time signals and systems | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/03-sygnaly-systemy.ipynb) |
| `04-dtft.ipynb` | 4. Frequency response and the DTFT | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/04-dtft.ipynb) |
| `05-dft-fft.ipynb` | 5. DFT and FFT | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/05-dft-fft.ipynb) |
| `06-okna.ipynb` | 6. Windows and spectral analysis | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/06-okna.ipynb) |
| `07-stft.ipynb` | 7. STFT, spectrograms, and noise reduction | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/07-stft.ipynb) |
| `08-transformata-z.ipynb` | 8. The z-transform | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/08-transformata-z.ipynb) |
| `09-fir.ipynb` | 9. FIR filters | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/09-fir.ipynb) |
| `10-iir.ipynb` | 10. IIR filters, equalizers, and modulated filters | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/10-iir.ipynb) |
| `11-czas-rzeczywisty.ipynb` | 11. Real-time processing | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/11-czas-rzeczywisty.ipynb) |
<!-- Rows 12–21: added with the English notebooks for chapters 12–21. Same
     file names as in notebooks/README.md; chapter titles as in the English book. -->
| `12-filtry-adaptacyjne.ipynb` | 12. Adaptive filters | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/12-filtry-adaptacyjne.ipynb) |
| `13-opoznienie.ipynb` | 13. Delay-based effects | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/13-opoznienie.ipynb) |
| `14-poglos.ipynb` | 14. Reverb | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/14-poglos.ipynb) |
| `15-dynamika.ipynb` | 15. Dynamics and loudness measurement | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/15-dynamika.ipynb) |
| `16-resampling.ipynb` | 16. Changing the sampling rate and pitch | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/16-resampling.ipynb) |
| `17-nieliniowosci.ipynb` | 17. Nonlinearities and distortion | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/17-nieliniowosci.ipynb) |
| `18-przestrzenny.ipynb` | 18. Spatial audio | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/18-przestrzenny.ipynb) |
| `19-synteza.ipynb` | 19. Sound synthesis | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/19-synteza.ipynb) |
| `20-analiza.ipynb` | 20. Analysis of music and speech signals | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/20-analiza.ipynb) |
| `21-kompresja.ipynb` | 21. Audio compression | [open](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/en/21-kompresja.ipynb) |
<!-- End of rows 12–21. -->

## Getting started

### In Google Colab

The "open" link in the table opens the notebook in Colab; you do not need
to install anything on your computer. The first cell of the notebook
installs the `dspbook` package itself (in Colab this takes a few dozen
seconds) and switches the messages to English. Sliders and listening work;
plots are drawn as images. Files saved in Colab disappear when the session
ends, so download the ones you want to keep from the file panel on the left.
To open the solutions, replace `notebooks/en/` in the address with
`notebooks/en/solutions/`.

### On your computer

In the repository folder:

```sh
uv pip install -e ".[notebooks]"      # or: pip install -e ".[notebooks]"
jupyter lab notebooks/en/
```

You fill in the exercises marked **TODO** yourself. The `check.taskN(...)`
cell below an exercise prints "✓ Task N" or says what is wrong. The
solutions are in the `solutions/` folder.

## For lesson authors

The sources are the scripts in `src/` (Jupytext "percent" format), not the
`.ipynb` files. After changing a source:

```sh
python notebooks/build.py               # builds the student and solution versions of both editions
python notebooks/run.py notebooks/en/solutions/06-okna.ipynb   # runs it without a browser
pytest tests/test_notebooks.py          # checks everything
```

An exercise cell has the student's starting point first (lines with
`# TODO`), then the line `### SOLUTION` and the solution. The first code
cell calls `set_language("en")` from `dspbook.notebook.lang`, so the
checks and the plotting helpers speak English. The checks are in the
package `dspbook.notebook.checks` (module `lessonNN`); each message there
is written as `tr("po polsku", "in English")`.

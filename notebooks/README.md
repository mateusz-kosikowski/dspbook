# Zajęcia praktyczne

Jeden notatnik Jupytera na rozdział książki. Każdy ma krótkie przypomnienie,
eksperymenty z suwakami i odsłuchem oraz zadania, które sprawdza komórka
pod zadaniem.

Wersja angielska (*Digital Audio Processing*) jest w [en/](en/README.md);
nazwy plików są takie same.

| Notatnik | Rozdział | Colab |
|---|---|---|
| `01-dzwiek.ipynb` | 1. Dźwięk i jego cyfrowa reprezentacja | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/01-dzwiek.ipynb) |
| `02-probkowanie.ipynb` | 2. Próbkowanie i kwantyzacja | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/02-probkowanie.ipynb) |
| `03-sygnaly-systemy.ipynb` | 3. Sygnały i układy dyskretne | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/03-sygnaly-systemy.ipynb) |
| `04-dtft.ipynb` | 4. Charakterystyka częstotliwościowa i DTFT | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/04-dtft.ipynb) |
| `05-dft-fft.ipynb` | 5. DFT i FFT | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/05-dft-fft.ipynb) |
| `06-okna.ipynb` | 6. Okna i analiza widmowa | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/06-okna.ipynb) |
| `07-stft.ipynb` | 7. STFT, spektrogramy i redukcja szumu | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/07-stft.ipynb) |
| `08-transformata-z.ipynb` | 8. Transformata Z | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/08-transformata-z.ipynb) |
| `09-fir.ipynb` | 9. Filtry FIR | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/09-fir.ipynb) |
| `10-iir.ipynb` | 10. Filtry IIR, korektory i filtry modulowane | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/10-iir.ipynb) |
| `11-czas-rzeczywisty.ipynb` | 11. Przetwarzanie w czasie rzeczywistym | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/11-czas-rzeczywisty.ipynb) |
| `12-filtry-adaptacyjne.ipynb` | 12. Filtry adaptacyjne | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/12-filtry-adaptacyjne.ipynb) |
| `13-opoznienie.ipynb` | 13. Efekty oparte na opóźnieniu | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/13-opoznienie.ipynb) |
| `14-poglos.ipynb` | 14. Pogłos | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/14-poglos.ipynb) |
| `15-dynamika.ipynb` | 15. Dynamika i pomiar głośności | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/15-dynamika.ipynb) |
| `16-resampling.ipynb` | 16. Zmiana częstotliwości próbkowania i wysokości | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/16-resampling.ipynb) |
| `17-nieliniowosci.ipynb` | 17. Nieliniowości i przesterowanie | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/17-nieliniowosci.ipynb) |
| `18-przestrzenny.ipynb` | 18. Dźwięk przestrzenny | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/18-przestrzenny.ipynb) |
| `19-synteza.ipynb` | 19. Synteza dźwięku | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/19-synteza.ipynb) |
| `20-analiza.ipynb` | 20. Analiza sygnału muzycznego i mowy | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/20-analiza.ipynb) |
| `21-kompresja.ipynb` | 21. Kompresja dźwięku | [otwórz](https://colab.research.google.com/github/mateusz-kosikowski/dspbook/blob/main/notebooks/21-kompresja.ipynb) |

## Uruchomienie

### W Google Colab

Link „otwórz” w tabeli otwiera notatnik w Colabie; nic nie trzeba
instalować na komputerze. Pierwsza komórka notatnika sama instaluje pakiet
`dspbook` (w Colabie trwa to kilkanaście sekund). Suwaki i odsłuch działają;
wykresy są rysowane jako obrazki. Pliki zapisane w Colabie znikają po
zakończeniu sesji, więc te, które chcesz zachować, pobierz z panelu plików
po lewej. Rozwiązania otworzysz, zamieniając w adresie `notebooks/` na
`notebooks/rozwiazania/`.

### Na komputerze

W katalogu repozytorium:

```sh
uv pip install -e ".[notebooks]"      # albo: pip install -e ".[notebooks]"
jupyter lab notebooks/
```

Zadania oznaczone **TODO** uzupełniasz sam. Komórka `check.taskN(...)` pod
zadaniem wypisuje „✓ Zadanie N” albo mówi, co się nie zgadza. Rozwiązania
są w katalogu `rozwiazania/`.

## Dla autorów zajęć

Źródłem są skrypty w `src/` (format Jupytext „percent”), nie pliki
`.ipynb`. Po zmianie źródła:

```sh
python notebooks/build.py               # buduje wersję dla studentów i rozwiązania
python notebooks/run.py notebooks/rozwiazania/06-okna.ipynb   # uruchamia bez przeglądarki
pytest tests/test_notebooks.py          # sprawdza wszystko
```

W komórce z zadaniem najpierw jest punkt wyjścia dla studenta (wiersze
z `# TODO`), potem wiersz `### ROZWIĄZANIE` i rozwiązanie. Sprawdzenia
zadań są w pakiecie `dspbook.notebook.checks` (moduł `lessonNN`).

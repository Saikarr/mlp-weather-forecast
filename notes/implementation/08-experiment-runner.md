# 08 - experiment-runner

## Zakres

Infrastruktura eksperymentów i działający prototyp (kamień milowy 2): od surowych plików do tabel i wykresów, z jednego pliku konfiguracyjnego.

Konfiguracja (`config.py`, `configs/`):

- plik TOML z sekcjami `data`, `target`, `model`, `training` opisuje jedno uczenie, a sekcja `experiment` podaje nazwę i ziarna,
- plik eksperymentu wskazuje pliki bazowe (`bases`) i listę wariantów (`[[variants]]`), z których każdy zmienia tylko wybrane wartości. Przy dwóch plikach bazowych wariant powstaje dla obu zadań (`temp_<nazwa>`, `wind_<nazwa>`),
- nieznane klucze, złe typy i ustawienia, które nie mają zastosowania, kończą się błędem przed rozpoczęciem uczenia,
- `configs/base_temp.toml` i `configs/base_wind.toml` to konfiguracje bazowe.

Uruchamianie (`experiment.py`, `scripts/run_experiment.py`):

- każdy wariant jest uczony dla każdego ziarna, opcjonalnie kilka uruchomień naraz (`--workers`). Każde używa jednego wątku, a wyniki nie zależą od liczby procesów,
- metryki liczymy na train i val. Skrypt nie ma opcji oceny na zbiorze testowym,
- zapisujemy pełną konfigurację, metadane, historię, metryki i predykcje (bez zbioru train, żeby pliki były małe).

Wyniki (`results.py`, `scripts/summarize_results.py`, `scripts/make_plots.py`):

- tabele ze średnią i odchyleniem po ziarnach (CSV i LaTeX) z ostrzeżeniem, gdy uruchomienia pochodzą z różnych commitów albo z niezacommitowanego kodu,
- wykresy PDF: krzywe uczenia, porównanie wariantów, histogram błędów, predykcja i wartość prawdziwa, krzywe ROC.

Wybór funkcji aktywacji, inicjalizacji i optymalizatora nie jest jeszcze możliwy w konfiguracji. Potrzebują go tylko opcjonalne serie E09, E12 i E13.

## Decyzja: współczynnik uczenia

Zmieniliśmy go z $10^{-3}$ na $3 \cdot 10^{-4}$. Sieć bazowa, val, 5 ziaren, średnia $\pm$ odchylenie:

| Współczynnik | Trafienia [%] | AUC | Najlepsza epoka (temp. / wiatr) |
| --- | --- | --- | --- |
| $10^{-3}$ | 53.7 $\pm$ 0.7 | 0.739 $\pm$ 0.003 | 12 / 6 |
| $3 \cdot 10^{-4}$ | 53.5 $\pm$ 0.3 | 0.739 $\pm$ 0.001 | 28 / 16 |
| $10^{-4}$ | 53.5 $\pm$ 0.4 | 0.739 $\pm$ 0.001 | 62 / 49 |

Średnie są praktycznie równe, a rozrzut między ziarnami spada o połowę, więc łatwiej wykryć małe różnice między wariantami. Zostajemy przy 5 ziarnach na wariant. Modele liniowe zostają przy $10^{-3}$: z mniejszym krokiem dają te same wyniki, ale po 2 - 3 razy większej liczbie epok.

## Wyniki prototypu

Val, średnia $\pm$ odchylenie z 5 ziaren:

| Model | Trafienia [%] | RMSE [stopnie C] | AUC |
| --- | --- | --- | --- |
| klimatologia | 42.3 | 4.14 | 0.676 |
| persistence | 50.7 | 3.85 | 0.674 |
| model liniowy / logistyczny | 52.8 $\pm$ 0.3 | 3.23 $\pm$ 0.01 | 0.722 $\pm$ 0.000 |
| sieć bazowa | 53.5 $\pm$ 0.3 | 3.27 $\pm$ 0.02 | 0.739 $\pm$ 0.001 |

Dla wiatru sieć jest wyraźnie lepsza od regresji logistycznej. Dla temperatury przewaga nad regresją liniową jest mała, a RMSE sieci jest nawet nieco wyższe. Regresja liniowa dopasowana osobno do każdego miasta (36 modeli, sprawdzona poza serią E00) daje 55.9% trafień, więc sieć ma tu jeszcze zapas. Wyniki powstały przed zacommitowaniem kodu, więc przed użyciem w raporcie trzeba je policzyć ponownie.

## Pliki

Nowe:

- `configs/base_temp.toml`, `configs/base_wind.toml` - konfiguracje bazowe.
- `src/weather_mlp/config.py` - wczytywanie i walidacja konfiguracji.
- `src/weather_mlp/results.py` - zapis i odczyt uruchomień, średnie po ziarnach (zapis przeniesiony z `experiment.py`).
- `scripts/run_experiment.py`, `scripts/summarize_results.py`, `scripts/make_plots.py`.
- `tests/conftest.py` - małe losowe dane trzech miast.
- `tests/test_config.py`, `tests/test_reproducibility.py`, `tests/test_scripts.py`.

Zmienione:

- `src/weather_mlp/experiment.py` - uczenie i ocena jednego wariantu, uruchamianie całego eksperymentu.
- `src/weather_mlp/models.py` - `ModelConfig` i `build_model`.
- `src/weather_mlp/training.py` - domyślny współczynnik uczenia.
- `src/weather_mlp/reproducibility.py` - `set_seed`.
- `scripts/run_baselines.py` - korzysta z tej samej infrastruktury, modele liniowe uczy równolegle.
- `tests/test_experiment.py` - nowe testy uruchamiania; testy zapisu są teraz w `tests/test_results.py`.
- `README.md` - opis eksperymentów i wyniki prototypu.
- `notes/project_plan.md` - odznaczony etap 8, potwierdzona konfiguracja bazowa.

## Testy

- `tests/test_config.py`: wartości z plików bazowych, nakładanie wariantów, zapis i ponowny odczyt pełnej konfiguracji, odrzucanie błędnych plików.
- `tests/test_experiment.py` (dane losowe): każdy rodzaj modelu uczy się i daje komplet metryk, próg dla wiatru pochodzi z val, okna z brakami w dniu `X` odpadają tylko wtedy, gdy dzień `X` jest potrzebny, wyniki nie zależą od liczby procesów.
- `tests/test_results.py`: zapis i odczyt uruchomienia, średnia i odchylenie, brakujące wyniki kończą się błędem.
- `tests/test_reproducibility.py`: ziarno ustawia wszystkie generatory, metadane są kompletne.
- `tests/test_scripts.py` (end-to-end): 2 warianty, 2 ziarna i 3 epoki od pliku konfiguracyjnego przez uruchomienie, predyktory odniesienia i tabele do wykresów. Z zapisanych predykcji da się odtworzyć zapisane metryki.

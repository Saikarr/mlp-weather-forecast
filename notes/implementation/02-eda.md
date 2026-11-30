# 02 - eda

## Zakres

Analiza eksploracyjna danych i ustalenie reguł przygotowania danych. Szczegółowe wnioski: `notes/eda.md`.

- Znaczniki czasu są w UTC. Doba pozostaje w UTC, bo przejście na czas lokalny zmieniłoby cele i cechy.
- Nowy moduł z regułami czyszczenia danych godzinowych: zamrożone rekordy (luki wypełnione kopią ostatniego rekordu), zakres ciśnienia 950 - 1060 hPa, pojedyncze skoki wiatru i temperatury. Reguły tylko oznaczają wartości jako brak.
- `build_daily` stosuje teraz wszystkie reguły czyszczenia. Godziny bez wiatru wnoszą wektor zerowy do średniego kierunku wiatru.
- `min_hours = 18` potwierdzone na danych.
- Skrypt EDA generuje wykresy i tabele do konspektu: braki danych, ciśnienie, przykład zamrożonego rekordu, rozkład temperatury i sezonowość, udział dni z silnym wiatrem, autokorelacja, liczba okien `I I I X O`, proste predyktory odniesienia.

Najważniejsze liczby:

- okna `I I I X O`: train 37 237, val 12 498, test 12 479,
- udział dni z silnym wiatrem rośnie w czasie: train 37.5%, val 50.1%, test 56.9%,
- persistence dla temperatury: ok. 50% trafień ($\lvert e \rvert \leq 2$ stopnie C), klimatologia ok. 42 - 45%,
- wiatr: persistence i klimatologia dają AUC ok. 0.65 - 0.69.

## Pliki

Nowe:

- `src/weather_mlp/cleaning.py` - `mask_out_of_range` (przeniesione z `daily.py` jako `mask_invalid`), `frozen_mask`, `mask_frozen_records`, `mask_wind_spikes`, `mask_temperature_spikes`, `clean_hourly` oraz progi reguł.
- `scripts/eda.py` - skrypt EDA (`uv run python scripts/eda.py`).
- `docs/outline/figures/*.pdf` - wykresy do konspektu.
- `docs/outline/tables/*.csv` - tabele: podsumowanie czyszczenia, liczba godzin na dzień, liczba okien, udział klas, predyktory odniesienia, autokorelacja.
- `notes/eda.md` - wnioski z EDA i reguły czyszczenia.
- `tests/test_cleaning.py` - testy reguł czyszczenia.

Zmienione:

- `src/weather_mlp/daily.py` - doba UTC w opisie modułu, wektor zerowy kierunku wiatru dla godzin bez wiatru, `build_daily` używa `clean_hourly`, usunięte `VALID_RANGES` i `mask_invalid`.
- `tests/test_daily.py` - test kierunku wiatru dla godzin bez wiatru, test zakresów przeniesiony do `test_cleaning.py`.
- `pyproject.toml`, `uv.lock` - zależność `matplotlib`.
- `README.md` - opis przygotowania danych, uruchamianie EDA, struktura katalogów.
- `notes/project_plan.md` - odznaczony etap 2, zaktualizowane decyzje.

## Testy

`tests/test_cleaning.py`:

- zakresy wartości: wartości spoza zakresu usuwane, granice włącznie, zmienne bez zakresu bez zmian,
- `frozen_mask`: oznacza tylko serie o długości co najmniej progu, osobno dla każdego miasta, ignoruje serie braków,
- `mask_frozen_records`: usuwa wszystkie zmienne miasta w zamrożonych godzinach, nie rusza innych miast,
- skoki wiatru: usuwa tylko pojedyncze piki, zostawia długotrwały silny wiatr i godziny z brakującym sąsiadem,
- skoki temperatury: usuwa pik tylko wtedy, gdy sąsiedzi są ze sobą zgodni,
- `clean_hourly`: wszystkie reguły zastosowane razem.

`tests/test_daily.py`: nowy test, że godziny bez wiatru nie wnoszą kierunku do średnich $\sin$ i $\cos$.

# 09 - partial-results

## Zakres

Pierwsze serie eksperymentów, czyli wyniki częściowe (kamień milowy 3): E00 (predyktory odniesienia), E01 (funkcje kosztu), E02 (normalizacja wejść) i E04 (cel temperatury). Razem 95 uczeń sieci (bez modeli liniowych), po 5 seedów na wariant. Wszystkie wyniki powstały z zacommitowanego kodu (`704051b`).

Wyniki na val:

| Hipoteza | Wynik |
| --- | --- |
| H4 (MAE i Huber zamiast MSE) | potwierdzona: +1.1 do +1.3 pp. trafień, bez spodziewanego wzrostu RMSE |
| H1 (standaryzacja per miasto) | potwierdzona częściowo: +0.9 pp. trafień, ale tylko gdy cel temperatury też jest per miasto. Same wejścia per miasto szkodzą w obu zadaniach |
| H3 (przewidywanie zmiany temperatury) | potwierdzona: +1.1 pp. trafień |

Dokładne tabele, wnioski i ograniczenia są w `notes/experiments_log.md`.

Decyzje:

- konfiguracja bazowa pozostaje taka sama we wszystkich seriach, a najlepsze warianty połączymy w etapie 10,
- progi Hubera w E01: 0.5, 1, 2, 4 i 8 stopni C.

## Pliki

Nowe:

- `configs/experiments/e01_losses.toml`, `e02_normalization.toml`, `e04_temperature_target.toml` - konfiguracje serii.
- `notes/experiments_log.md` - dziennik eksperymentów z podsumowaniem wyników częściowych.
- `docs/report/tables/`, `docs/report/figures/` - tabele LaTeX i wykresy PDF wygenerowane przez `summarize_results.py` i `make_plots.py`.

Zmienione:

- `scripts/make_plots.py` - na wykresie krzywych uczenia każdy koszt ma własną oś. Przy wspólnej osi krzywe wariantów z różnymi funkcjami kosztu były nieczytelne.
- `README.md` - informacja o konfiguracjach serii.
- `notes/project_plan.md` - odznaczone serie i wyniki częściowe, zapisana decyzja o stałej konfiguracji bazowej.

## Testy

Nowych testów nie ma. Istniejący test poprawności konfiguracji (`tests/test_config.py`) obejmuje automatycznie także nowe pliki z `configs/experiments/`.

# 09 - remaining-experiments

## Zakres

Pozostałe obowiązkowe serie eksperymentów: E03 (kodowanie miasta), E05 (agregacja dni i bloki dni), E06 (dzień pośredni `X`), E07 (wspólny model dla obu zadań) i E08 (powtarzalność). Razem 555 uczeń sieci, wszystkie z zacommitowanego kodu (`1822825` i `63158ca`). Wszystkie serie E00 - E08 są policzone, a hipotezy H1 - H9 ocenione.

Wyniki na val:

| Hipoteza | Wynik |
| --- | --- |
| H2 (kod miasta) | potwierdzona częściowo: one-hot pomaga (+1.3 pp., +0.017 AUC), ale współrzędne mu nie dorównują |
| H5 (bloki dni) | niepotwierdzona: przy mniejszej liczbie parametrów wynik jest gorszy w obu zadaniach |
| H6 (średnia i trend) | potwierdzona dla temperatury. Dla wiatru trend nie ma znaczenia |
| H7 (dzień `X`) | niepotwierdzona: mała, ale powtarzalna poprawa (+0.6 pp.). Znajomość prawdziwego dnia `X` dałaby ok. 17 pp. |
| H8 (wspólny model) | potwierdzona dla $\lambda = 0.3$, bez poprawy dla wiatru |
| H9 (powtarzalność) | potwierdzona, ale 5 seedów nie rozstrzyga różnic mniejszych niż ok. 0.7 pp. |

Dokładne tabele, wnioski i ograniczenia są w `notes/experiments_log.md`.

Decyzje:

- E05: dwa rozmiary enkodera dnia, 16-4 (mniej parametrów niż MLP) i 16-8 (więcej),
- E06: model przewiduje wszystkie 9 cech dnia `X`,
- E07: $\lambda$ = 0.03, 0.1, 0.3, 1 i 3,
- E08: 20 seedów. Pięć seedów zaniżało rozrzut trafień (0.33 zamiast 0.58 pp.), dlatego najważniejsze porównania z E01 - E06 powtórzyliśmy na 20 seedach. Zmieniło to ocenę H7. Doszła też sieć kontrolna, która odróżnia wpływ dnia `X` od wpływu większej sieci.

## Pliki

Nowe:

- `configs/experiments/e03_city_encoding.toml`, `e05_aggregation.toml`, `e06_skipped_day.toml`, `e07_multitask.toml` - konfiguracje serii.
- `configs/experiments/e08_repeatability.toml` - konfiguracja bazowa dla 20 seedów.
- `configs/experiments/e08_key_variants.toml`, `e08_skipped_day.toml` - najważniejsze porównania na 20 seedach.
- `docs/report/tables/`, `docs/report/figures/` - tabele i wykresy nowych serii.

Zmienione:

- `notes/experiments_log.md` - wpisy E03, E05 - E08 i podsumowanie wszystkich hipotez zamiast podsumowania wyników częściowych.
- `notes/project_plan.md` - odznaczone serie, zapisane decyzje, zalecenie 20 seedów dla małych różnic.
- `README.md` - lista konfiguracji eksperymentów.

Kod programu się nie zmienił: wszystkie potrzebne warianty były gotowe po etapie 8.

## Testy

Nowych testów nie ma. Istniejący test poprawności konfiguracji (`tests/test_config.py`) obejmuje automatycznie także nowe pliki, więc testów jest teraz 254.

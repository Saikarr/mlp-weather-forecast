# 07 - training-loop

## Zakres

Uczenie wszystkich sieci z etapu 6 i modele liniowe jako dodatkowy punkt odniesienia.

Funkcje kosztu (`losses.py`):

- temperatura: MSE, MAE i Huber, liczone w jednostkach zakodowanego celu. Próg $\delta$ Hubera podajemy w stopniach C, a program przelicza go osobno dla każdego okna, bo przy standaryzacji per miasto jednostka celu zależy od miasta,
- wiatr: BCE liczone bezpośrednio z logitu.

Pętla uczenia (`training.py`):

- Adam na mini-batchach, kolejność okien losowana w każdej epoce z osobnego generatora,
- po każdej epoce koszt i metryki na całym train i val tymi samymi funkcjami, którymi oceniamy modele,
- early stopping według kosztu na val (domyślnie) albo głównej metryki, na końcu powrót do najlepszych wag,
- jedna funkcja `train` obsługuje temperaturę, wiatr i model wspólny ($L = L_{temp} + \lambda L_{wind}$),
- `train_two_stage` uczy model dwuetapowy na trzy sposoby: `frozen`, `joint` i diagnostyczny `true_day`,
- `predict` zwraca stopnie Celsjusza i prawdopodobieństwo silnego wiatru,
- uczenie, które się rozbiega (koszt nie jest liczbą), kończy się czytelnym błędem.

Dzień `X`: `FeatureConfig.skipped_day` dodaje do zbioru standaryzowane wartości dnia `X` jako cel pomocniczy. Nigdy nie trafiają one do wejść.

Zadania opcjonalne (waga klasy pozytywnej, SGD i momentum, harmonogram współczynnika uczenia) nie są zrobione.

## Decyzja: kryterium early stopping

Wybraliśmy koszt na val. Porównanie na sieci bazowej, 5 seedów, tylko dane walidacyjne:

| Pomiar | Kryterium | Trafienia | AUC |
| --- | --- | --- | --- |
| epoka z jednej połowy val, wynik na drugiej | koszt | 53.7% | 0.734 |
| | metryka | 53.6% | 0.734 |
| epoka i wynik na całym val | koszt | 53.7% | 0.739 |
| | metryka | 54.1% | 0.740 |

Oba kryteria są równie dobre, ale wybór według metryki zawyża wynik na val i nie działa w modelu wspólnym.

## Modele liniowe

Średnia z 5 seedów (odchylenie do 0.3 pp. trafień i 0.0002 AUC):

| Model | val | test |
| --- | --- | --- |
| temperatura, regresja liniowa | 52.8% | 52.3% |
| wiatr, regresja logistyczna | AUC 0.722 | AUC 0.717 |

To najlepsze z predyktorów odniesienia. Regresja liniowa policzona metodą najmniejszych kwadratów daje na val 53.0%, więc pętla uczenia dochodzi praktycznie do tego samego rozwiązania.

## Pierwsze uruchomienia sieci

Kontrola działania na val, tylko 2 seedy, **to nie są wyniki eksperymentów**:

| Model | Trafienia | AUC |
| --- | --- | --- |
| `MLP` 64 - 64, MSE / BCE | 53.4% | 0.740 |
| `MLP` 64 - 64, MAE | 55.2% | - |
| `MLP` 64 - 64, Huber $\delta = 1$ stopień C | 55.1% | - |
| `DayBlockMLP`, enkoder 16 - 4 | 54.1% | 0.730 |
| `MultiTaskMLP` | 53.6% | 0.740 |
| `TwoStageMLP`, `frozen` | 53.7% | 0.745 |
| `TwoStageMLP`, `joint` | 53.9% | 0.744 |
| `TwoStageMLP`, `true_day` (diagnostyczny) | 67.6% | 0.791 |

Rozrzut sieci bazowej między seedami to ok. 0.7 pp. trafień i 0.003 AUC, więc większość tych różnic nic nie znaczy. Sieci bazowe najlepszy wynik osiągają już po kilku - kilkunastu epokach, potem się przeuczają. Jedno uczenie trwa kilka sekund.

## Pliki

Nowe:

- `src/weather_mlp/losses.py` - funkcje kosztu i ich konfiguracja.
- `src/weather_mlp/training.py` - pętla uczenia, early stopping, predykcja.
- `tests/test_losses.py`, `tests/test_training.py` - testy.

Zmienione:

- `src/weather_mlp/features.py` - cele dnia `X`.
- `src/weather_mlp/experiment.py` - zapis historii uczenia (`history.csv`).
- `scripts/run_baselines.py` - regresja liniowa i logistyczna dla 5 seedów.
- `tests/test_features.py`, `tests/test_experiment.py` - testy tych zmian.
- `README.md` - opis uczenia i wyniki modeli liniowych.
- `notes/project_plan.md` - odznaczony etap 7, decyzja o early stopping, uwagi do E06 i prototypu.

## Testy

- `tests/test_losses.py`: wartości policzone ręcznie, zgodność Hubera z biblioteką, przeliczanie $\delta$ ze stopni dla każdego okna, stabilność BCE dla dużych logitów, odrzucanie błędnej konfiguracji.
- `tests/test_training.py` (dane syntetyczne): koszt spada dla każdej architektury, ten sam seed daje identyczny przebieg i wagi, przywracane są wagi najlepszej epoki, predykcje mają właściwe jednostki, koszt modelu wspólnego jest sumą ważoną, trzy tryby modelu dwuetapowego działają zgodnie z opisem, dane walidacyjne nie wpływają na wagi, rozbieganie się uczenia i niezgodność modelu z zadaniem kończą się błędem.
- `tests/test_features.py`: cele dnia `X` są wartościami z właściwego dnia, nie zmieniają wejść i wymagają kompletnego dnia `X`.
- `tests/test_experiment.py`: zapis i odczyt historii.

Uczenie na GPU nie było sprawdzane. `run_baselines.py` nie ma własnego testu, był uruchomiony na pełnych danych.

# 05 - metrics-and-baselines

## Zakres

Sposób oceniania modeli i punkty odniesienia, z którymi będziemy porównywać sieć.

Metryki (`metrics.py`):

- temperatura: odsetek trafień ($\lvert e \rvert \leq 2$ stopnie C), MAE, RMSE i błąd średni (bias, dodatni, gdy prognozy są za ciepłe),
- wiatr: AUC liczone własną implementacją przez rangi (statystyka Manna-Whitneya, remisy liczone jako połowa), krzywa ROC, a przy wybranym progu także accuracy i F1,
- próg dla accuracy i F1 wyznaczamy na val jako maksimum TPR - FPR (indeks Youdena) i stosujemy bez zmian na test,
- te same metryki w podziale na dowolne grupy, np. miasta lub pory roku.

Predyktory odniesienia (`baselines.py`):

- persistence: temperatura ostatniego dnia wejściowego, a dla wiatru maksymalna prędkość z trzech dni wejściowych,
- klimatologia: wygładzona (31 dni) średnia temperatura dla miasta i dnia roku, a dla wiatru udział dni z silnym wiatrem dla miasta i miesiąca, liczone tylko z train.

Zapis wyników (`experiment.py`, `reproducibility.py`) w formacie ustalonym dla eksperymentów: konfiguracja, metadane (hash commita, wersje pakietów, daty podziału), metryki i predykcje.

Do formatu doszedł plik `predictions.csv.gz` z celem i predykcją dla każdego okna. Dzięki niemu krzywe ROC, histogramy błędów i metryki per miasto można policzyć bez ponownego uczenia. Zajmuje od ok. 80 do 400 kB na uruchomienie, a metryki policzone z pliku są identyczne z zapisanymi.

## Wyniki

| Predyktor | Zbiór | Trafienia | MAE | RMSE | Bias |
| --- | --- | --- | --- | --- | --- |
| temperatura, persistence | val | 50.7% | 2.77 | 3.85 | 0.00 |
| | test | 50.3% | 2.94 | 4.16 | -0.03 |
| temperatura, klimatologia | val | 42.3% | 3.12 | 4.14 | -1.47 |
| | test | 44.9% | 3.11 | 4.22 | -1.16 |

| Predyktor | Zbiór | AUC | Accuracy | F1 |
| --- | --- | --- | --- | --- |
| wiatr, persistence | val | 0.674 | 0.629 | 0.653 |
| | test | 0.654 | 0.631 | 0.697 |
| wiatr, klimatologia | val | 0.676 | 0.633 | 0.673 |
| | test | 0.689 | 0.643 | 0.699 |

Wartości z konspektu się nie zmieniły. Wnioski z analizy na val:

- **Klimatologia jest za zimna** o ok. 1.5 stopnia, bo okres walidacyjny jest cieplejszy od uczącego (średnio o ok. 1.3 stopnia). Sieć przewidująca temperaturę bezwzględną może mieć podobny błąd, a przewidywanie zmiany (H3) powinno być na to odporniejsze.
- **Trudność zależy od pory roku i miejsca.** Persistence trafia w 40% dni zimą i 64% latem oraz w 31% dni w Montrealu i 74% w Miami.
- **AUC wiatru opiera się w dużej części na różnicach między miastami.** Sam udział wietrznych dni w mieście daje AUC 0.645, a mediana AUC liczonego wewnątrz miast to tylko ok. 0.62. Wyniki sieci warto więc podawać także per miasto.
- **F1 jest mało mówiące.** Prognoza "zawsze silny wiatr" ma na val F1 = 0.667, czyli tyle, co najlepsze predyktory odniesienia. Główną metryką pozostaje AUC.

## Pliki

Nowe:

- `src/weather_mlp/metrics.py` - metryki temperatury i wiatru, krzywa ROC, próg Youdena, metryki w grupach.
- `src/weather_mlp/baselines.py` - persistence i klimatologia dla obu zadań.
- `src/weather_mlp/experiment.py` - `run_dir`, `save_run`, `load_predictions`.
- `src/weather_mlp/reproducibility.py` - `run_metadata`.
- `scripts/run_baselines.py` - liczy i zapisuje serię E00 bez modeli liniowych (te powstaną w etapie 7).
- `tests/test_metrics.py`, `tests/test_baselines.py`, `tests/test_experiment.py` - testy.

Zmienione:

- `scripts/eda.py` - używa `metrics.py` i `baselines.py` zamiast własnych kopii. Wykresy i tabele są identyczne jak wcześniej.
- `pyproject.toml`, `uv.lock` - zależność `tomli-w` (biblioteka standardowa czyta TOML, ale go nie zapisuje).
- `README.md` - opis predyktorów odniesienia i formatu wyników.
- `notes/project_plan.md` - odznaczony etap 5, plik z predykcjami w formacie wyników, uwaga o F1.

## Testy

`tests/test_metrics.py`:

- metryki temperatury i wiatru na ręcznie policzonych przykładach, błąd równy progowi liczony jako trafienie,
- AUC: 0.75 na małym przykładzie, wartości 1, 0 i 0.5, remisy, zgodność z definicją (wszystkie pary) i z polem pod krzywą ROC, niezależność od przekształceń rosnących, brak wartości przy jednej klasie,
- krzywa ROC, próg Youdena, F1 bez przykładów pozytywnych, pory roku, metryki w grupach,
- błędy: różne długości, brak danych, wartości NaN, etykiety inne niż 0 i 1.

`tests/test_baselines.py`:

- persistence używa tylko dni wejściowych, a nie dni `X` i `O`,
- klimatologia uśrednia lata tego samego miasta, zawija się na przełomie roku, obsługuje rok przestępny i braki,
- zmiana danych val i test nie zmienia klimatologii,
- brak danych dla miasta lub miesiąca kończy się błędem.

`tests/test_experiment.py`: układ katalogów, odczyt zapisanego uruchomienia, zawartość metadanych.

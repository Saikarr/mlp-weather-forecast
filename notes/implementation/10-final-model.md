# 10 - final-model

## Zakres

Wybór modelu końcowego i jego jednorazowa ocena na zbiorze testowym. Analiza błędów z etapu 10 powstanie w osobnym PR.

Wyniki na zbiorze testowym:

| Model | Temperatura (trafienia) | Silny wiatr (AUC) |
| --- | --- | --- |
| **model końcowy, średnia z 20 sieci** | **57.9%** | **0.740** |
| model końcowy, pojedyncza sieć | 56.5 $\pm$ 0.4% | 0.732 $\pm$ 0.002 |
| konfiguracja bazowa, pojedyncza sieć | 54.6 $\pm$ 0.3% | 0.729 $\pm$ 0.003 |
| regresja liniowa per miasto | 55.2% | - |
| regresja liniowa / logistyczna | 52.3 $\pm$ 0.2% | 0.717 $\pm$ 0.000 |

Co zrobiliśmy:

1. Seria E16: 16 kombinacji ulepszeń temperatury po 20 seedów na val. Zyski z MAE, celu jako zmiana i uczenia na dniu `X` prawie w całości się sumują (+2.8 pp.), a skale per miasto nic do nich nie dodają.
2. Wybór modelu według reguły ustalonej przed obejrzeniem wyników: najwyższa średnia, chyba że prostszy wariant jest słabszy o mniej niż 2 błędy standardowe różnicy.
3. Uczenie w dwóch fazach: na train z early stopping na val, a potem od nowa na train + val przez tyle samo epok.
4. Uśrednienie predykcji 20 sieci i jedna ocena na zbiorze testowym, z zacommitowanego kodu (`7c70665`).

Dokładne tabele, wnioski i ograniczenia są w `notes/experiments_log.md`.

Decyzje:

- pełna siatka kombinacji zamiast sprawdzania tylko wariantów z MAE,
- ponowne uczenie na train + val, bo w próbie na wcześniejszych latach pomogło dla wszystkich seedów,
- model końcowy to średnia z 20 sieci. Każda z nich to nadal zwykłe MLP, a wynik pojedynczej sieci też podajemy,
- wartości dnia `X` są potrzebne tylko w uczeniu, więc prognozy oceniamy na wszystkich oknach, także tych z brakami w dniu `X`.

## Pliki

Nowe:

- `src/weather_mlp/final.py` - dane obu faz, uczenie, uśrednianie predykcji i zapis wyników.
- `scripts/evaluate_final.py` - uczenie i ocena modeli końcowych. Jedyny skrypt, który pokazuje zbiór testowy sieciom z warstwami ukrytymi.
- `configs/final.toml` - modele końcowe i, dla porównania, konfiguracje bazowe.
- `configs/experiments/e16_combinations.toml` - siatka kombinacji.
- `docs/report/tables/`, `docs/report/figures/` - tabele i wykresy E16 oraz modelu końcowego (w tym krzywa ROC na zbiorze testowym).

Zmienione:

- `src/weather_mlp/training.py` - uczenie bez zbioru walidacyjnego, przez stałą liczbę epok, osobną dla pierwszej sieci modelu dwuetapowego.
- `src/weather_mlp/experiment.py` - wydzielona funkcja `fit_model`, próg dla wiatru można podać z zewnątrz.
- `src/weather_mlp/baselines.py` - regresja liniowa osobna dla każdego miasta.
- `scripts/make_plots.py` - wybór wariantów (`--variants`), krzywa ROC predyktora odniesienia, krzywe uczenia bez walidacji.
- `README.md`, `notes/experiments_log.md`, `notes/project_plan.md` - opis modelu końcowego i wyników.

## Testy

Doszło 19 testów, razem jest ich 273. Najważniejsze sprawdzają, że:

- druga faza uczy się na oknach train i val, a żadne okno testowe nie trafia do uczenia,
- zmiana danych z okresu testowego nie zmienia przebiegu uczenia,
- uczenie bez walidacji przez zapamiętaną liczbę epok daje dokładnie te same wagi co uczenie z early stopping na tych samych danych,
- ocena nie wymaga wartości dnia `X`, a wariant z prawdziwym dniem `X` jest odrzucany,
- średnia łączy predykcje tych samych okien, a wyniki nie zależą od liczby procesów,
- regresja per miasto znajduje osobne współczynniki i korzysta tylko z okien uczących,
- skrypty oceny i wykresów działają od początku do końca na małych danych.

Po przebudowie kodu sprawdziliśmy też, że trzy modele (po jednym seedzie) dają na val dokładnie te same predykcje co zapisane wcześniej.

# Plan projektu - predykcja pogody z wykorzystaniem sieci MLP

Ten plan jest podstawą implementacji. Każdy etap jest realizowany na osobnym branchu (`feature/<nazwa>`) według workflow: pull `main`, nowy branch, implementacja, odznaczenie wykonanych zadań w tym pliku (`- [x]`), push, PR, review, squash merge. Każdy PR dodaje notatkę `notes/implementation/<numer-etapu>-<nazwa>.md` (np. `01-data-loading.md`) z opisem zakresu PR, nowych i zmienionych plików oraz testów.

Oznaczenia priorytetów:

- **[W]** - wymagane przez polecenie, nie pomijamy,
- **[Z]** - zalecane, robimy, jeśli starczy czasu (wzmacniają raport),
- **[O]** - opcjonalne, można pominąć bez szkody dla zaliczenia.

Część wymogów badawczych z polecenia (sekcja 4) nie jest obowiązkowa. Hipotezy w konspekcie (H1 - H9) obejmują kodowanie danych, miary błędu, architekturę (bloki dni, model wspólny), agregację okna, dzień pośredni i powtarzalność. Funkcje aktywacji i pozostałe pytania o architekturę są hipotezami opcjonalnymi (sekcja 5). Eksperymenty dla obszarów oznaczonych [O] można ograniczyć lub pominąć, odnotowując to w raporcie.

---

## 1. Podjęte decyzje

| Obszar | Decyzja |
| --- | --- |
| Framework | PyTorch: `nn.Linear` + własny `forward`, autograd do propagacji wstecznej, `torch.optim` (SGD, momentum, Adam) |
| Cele predykcji | Bazowo dwa osobne modele (temperatura, wiatr). Multitask (wspólne warstwy + dwie głowice) jako hipoteza badawcza |
| Eksperymenty | Skrypty + pliki konfiguracyjne TOML (wczytywane przez `tomllib` z biblioteki standardowej, bez dodatkowej zależności) |
| Konspekt, raport | LaTeX, język polski |
| Narzędzia | uv, ruff (lint + format), pytest |
| Podział danych | Chronologiczny. Walidacja wydzielona z końca zbioru treningowego. Zbiór testowy używany tylko do końcowej ewaluacji |

---

## 2. Dane - stan wyjściowy

Folder `data/`:

- `train/*.csv` - pomiary godzinowe 01.10.2012 12:00 - 30.11.2016 23:00 (ok. 36.5 tys. wierszy),
- `test/*.csv` - pomiary godzinowe 01.12.2016 00:00 - 30.11.2017 00:00 (ok. 8.7 tys. wierszy),
- `city_attributes.csv` - 36 miast: nazwa, kraj, szerokość i długość geograficzna.

Format plików z pomiarami: separator `;`, kolumna `datetime` w formacie `dd.mm.yyyy HH:MM`, potem po jednej kolumnie na miasto. Zmienne:

- `temperature` - w kelwinach (zamiana na stopnie C: odjąć 273.15),
- `humidity` - wilgotność w %,
- `pressure` - ciśnienie w hPa (zawiera podejrzane wartości, np. bardzo niskie odczyty; do sprawdzenia w EDA),
- `wind_speed` - prędkość wiatru w m/s (wartości całkowite),
- `wind_direction` - kierunek wiatru w stopniach (0 - 360),
- `weather_description` - opis tekstowy (np. `sky is clear`, `light rain`, `mist`).

W danych występują braki (puste pola), szczególnie na początku i końcu okresów.

---

## 3. Schemat projektu

### 3.1. Struktura katalogów

```
mlp-weather-forecast/
  README.md
  pyproject.toml
  uv.lock
  .gitignore
  data/                         surowe dane (dostarczone)
    train/
    test/
    city_attributes.csv
  notes/                        notatki i plany (PL)
    project_description.md
    project_plan.md
    experiments_log.md          dziennik eksperymentów
    implementation/             notatki z każdego PR (zakres, pliki, testy)
  configs/                      konfiguracje eksperymentów (TOML)
    base_temp.toml
    base_wind.toml
    final.toml                  modele końcowe
    experiments/
      e01_losses.toml
      ...
  src/weather_mlp/
    __init__.py
    io.py                       wczytywanie surowych CSV
    cleaning.py                 reguły czyszczenia danych godzinowych
    daily.py                    agregacja godzinowe -> dzienne, wyznaczanie celów
    windows.py                  podział chronologiczny, okna I I I X O
    features.py                 kodowanie cech wejściowych i celów
    baselines.py                modele odniesienia (bez sieci)
    models.py                   MLP, MLP z blokami dni, multitask, model dwuetapowy
    losses.py                   funkcje kosztu
    metrics.py                  odsetek trafień, MAE, RMSE, AUC, krzywa ROC
    training.py                 pętla uczenia, early stopping, historia
    config.py                   wczytywanie i walidacja konfiguracji
    experiment.py               uruchamianie wariantów x seedów
    results.py                  zapis i odczyt wyników, średnie po seedach
    comparison.py               różnice w parach seedów, bootstrap blokowy
    error_analysis.py           tabele błędów modelu końcowego
    reporting.py                zapis wykresów i tabel LaTeX
    reproducibility.py          seedy, wersja programu, hash commita
  scripts/
    eda.py                      analiza eksploracyjna, wykresy do konspektu
    run_baselines.py            predyktory odniesienia (seria E00), na val i test
    run_experiment.py           uruchomienie eksperymentu z pliku konfiguracyjnego
    summarize_results.py        tabele zbiorcze (średnia i odchylenie po seedach)
    make_plots.py               wykresy pojedynczych serii
    evaluate_final.py           uczenie i ocena modeli końcowych na zbiorze testowym
    analyze_errors.py           analiza błędów modelu końcowego
    make_report.py              tabele i wykresy raportu końcowego
  tests/                        testy pytest
  results/                      surowe wyniki uruchomień (w .gitignore)
  docs/
    outline/                    konspekt (LaTeX)
    report/                     raport końcowy (LaTeX, sections/, figures/, tables/, references.bib)
```

Struktura może się zmieniać w trakcie implementacji, ale każda istotna zmiana powinna zostać uzgodniona i naniesiona w tym pliku.

### 3.2. Przepływ danych

```
data/*.csv (pomiary godzinowe, tabela [czas x miasto] dla każdej zmiennej)
  -> io.py:       wczytanie, parsowanie dat, zamiana jednostek
  -> cleaning.py: oznaczenie podejrzanych wartości jako brak
  -> daily.py:    tabela (miasto, data) z cechami dziennymi i celami
  -> windows.py:  podział na train / val / test po datach, lista okien (miasto, dzień O)
  -> features.py: dopasowanie kodowania na train, transformacja wszystkich zbiorów
  -> tensory:     X, y_temp, y_wind (oraz cele dla dnia X w wariancie z dniem pośrednim)
  -> models.py:   MLP -> predykcje
  -> metrics.py:  odsetek trafień, MAE, RMSE / AUC
  -> results.py:  zapis konfiguracji, historii uczenia, metryk i metadanych
```

### 3.3. Format wyników jednego uruchomienia

```
results/<eksperyment>/<wariant>/seed_<k>/
  config.toml       pełna (rozwinięta) konfiguracja
  meta.json         seed, hash commita, flaga niezacommitowanych zmian, wersje
                    (pakiet, Python, PyTorch), daty podziału, czas uruchomienia,
                    najlepsza epoka, liczba parametrów, czas uczenia
  history.csv       strata i metryki (train, val) dla każdej epoki
  metrics.json      metryki końcowe najlepszego modelu, osobno dla każdego zbioru
  predictions.csv.gz  cel i predykcja dla każdego okna (miasto, data, zbiór, wyjście:
                    temperature lub wind), do krzywych ROC, histogramów błędów i metryk
                    per miasto lub pora roku; bez zbioru train
  model.pt          wagi najlepszego modelu (opcjonalnie, na razie nie zapisujemy)
```

---

## 4. Etapy realizacji

Mapowanie na harmonogram z polecenia:

| Kamień milowy | Etapy |
| --- | --- |
| 1. Konspekt | 0, 1, 2, 3 |
| 2. Wstępna implementacja (prototyp) | 4, 5, 6, 7, 8 |
| 3. Wyniki częściowe | 9 (serie oznaczone jako "wyniki częściowe") |
| 4. Oddanie końcowe | 9 (pozostałe serie), 10, 11 |

Termin oddania raportu: 26.01.2027.

---

### Etap 0. Przygotowanie repozytorium

Branch: `main` (pierwszy commit), potem `feature/project-setup`.

- [x] [W] `git init`, pierwszy commit na `main` z `notes/` (za zgodą użytkownika).
- [x] [W] Decyzja, czy `data/` (ok. 71 MB) trafia do repozytorium, czy do `.gitignore` z instrukcją w README (wybrane: `.gitignore` + opis układu plików w README).
- [x] [W] Utworzenie zdalnego repozytorium na GitHubie (`Saikarr/mlp-weather-forecast`).
- [x] [W] `uv init --package` (układ `src/`), ustalenie wersji Pythona (dostępny 3.12).
- [x] [W] Konfiguracja ruff w `pyproject.toml` (długość linii, zestaw reguł, np. `E`, `F`, `I`, `UP`, `B`).
- [x] [W] Dodanie `ruff` i `pytest` jako zależności deweloperskich (wymagane przez kontrole przed push).
- [x] [W] `.gitignore`: `.venv/`, `__pycache__/`, `results/`, pliki pomocnicze LaTeX (`*.aux`, `*.log`, `*.out`, `*.toc`, `*.bbl`, `*.blg`, `*.synctex.gz`, `*.fdb_latexmk`, `*.fls`).
- [x] [W] `README.md` (EN): opis projektu, instalacja (`uv sync`), sposób uruchamiania, struktura katalogów.
- [x] [W] Minimalny test (np. import pakietu), żeby `uv run pytest` przechodził.
- [x] [W] Sprawdzenie, że wszystkie kontrole przed push przechodzą.

### Etap 1. Wczytanie danych i agregacja dzienna

Branch: `feature/data-loading`. Zależności: `pandas`, `numpy` (dodane w tym etapie).

**`io.py`**

- [x] [W] Funkcja wczytująca jeden plik zmiennej (`;`, parsowanie `datetime` w formacie `%d.%m.%Y %H:%M`) do tabeli [czas x miasto].
- [x] [W] Funkcja wczytująca wszystkie zmienne dla zbioru `train` lub `test` (słownik zmienna -> tabela).
- [x] [W] Wczytanie `city_attributes.csv` i nadanie miastom stałych identyfikatorów (kolejność z pliku).
- [x] [W] Zamiana temperatury z kelwinów na stopnie C.

**`daily.py`**

- [x] [W] Definicja dnia: data kalendarzowa ze znacznika czasu w pliku. EDA potwierdziła, że znaczniki są w UTC, i zostajemy przy dobie UTC (do odnotowania w raporcie).
- [x] [W] Liczenie liczby ważnych pomiarów na (miasto, dzień, zmienna). Dzień uznajemy za ważny dla zmiennej, jeśli ma co najmniej `min_hours` pomiarów (ustalone w EDA: 18 z 24).
- [x] [W] Cechy dzienne dla każdego (miasto, dzień):
  - temperatura: średnia, minimum, maksimum,
  - wilgotność: średnia,
  - ciśnienie: średnia,
  - prędkość wiatru: średnia, maksimum,
  - kierunek wiatru: średnie z $\sin$ i $\cos$ kąta (kodowanie cykliczne),
  - [O] (odłożone) opis pogody: pogrupowany w kilka kategorii (np. bezchmurnie, zachmurzenie, deszcz, śnieg, mgła, burza), jako udział godzin danej kategorii w dniu.
- [x] [W] Cele dla każdego (miasto, dzień):
  - `temp_mean` - średnia dobowa temperatura (stopnie C),
  - `strong_wind` - 1, jeśli maksymalna prędkość wiatru w dniu $\geq 6$ m/s, w przeciwnym razie 0.
- [x] [W] Obsługa wartości niefizycznych (np. skrajne ciśnienie) - zamiana na brak danych. Reguły ustalone w EDA są w `cleaning.py` (etap 2).
- [ ] [Z] Interpolacja krótkich luk (1 - 2 godziny) tylko w obrębie jednego dnia, nigdy między dniami.
- [x] [W] Testy: agregacja na małym syntetycznym przykładzie (średnie, min, max, próg wiatru, próg `min_hours`).

### Etap 2. Analiza eksploracyjna danych (EDA)

Branch: `feature/eda`. Zależności: `matplotlib` (dodane w tym etapie). Wnioski: `notes/eda.md`.

Skrypt `scripts/eda.py` generujący wykresy do `docs/outline/figures/` i tabele do `docs/outline/tables/`:

- [x] [W] Braki danych: odsetek braków na zmienną i miasto, rozkład w czasie.
- [x] [W] Zakresy i wartości odstające każdej zmiennej (szczególnie ciśnienie).
- [x] [W] Rozkład średniej dobowej temperatury (ogólnie i per miasto), sezonowość.
- [x] [W] Udział dni z silnym wiatrem (ogólnie, per miasto, per miesiąc) - niezbalansowanie klas.
- [x] [W] Liczba okien `I I I X O` możliwych do zbudowania w każdym zbiorze po odrzuceniu braków.
- [x] [Z] Autokorelacja temperatury dla przesunięć 1 - 7 dni (uzasadnienie, ile informacji niesie okno).
- [x] [Z] Zgrubna jakość prostych baseline'ów (persistence) jako punkt odniesienia w konspekcie.
- [x] [W] Ustalenie i zapisanie w `notes/` wartości `min_hours` oraz reguł czyszczenia danych.
- [x] [W] Reguły czyszczenia w `src/weather_mlp/cleaning.py`: zamrożone rekordy, zakres ciśnienia 950 - 1060 hPa, pojedyncze skoki wiatru i temperatury. Kierunek wiatru w godzinach bez wiatru wnosi wektor zerowy.

### Etap 3. Konspekt (kamień milowy 1)

Branch: `feature/outline`. Pliki: `docs/outline/outline.tex`, `docs/outline/references.bib`, `docs/outline/outline.pdf` (kompilacja lokalna: `latexmk -pdf` w `docs/outline/`).

- [x] [W] Opis problemu zrozumiały dla osoby, która nie zna treści zadania (co przewidujemy, okno `I I I X O`, miary sukcesu).
- [x] [W] Opis danych i wnioski z EDA (wybrane wykresy).
- [x] [W] Przygotowanie danych: agregacja dzienna, podział chronologiczny, unikanie przecieków.
- [x] [W] Hipotezy badawcze obejmujące wszystkie wymagane obszary (sekcja 5).
- [x] [W] Plan badań: lista serii eksperymentów, konfiguracja bazowa, protokół (sekcja 6), metryki.
- [x] [W] Architektura programu: moduły i przepływ danych (sekcja 3).
- [x] [W] Bibliografia z odwołaniami w tekście (bez pozycji wiszących).

### Etap 4. Okna czasowe, podział i kodowanie cech

Branch: `feature/windows-and-features`. Zależności: `numpy` (jeśli nie wystarczy ta instalowana z pandas, jawnie w `pyproject.toml`, gdy używamy jej bezpośrednio).

**`windows.py`**

- [x] [W] Podział chronologiczny po datach:
  - train: 01.10.2012 - 30.11.2015,
  - val: 01.12.2015 - 30.11.2016 (pełny rok, wszystkie pory roku),
  - test: 01.12.2016 - 30.11.2017.
- [x] [W] Budowa okien dla każdego miasta: dni $t-3, t-2, t-1$ (wejścia `I`), $t$ (`X`, pomijany), $t+1$ (`O`, cel). Okno należy do zbioru tylko wtedy, gdy wszystkie 5 dni leży w jego zakresie dat (to automatycznie tworzy przerwę między zbiorami i usuwa przeciek przez nachodzące okna).
- [x] [W] Odrzucanie okien z brakującymi dniami wejściowymi lub brakującym celem. Dzień `X` nie musi być kompletny (chyba że jest celem pomocniczym w wariancie z dniem pośrednim).
- [x] [W] Okna przechowywane jako indeksy (miasto, data dnia `O`), żeby różne kodowania cech nie wymagały ponownego budowania okien.
- [x] [W] Testy: poprawne przesunięcia dni, brak dnia `X` w wejściach, brak okien przekraczających granice zbiorów, żadna data celu ze zbioru val/test nie pojawia się w train.

**`features.py`**

Wszystkie statystyki (średnie, odchylenia, min, max) liczone wyłącznie na zbiorze treningowym i zapisywane razem z wynikami.

- [x] [W] Normalizacja cech liczbowych (wariant wybierany w konfiguracji):
  - brak,
  - min-max globalna,
  - standaryzacja globalna,
  - standaryzacja per miasto.
- [x] [W] Kodowanie miasta: brak, one-hot (36 wejść), numeryczne (znormalizowana szerokość i długość geograficzna).
- [x] [W] Kodowanie daty dnia `O`: dzień roku jako $\sin$ i $\cos$ (data jest znana z góry, więc nie jest przeciekiem).
- [x] [W] Agregacja okna (wariant wybierany w konfiguracji):
  - `flatten` - sklejenie cech 3 dni w jeden wektor (27 wejść pogodowych),
  - `mean_trend` - dla każdej cechy średnia z 3 dni i trend (różnica dzień $t-1$ minus dzień $t-3$), 18 wejść pogodowych,
  - `mean` - dla każdej cechy tylko średnia z 3 dni, 9 wejść pogodowych,
  - `blocks` - tensor [3 dni x cechy] dla modelu z blokami o wspólnych wagach.
- [x] [W] Kodowanie celu temperatury:
  - wartość bezwzględna, standaryzowana globalnie,
  - różnica względem średniej temperatury ostatniego dnia wejściowego (delta),
  - standaryzacja per miasto.
  Każde kodowanie ma funkcję odwrotną, a metryki liczymy zawsze w stopniach C.
- [x] [W] Kodowanie celu wiatru: binarne {0, 1}.
- [ ] [O] Alternatywny cel wiatru: regresja maksymalnej prędkości wiatru, a predykcja użyta jako wynik (score) do AUC.
- [x] [O] Wybór zestawu zmiennych wejściowych w konfiguracji (do ablacji cech).
- [ ] [O] Cechy z innych miast (np. kilku najbliższych sąsiadów geograficznych).
- [x] [W] Funkcja budująca tablice wejść i celów dla danego zbioru i konfiguracji (`build_datasets`). Zwraca tablice NumPy `float32`, zamiana na tensory PyTorch następuje w pętli uczenia (etap 7), bo `torch` dodajemy dopiero w etapie 6.
- [x] [W] Testy: statystyki normalizacji z train, odwracalność kodowania celu, wymiary wektorów dla każdego wariantu agregacji.

### Etap 5. Metryki i baseline'y

Branch: `feature/metrics-and-baselines`. Zależności: `tomli-w` (zapis konfiguracji do TOML).

**`metrics.py`**

- [x] [W] Temperatura: odsetek trafień ($|y - \hat{y}| \leq 2$), MAE, RMSE, błąd średni (bias).
- [x] [W] Wiatr: AUC (własna implementacja przez rangi, statystyka Manna-Whitneya, z obsługą remisów), krzywa ROC.
- [x] [Z] Wiatr: dodatkowo accuracy i F1 przy wybranym progu (np. 0.5 lub próg Youdena wyznaczony na val).
- [x] [Z] Metryki w podziale na miasta i pory roku (do analizy błędów).
- [x] [W] Testy metryk na ręcznie policzonych przykładach (w tym AUC = 0.5, 1.0, remisy).

**`baselines.py`**

- [x] [W] Temperatura - persistence: $\hat{y}_O$ = średnia temperatura dnia $t-1$.
- [x] [W] Temperatura - klimatologia: średnia temperatura dla (miasto, dzień roku) z train, wygładzona.
- [x] [W] Wiatr - persistence: score = maksymalna prędkość wiatru w dniach `I`.
- [x] [W] Wiatr - klimatologia: częstość silnego wiatru dla (miasto, miesiąc) z train.
- [x] [Z] Model liniowy i regresja logistyczna (MLP bez warstw ukrytych, uczony tym samym pipeline'em, dodane w etapie 7).
- [x] [W] Skrypt lub funkcja licząca baseline'y na val i test i zapisująca wyniki w tym samym formacie co eksperymenty.

### Etap 6. Modele

Branch: `feature/mlp-model`. Zależności: `torch` (dodajemy w tym etapie).

Zasady: sieć składamy samodzielnie z `nn.Linear`, przepływ sygnału w `forward` piszemy ręcznie. Nie używamy `nn.Sequential`, dropout, batch normalization ani warstw rekurencyjnych / konwolucyjnych / attention. Warstwy przechowujemy w `nn.ModuleList` (to tylko rejestr parametrów, a nie gotowa architektura).

**`models.py`**

- [x] [W] `MLP`: konfigurowalna lista rozmiarów warstw ukrytych (również pusta, czyli model liniowy), aktywacja ReLU, jedno wyjście. Dla wiatru wyjście to logit (sigmoid jest stosowany w funkcji kosztu `BCEWithLogits` dla stabilności numerycznej i przy predykcji).
- [ ] [O] Wybór funkcji aktywacji w konfiguracji (tanh, sigmoid) dla opcjonalnej serii E09.
- [x] [W] Inicjalizacja wag He (Kaiming), biasy zerowe.
- [ ] [O] Inne inicjalizacje wybierane w konfiguracji (domyślna PyTorch, Xavier, rozkład normalny o zadanym odchyleniu) dla opcjonalnej serii E12.
- [x] [W] `DayBlockMLP` (uwspólnianie wag i niepełne połączenia): wspólny enkoder (mały MLP) stosowany osobno do każdego z 3 dni, sklejenie wyjść enkoderów z cechami statycznymi (miasto, data) i głowica MLP.
- [x] [W] `MultiTaskMLP`: wspólny tułów + dwie głowice (temperatura - wyjście liniowe, wiatr - logit). Koszt: $L = L_{temp} + \lambda \cdot L_{wind}$.
- [x] [W] Model dwuetapowy z dniem pośrednim: model A przewiduje cechy dnia `X` (np. średnią temperaturę, maksymalny wiatr) z dni `I`, model B dostaje dni `I` + predykcję dla `X` i przewiduje `O`. Warianty:
  - A uczony osobno, potem zamrożony, B uczony na predykcjach A (nie na prawdziwych wartościach `X`, żeby uniknąć niezgodności między uczeniem a testem),
  - A i B uczone razem (koszt na `X` i na `O`),
  - prawdziwe wartości `X` jako wejście tylko w celach diagnostycznych (górne ograniczenie, wyraźnie opisane w raporcie jako niedozwolone w docelowym rozwiązaniu).
- [x] [W] Funkcja licząca liczbę parametrów modelu (do porównań architektur).
- [x] [W] Testy: wymiary wyjść, liczba parametrów, brak niedozwolonych modułów (sprawdzenie `model.modules()`), uwspólnienie wag w `DayBlockMLP` (ten sam obiekt parametrów dla każdego dnia).

### Etap 7. Uczenie

Branch: `feature/training-loop`.

**`losses.py`**

- [x] [W] Regresja: MSE, MAE, Huber (parametr $\delta$ podawany w stopniach C i przeliczany na jednostki znormalizowanego celu).
- [x] [W] Klasyfikacja: BCE (z logitów).
- [ ] [O] BCE z wagą klasy pozytywnej (`pos_weight`).

**`training.py`**

- [x] [W] Optymalizator Adam z parametrami z konfiguracji (lr, opcjonalnie weight decay).
- [ ] [O] SGD i SGD z momentum dla opcjonalnej serii E13.
- [x] [W] Zamiana tablic z `features.py` na tensory PyTorch.
- [x] [W] Standaryzowane wartości dnia `X` jako cel pomocniczy modelu dwuetapowego (statystyki z train). Opcja `skipped_day` w `features.py`. W serii E06 wszystkie warianty używają okien z kompletnym dniem `X` (`build_windows(skipped_columns=...)`). Model przewiduje wszystkie 9 cech dnia `X`, więc okien jest o 549 / 47 / 33 mniej (train / val / test).
- [x] [W] Pętla uczenia na mini-batchach z losowym tasowaniem kontrolowanym seedem.
- [x] [W] Po każdej epoce: strata train i val, główna metryka na val (odsetek trafień / AUC), zapis do historii.
- [x] [W] Early stopping według straty lub głównej metryki na val (`patience`), przywrócenie najlepszych wag. Domyślnie strata (decyzja w sekcji 6.1).
- [ ] [O] Harmonogram współczynnika uczenia (np. zmniejszanie przy braku poprawy).
- [x] [W] Uczenie na CPU domyślnie, GPU opcjonalnie (dane są małe). Parametr `device`, sprawdzony tylko na CPU.
- [x] [W] Test: na małym syntetycznym zbiorze strata spada, a dwa uruchomienia z tym samym seedem dają identyczny wynik.

### Etap 8. Infrastruktura eksperymentów (kamień milowy 2: prototyp)

Branch: `feature/experiment-runner`.

**`config.py`**

- [x] [W] Wczytywanie konfiguracji TOML z sekcjami:
  - `[experiment]` - nazwa, lista seedów (domyślnie 5),
  - `[data]` - zmienne wejściowe, normalizacja, kodowanie miasta, agregacja okna, `min_hours`,
  - `[target]` - zadanie (`temp`, `wind`, `multitask`), kodowanie celu,
  - `[model]` - typ, rozmiary warstw (aktywacja i inicjalizacja dopiero z seriami E09 i E12),
  - `[training]` - lr, batch size, liczba epok, patience, funkcja kosztu, $\delta$ Hubera, weight decay (wybór optymalizatora i momentum dopiero z serią E13).
- [x] [W] Plik eksperymentu: konfiguracja bazowa + lista wariantów nadpisujących wybrane pola (`[[variants]]`).
- [x] [W] Walidacja konfiguracji (nieznane klucze i niedozwolone wartości kończą się czytelnym błędem).

**`reproducibility.py`**

- [x] [W] Ustawianie seedów (`random`, `numpy`, `torch`). Tryb deterministyczny PyTorch nie jest potrzebny: na CPU ten sam seed daje identyczne wyniki.
- [x] [W] Zbieranie metadanych: hash commita, informacja o niezacommitowanych zmianach, wersja pakietu i Pythona (`run_metadata`, dodane w etapie 5).
- [x] [W] Wersja PyTorch w metadanych (dodane w etapie 6).

**`experiment.py` i skrypty**

- [x] [W] `scripts/run_experiment.py --config <plik>`: dla każdego wariantu i seeda buduje dane, uczy model, liczy metryki na val i zapisuje wyniki w formacie z sekcji 3.3.
- [x] [W] `scripts/summarize_results.py`: tabela zbiorcza dla eksperymentu (średnia i odchylenie standardowe po seedach dla każdej metryki), zapis CSV i tabeli LaTeX.
- [x] [W] `scripts/make_plots.py`: krzywe strat i metryk (średnia po seedach z pasmem odchylenia), porównanie wariantów (punkt dla każdego seeda, średnia i odchylenie), krzywe ROC, wykres predykcja vs wartość prawdziwa, histogram błędów z zaznaczonym przedziałem $\pm 2$ stopnie C. Zapis do PDF w `docs/report/figures/`.
- [x] [W] Konfiguracje bazowe `configs/base_temp.toml` i `configs/base_wind.toml` (sekcja 6.1).
- [x] [W] Test end-to-end: mały eksperyment (2 warianty, 2 seedy, kilka epok) na małym fragmencie danych uruchamia się i zapisuje komplet plików.
- [x] [W] Pierwsze pełne uruchomienie konfiguracji bazowych i porównanie z baseline'ami (działający prototyp).

### Etap 9. Eksperymenty

Branch: jeden na serię lub kilka powiązanych serii, np. `feature/exp-activations`.

Każda seria: plik `configs/experiments/eNN_<nazwa>.toml`, uruchomienie, tabela zbiorcza, wykresy, wpis w `notes/experiments_log.md` (data, hipoteza, konfiguracja, wyniki, wnioski, hash commita). Serie dotyczą obu zadań (temperatura i wiatr), chyba że zaznaczono inaczej.

| Seria | Opis i warianty | Hipoteza | Priorytet | Wyniki częściowe |
| --- | --- | --- | --- | --- |
| E00 | Baseline'y (persistence, klimatologia, model liniowy / logistyczny) | punkt odniesienia | [W] | tak |
| E01 | Funkcje kosztu (temperatura): MSE, MAE, Huber dla $\delta$ = 0.5, 1, 2, 4 i 8 stopni C | H4 | [W] | tak |
| E02 | Normalizacja wejść: brak, min-max, standaryzacja globalna, standaryzacja per miasto, standaryzacja per miasto razem z celem temperatury per miasto | H1 | [W] | tak |
| E03 | Kodowanie miasta: brak, one-hot, współrzędne geograficzne | H2 | [W] | |
| E04 | Kodowanie celu temperatury: wartość bezwzględna, delta, standaryzacja per miasto; dla wiatru [O]: klasyfikacja vs regresja prędkości | H3 | [W] | tak |
| E05 | Agregacja okna: `flatten`, `mean_trend`, `mean`, `blocks` (`DayBlockMLP`, wspólne wagi, enkoder 16-4 i 16-8) | H5, H6 | [W] | |
| E06 | Dzień pośredni `X` (wszystkie 9 cech): bez, model dwuetapowy (A zamrożony), uczenie łączne, wariant diagnostyczny z prawdziwym `X` | H7 | [W] | |
| E07 | Multitask vs osobne modele, $\lambda$ = 0.03, 0.1, 0.3, 1 i 3 | H8 | [W] | |
| E08 | Powtarzalność: konfiguracja bazowa dla 20 seedów, rozkład wyników; najważniejsze porównania z E01 - E06 powtórzone na 20 seedach; [O] osobny wpływ seeda inicjalizacji wag i seeda kolejności mini-batchy | H9 | [W] | |
| E09 | Funkcje aktywacji: ReLU, tanh, sigmoid (z inicjalizacją dopasowaną do aktywacji) | HO5 | [O] | |
| E10 | Funkcje kosztu (wiatr): BCE vs BCE z `pos_weight` | HO1 | [O] | |
| E11 | Architektura: liczba warstw ukrytych 0 - 4, liczba neuronów 16 - 256 (siatka ograniczona do sensownych kombinacji) | HO2 | [O] | |
| E12 | Inicjalizacja wag: domyślna, Xavier, He, mała i duża wariancja rozkładu normalnego | HO3 | [O] | |
| E13 | Optymalizatory: SGD, SGD z momentum, Adam, kilka wartości lr | HO4 | [O] | |
| E14 | Ablacja cech wejściowych (np. bez wilgotności / ciśnienia / kierunku wiatru / opisu pogody) | - | [O] | |
| E15 | Cechy z innych miast | - | [O] | |
| E16 | Łączenie ulepszeń temperatury z E01, E02, E04 i E06, pełna siatka 16 wariantów, 20 seedów (etap 10) | - | [W] | |

Uwaga do E05: `DayBlockMLP` z taką samą głowicą jak bazowy MLP (enkoder 16-8, głowica 64-64) ma 8553 parametry, czyli więcej niż MLP (8449), bo głowica dostaje 24 liczby zamiast 27 cech pogodowych, a sam enkoder ma 296 parametrów. H5 mówi o mniejszej liczbie parametrów, więc wariant `blocks` potrzebuje krótszego opisu dnia, np. enkodera 16-4 (7717 parametrów). Badamy oba rozmiary: H5 oceniamy na 16-4, a 16-8 pokazuje, ile kosztuje krótszy opis dnia.

Serie E00 - E08 odpowiadają hipotezom z konspektu. Serie E09 - E15 są opcjonalne (hipotezy dodatkowe z sekcji 5). Zdecydowaliśmy, że ich nie wykonujemy, bo wyników i hipotez jest wystarczająco dużo. Każdą wykonaną serię opisujemy w raporcie.

- [x] E00
- [x] E01
- [x] E02
- [x] E03
- [x] E04
- [x] E05
- [x] E06
- [x] E07
- [x] E08
- [ ] E09
- [ ] E10
- [ ] E11
- [ ] E12
- [ ] E13
- [ ] E14
- [ ] E15
- [x] E16
- [x] [W] Wyniki częściowe (kamień milowy 3): krótkie podsumowanie serii E00, E01, E02, E04 (tabele, wykresy, wstępne wnioski).
- [x] [W] Podsumowanie serii E00 - E08 i ocena hipotez H1 - H9 (na początku `notes/experiments_log.md`).

### Etap 10. Model końcowy i ewaluacja na zbiorze testowym

Branch: `feature/final-model`.

- [x] [W] Złożenie konfiguracji końcowej z najlepszych wariantów (wybór wyłącznie na podstawie wyników na val, seria E16 na 20 seedach). Zyski z E01 (MAE), E04 (cel jako zmiana) i E06 (dodatkowe uczenie na dniu `X`) prawie w całości się sumują, a skale per miasto z E02 nic do nich nie dodają. Reguła wyboru: najwyższa średnia, chyba że prostszy wariant jest słabszy o mniej niż 2 błędy standardowe różnicy.
- [x] [W] Uczenie modeli końcowych dla 20 seedów, także ponownie na train + val z liczbą epok ustaloną na val. Prognozą końcową jest średnia predykcji 20 sieci.
- [x] [W] Jednorazowa ewaluacja na zbiorze testowym: odsetek trafień, MAE, RMSE dla temperatury, AUC i krzywa ROC dla wiatru, porównanie z baseline'ami. Wynik: 57.9% trafień i AUC 0.740.

Analiza błędów (osobny PR, branch `feature/error-analysis`), wyniki w `notes/experiments_log.md`:

- [x] [Z] Analiza błędów: per miasto, per pora roku, największe błędy.
- [x] [Z] Wpływ przesunięcia udziału dni z silnym wiatrem (train 37%, val 50%, test 57%) na wyniki i kalibrację.
- [x] [W] Zapis konfiguracji końcowej, seedów i hasha commita (dziennik eksperymentów). Raport podaje samą konfigurację, bez hashy.

### Etap 11. Raport końcowy

Branch: `feature/report`. Pliki: `docs/report/report.tex`, `docs/report/sections/`, `docs/report/references.bib`, `docs/report/figures/`, `docs/report/tables/`. Tabele i wykresy raportu tworzy `scripts/make_report.py`.

Prowadzący dostaje foldery z raportem, `src/`, `tests/`, `configs/`, `scripts/` oraz pliki `README.md`, `pyproject.toml`, `.python-version` i `uv.lock`. Raport nie odwołuje się więc do repozytorium, gita, notatek ani testów. Długość: poniżej 30 stron, z naciskiem na hipotezy, eksperymenty i wyniki.

Struktura (wymagana): streszczenie, wstęp, część główna, podsumowanie z wnioskami, bibliografia. Na zajęciach prezentujemy sam raport, bez osobnych slajdów.

- [x] [W] Streszczenie.
- [x] [W] Wstęp: opis problemu zrozumiały bez znajomości treści zadania, cel pracy.
- [x] [W] Dane: źródło, opis zmiennych, EDA, czyszczenie, agregacja dzienna, okno `I I I X O`, podział chronologiczny i unikanie przecieków.
- [x] [W] Opis sieci i implementacji: budowa MLP, propagacja wsteczna, funkcja aktywacji, inicjalizacja wag, funkcje kosztu, warianty architektur (bloki dni, multitask, dzień pośredni), struktura programu.
- [x] [W] **Szczegółowy opis metod uczenia** (brak oznacza niezaliczenie): SGD na mini-batchach, momentum, Adam (wzory aktualizacji, znaczenie hiperparametrów, uzasadnienie wyboru), early stopping, ewentualnie weight decay.
- [x] [W] Hipotezy badawcze.
- [x] [W] Opis eksperymentów: pełna konfiguracja i uzasadnienie każdej serii.
- [x] [W] Wyniki: tabele (średnia $\pm$ odchylenie po seedach), wykresy strat i metryk, analiza w odniesieniu do hipotez.
- [x] [W] Model końcowy i wyniki na zbiorze testowym, porównanie z baseline'ami.
- [x] [W] Powtarzalność: w raporcie tylko ogólna idea (seedy, wielokrotne uruchomienia), podział danych i parametry modeli. Hashe commitów są w `notes/experiments_log.md`, a sposób uruchomienia w `README.md`.
- [x] [W] Podsumowanie z wnioskami (które hipotezy się potwierdziły, ograniczenia, możliwe dalsze kroki).
- [x] [W] Bibliografia: każda pozycja cytowana w tekście (np. propagacja wsteczna, Adam, inicjalizacja He, funkcja Hubera, ROC / AUC, źródło zbioru danych). Pozycje do weryfikacji przed dodaniem.
- [x] [W] Kontrola: każdy przeprowadzony eksperyment jest opisany w raporcie (nieopisane nie są brane pod uwagę przy ocenie).

---

## 5. Hipotezy badawcze

Hipotezy H1 - H9 są w konspekcie (`docs/outline/outline.tex`) i będą weryfikowane w seriach E00 - E08. Hipotezy dodatkowe HO1 - HO5 są opcjonalne: nie ma ich w konspekcie, a ich serii (E09 - E13) nie wykonujemy. Nie wszystkie obszary wymogów badawczych z polecenia są obowiązkowe. Funkcje aktywacji i większość pytań o architekturę sieci zostały odsunięte, bo były już badane w innym projekcie.

### Hipotezy główne (konspekt)

**Kodowanie danych wejściowych i wyjściowych**

- **H1.** Standaryzacja cech per miasto daje wyższy odsetek trafień niż standaryzacja globalna, ponieważ usuwa różnice klimatyczne między miastami i pozwala sieci skupić się na zmianach pogody.
- **H2.** Jawne kodowanie miasta poprawia wyniki względem braku kodowania. Kodowanie przez współrzędne geograficzne daje wynik porównywalny z one-hot przy znacznie mniejszej liczbie wejść.
- **H3.** Przewidywanie zmiany temperatury względem ostatniego dnia wejściowego (delta) daje wyższy odsetek trafień niż przewidywanie wartości bezwzględnej.

**Miary błędu**

- **H4.** Uczenie z funkcją Hubera lub MAE daje wyższy odsetek trafień ($\lvert e \rvert \leq 2$) niż MSE, ponieważ jest mniej wrażliwe na wartości odstające i lepiej odpowiada mierze trafień, kosztem nieco wyższego RMSE.

**Architektura sieci**

- **H5.** Model z blokami dni o wspólnych wagach osiąga wynik porównywalny lub lepszy niż MLP na spłaszczonym wejściu, przy mniejszej liczbie parametrów.

**Agregacja danych wejściowych**

- **H6.** Agregacja okna do średniej i trendu każdej cechy (różnicy między ostatnim i pierwszym dniem wejściowym) zmniejsza liczbę wejść pogodowych z 27 do 18 bez istotnej utraty jakości. Pominięcie trendu (sama średnia, 9 wejść) wyraźnie pogarsza wyniki, ponieważ gubi kierunek zmian pogody.

**Dzień pośredni**

- **H7.** Wykorzystanie predykcji dla dnia `X` jako dodatkowego wejścia nie poprawia istotnie predykcji dnia `O`, ponieważ predykcja `X` jest funkcją tych samych danych wejściowych. Wariant diagnostyczny z prawdziwymi wartościami `X` pokazuje górne ograniczenie możliwej poprawy.

**Pozostałe**

- **H8.** Wspólny model dla obu zadań (multitask) daje wyniki porównywalne z osobnymi modelami, a dla wiatru może je poprawić dzięki wspólnej reprezentacji.
- **H9.** Rozrzut wyników między seedami jest mniejszy niż różnice między najlepszymi i najgorszymi wariantami w seriach E01 - E07, więc wnioski z porównań są wiarygodne.

### Hipotezy dodatkowe (opcjonalne)

- **HO1.** Ważenie klasy pozytywnej w BCE nie zmienia istotnie AUC (AUC nie zależy od progu), ale zmienia rozkład przewidywanych prawdopodobieństw.
- **HO2.** MLP z 1 - 2 warstwami ukrytymi istotnie przewyższa model liniowy, a dalsze zwiększanie głębokości nie daje istotnej poprawy przy dostępnej liczbie przykładów.
- **HO3.** Inicjalizacja dopasowana do funkcji aktywacji (He dla ReLU, Xavier dla tanh i sigmoid) przyspiesza zbieżność, a zbyt duża wariancja wag początkowych pogarsza uczenie.
- **HO4.** Adam zbiega szybciej niż SGD, a SGD z momentum przy dobrze dobranym współczynniku uczenia osiąga podobny wynik końcowy.
- **HO5.** ReLU i tanh uczą się szybciej i osiągają lepsze wyniki niż sigmoid (zanikanie gradientu i brak wyśrodkowania wyjść sigmoidu wokół zera).

---

## 6. Protokół eksperymentów

### 6.1. Konfiguracja bazowa (potwierdzona po prototypie)

| Parametr | Temperatura | Wiatr |
| --- | --- | --- |
| Cechy | temperatura (śr., min, max), wilgotność, ciśnienie, wiatr (śr., max, kierunek) | jak dla temperatury |
| Normalizacja | standaryzacja globalna | standaryzacja globalna |
| Kodowanie miasta | one-hot | one-hot |
| Kodowanie daty | dzień roku ($\sin$, $\cos$) | dzień roku ($\sin$, $\cos$) |
| Agregacja okna | `flatten` | `flatten` |
| Cel | wartość bezwzględna, standaryzowana | binarny |
| Architektura | 2 warstwy ukryte po 64 neurony | 2 warstwy ukryte po 64 neurony |
| Aktywacja | ReLU | ReLU |
| Inicjalizacja | He | He |
| Funkcja kosztu | MSE | BCE |
| Optymalizator | Adam, lr = $3 \cdot 10^{-4}$ | Adam, lr = $3 \cdot 10^{-4}$ |
| Batch size | 256 | 256 |
| Epoki | maks. 200, early stopping, patience = 15 | maks. 200, early stopping, patience = 15 |
| Kryterium early stopping | strata na val | strata na val |
| Seedy | 5 | 5 |

Kryterium early stopping: strata na val, a nie główna metryka. Gdy epokę wybieramy na jednej połowie val, a wynik mierzymy na drugiej, oba kryteria są równie dobre (53.7% i 53.6% trafień, AUC 0.734 i 0.734, 5 seedów). Wybór według metryki zawyża za to wynik na val (o ok. 0.4 pp. trafień) i nie działa w modelu multitask.

Współczynnik uczenia: konspekt podawał $10^{-3}$ jako propozycję. W prototypie porównaliśmy trzy wartości (val, 5 seedów, średnia $\pm$ odchylenie):

| lr | Trafienia [%] | AUC |
| --- | --- | --- |
| $10^{-3}$ | 53.7 $\pm$ 0.7 | 0.739 $\pm$ 0.003 |
| $3 \cdot 10^{-4}$ | 53.5 $\pm$ 0.3 | 0.739 $\pm$ 0.001 |
| $10^{-4}$ | 53.5 $\pm$ 0.4 | 0.739 $\pm$ 0.001 |

Średnie różnią się mniej niż rozrzut między seedami, a przy $3 \cdot 10^{-4}$ ten rozrzut jest o połowę mniejszy niż przy $10^{-3}$, więc łatwiej wykryć małe różnice między wariantami. Zmianę względem konspektu opisujemy w raporcie. Modele liniowe z serii E00 zostają przy $10^{-3}$.

### 6.2. Zasady

- **Jeden czynnik naraz:** każda seria zmienia jeden aspekt konfiguracji bazowej. Wyjątek: jeden wariant E02 (tylko temperatura) standaryzuje per miasto jednocześnie wejścia i cel, bo przy celu globalnym niedopasowanie skal mogłoby zafałszować ocenę H1. Porównujemy go z wariantem E04 z celem per miasto i wejściami standaryzowanymi globalnie, więc różnią się tylko normalizacją wejść. Konfiguracja bazowa pozostaje taka sama we wszystkich seriach, a połączenie najlepszych wariantów sprawdzamy dopiero w etapie 10.
- **Wiele seedów:** każdy wariant uruchamiamy dla co najmniej 5 seedów (losowa inicjalizacja wag i kolejność mini-batchy). Raportujemy średnią i odchylenie standardowe. Różnice mniejsze niż rozrzut między seedami traktujemy jako nieistotne. Według E08 pięć seedów wystarcza do rozstrzygnięcia różnic od ok. 0.7 pp. trafień, a mniejsze sprawdzamy na 20 seedach.
- **Wybór na val, ocena na test:** wszystkie decyzje (warianty, hiperparametry, early stopping) podejmujemy na zbiorze walidacyjnym. Zbiór testowy służy tylko do końcowej ewaluacji w etapie 10.
- **Brak przecieków:** statystyki kodowania tylko z train, okna nie przekraczają granic zbiorów, dzień `X` nigdy nie jest wejściem (poza wyraźnie oznaczonym wariantem diagnostycznym w E06).
- **Uczciwe porównania architektur:** przy porównaniu architektur podajemy liczbę parametrów, a tam gdzie ma to sens, porównujemy modele o podobnej liczbie parametrów.
- **Powtarzalność:** każde uruchomienie zapisuje pełną konfigurację, seed, hash commita i wersje bibliotek. Eksperymenty do raportu uruchamiamy z czystego (zacommitowanego) stanu repozytorium.
- **Dziennik:** każda seria ma wpis w `notes/experiments_log.md`.

### 6.3. Metryki

| Zadanie | Główna metryka | Metryki dodatkowe |
| --- | --- | --- |
| Temperatura | odsetek trafień ($\lvert e \rvert \leq 2$ stopnie C) | MAE, RMSE, bias |
| Wiatr | AUC | krzywa ROC, [Z] accuracy i F1 przy wybranym progu |

Próg dla accuracy i F1 wyznaczamy na val (maksimum TPR - FPR). F1 interpretujemy ostrożnie: prognoza "zawsze silny wiatr" ma na val F1 = 0.667, bo silny wiatr występuje w połowie dni.

---

## 7. Otwarte decyzje

- [x] Czy dane (`data/`, ok. 71 MB) trafiają do repozytorium (nie, są w `.gitignore`).
- [x] Wartość `min_hours` i reguły czyszczenia danych (`min_hours = 18`, reguły w `notes/eda.md`).
- [x] Definicja doby (UTC, bez konwersji na czas lokalny).
- [x] Ostateczny podział train / val (val = 12.2015 - 11.2016).
- [x] Liczba seedów (5, w E08 20).
- [x] Współczynnik uczenia konfiguracji bazowej ($3 \cdot 10^{-4}$, uzasadnienie w sekcji 6.1).
- [x] Czy uwzględniamy opis pogody (`weather_description`) jako cechę (nie, żadna seria go nie używa).
- [x] Sposób kompilacji LaTeX (lokalnie: MiKTeX + `latexmk`, `pdflatex`, `biber`; PDF commitowany do repozytorium).
- [x] Terminy kamieni milowych (raport: 26.01.2027).
- [x] Serie opcjonalne E09 - E15 (nie wykonujemy, wyników i hipotez jest wystarczająco dużo).
- [x] Źródło zbioru danych do bibliografii (Kaggle, Historical Hourly Weather Data 2012-2017).
- [x] Autorzy na stronie tytułowej konspektu (Marcin Falkowski, Antoni Kingston).

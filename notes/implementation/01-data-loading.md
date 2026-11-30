# 01 - data-loading

## Zakres

Wczytywanie surowych danych godzinowych i ich agregacja do tabeli dziennej z cechami i celami.

- Każda zmienna jest wczytywana jako tabela [czas x miasto]. Temperatura jest zamieniana z kelwinów na stopnie C.
- Miasta dostają stałe identyfikatory `city_id` (kolejność z `city_attributes.csv`).
- Wartości spoza fizycznie sensownych zakresów są zamieniane na brak danych. Domyślne zakresy (`VALID_RANGES`) są celowo szerokie i zostaną zweryfikowane w EDA. W danych występują np. ciśnienie 800 i 1100 hPa oraz wiatr 50 m/s.
- Dzień to data kalendarzowa ze znaczników czasu w plikach. Wartość dzienna danej zmiennej jest liczona tylko wtedy, gdy zmienna ma w tym dniu co najmniej `min_hours` ważnych pomiarów (domyślnie 18, do ustalenia w EDA). W przeciwnym razie jest NaN.
- Wynik: tabela indeksowana (miasto, data) z kolumnami:
  - cechy: `temp_mean`, `temp_min`, `temp_max`, `humidity_mean`, `pressure_mean`, `wind_speed_mean`, `wind_speed_max`, `wind_dir_sin`, `wind_dir_cos`,
  - cel temperatury: `temp_mean` (ta sama kolumna),
  - cel wiatru: `strong_wind` (1.0, gdy maksymalna prędkość w dniu $\geq 6$ m/s, 0.0 w przeciwnym razie, NaN przy braku danych o wietrze).

Pierwsze obserwacje na prawdziwych danych:

- train: 54792 wiersze (36 miast), test: 13140 wierszy,
- odsetek brakujących dni: train ok. 0.1 - 1.6%, test ok. 2.8 - 2.9%,
- udział dni z silnym wiatrem: train 41%, test 57% (wyraźna różnica rozkładu, do sprawdzenia w EDA).

Poza zakresem tego etapu: kodowanie opisu pogody ([O]) i interpolacja krótkich luk ([Z]). Do rozważenia w EDA: przy wietrze 0 m/s kierunek w danych wynosi 0 stopni, co przesuwa średni kierunek dnia w stronę północy.

## Pliki

Nowe:

- `src/weather_mlp/io.py` - `load_variable`, `load_split`, `load_cities`, `kelvin_to_celsius`, listy zmiennych.
- `src/weather_mlp/daily.py` - `mask_invalid`, `daily_features`, `build_daily` (wczytanie + czyszczenie + agregacja jednego zbioru), stałe `DEFAULT_MIN_HOURS`, `STRONG_WIND_THRESHOLD`, `VALID_RANGES`, nazwy kolumn celów.
- `tests/test_io.py`, `tests/test_daily.py` - testy.

Zmienione:

- `pyproject.toml`, `uv.lock` - zależności `pandas` i `numpy`.
- `notes/project_plan.md` - odznaczone zadania etapu 1.

## Testy

`tests/test_io.py` (na małych plikach CSV tworzonych w katalogu tymczasowym):

- parsowanie znaczników czasu, sortowanie, typy kolumn, puste pola jako NaN,
- opis pogody wczytywany jako tekst,
- błąd dla nieznanej zmiennej,
- zamiana kelwinów na stopnie C (osobno i w `load_split`),
- identyfikatory miast w kolejności z pliku i nazwy kolumn,
- na prawdziwych danych (pomijany, gdy brak `data/`): wszystkie zmienne mają te same znaczniki czasu i miasta, zgodne z `city_attributes.csv`.

`tests/test_daily.py` (na syntetycznych danych godzinowych):

- kolumny i indeks (miasto, data) wyniku,
- średnia, minimum i maksimum temperatury dla dnia,
- próg silnego wiatru włącznie ($\geq 6$ m/s),
- dni z liczbą pomiarów poniżej `min_hours` mają NaN tylko dla zmiennej z brakami, granica `min_hours` włącznie,
- brak danych o wietrze daje brak celu `strong_wind`,
- niepełny pierwszy dzień (dane od 12:00) jest odrzucany,
- cykliczne kodowanie kierunku (350 i 10 stopni dają średni kierunek na północ, a nie na południe),
- błąd przy brakującej zmiennej,
- `mask_invalid` usuwa wartości spoza zakresu i nie zmienia zmiennych bez zakresu.

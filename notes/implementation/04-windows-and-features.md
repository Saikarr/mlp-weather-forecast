# 04 - windows-and-features

## Zakres

Zamiana tabeli dziennej na dane gotowe dla sieci: podział chronologiczny, okna `I I I X O` i kodowanie cech oraz celów. Dodatkowo z planu usunięty został etap prezentacji (na zajęciach prezentujemy sam raport).

Okna:

- Podział po datach na train, val i test. Okno należy do zbioru tylko wtedy, gdy wszystkie 5 dni leży w jego zakresie, więc zbiory nie mają wspólnych dni.
- Okno to para (miasto, data dnia `O`), a nie tablica wartości. Wszystkie warianty kodowania działają więc na dokładnie tym samym zbiorze okien.
- Dzień `X` nie musi być kompletny. Gdy ma być celem pomocniczym, można tego zażądać (`skipped_columns`).
- Liczba okien jest zgodna z EDA: train 37 237, val 12 498, test 12 479.

Kodowanie (wybierane w `FeatureConfig`):

- agregacja okna: `flatten` (27 wejść pogodowych), `mean_trend` (18), `mean` (9), `blocks` (3 dni x 9 cech),
- normalizacja: brak, min-max, standaryzacja globalna, standaryzacja per miasto,
- miasto: brak, one-hot (36), standaryzowane współrzędne (2),
- dzień roku dnia `O`: $\sin$ i $\cos$,
- cel temperatury: wartość standaryzowana globalnie, zmiana względem ostatniego dnia wejściowego, wartość standaryzowana per miasto,
- cel wiatru: 0 lub 1,
- wybór podzbioru zmiennych wejściowych (zadanie opcjonalne).

Szczegóły, które warto znać:

- Statystyki liczymy na oknach treningowych, po agregacji. Dla `flatten` i `blocks` wszystkie dni mają wspólne statystyki zmiennej, a dla `mean_trend` średnia i trend mają osobne, więc trend też ma jednostkową wariancję.
- Zmiana temperatury (`delta`) jest dodatkowo standaryzowana, żeby skala celu była taka sama w każdym wariancie.
- Każde kodowanie temperatury jest zapisane jako przesunięcie i skala dla każdego okna, więc odwrócenie do stopni C to jeden wzór dla wszystkich wariantów. Tę samą skalę wykorzysta później parametr $\delta$ funkcji Hubera.
- `build_datasets` zwraca tablice NumPy `float32`. Zamiana na tensory PyTorch jest przeniesiona do etapu 7, bo `torch` dodajemy dopiero w etapie 6.

## Kontrola na prawdziwych danych

Regresja liniowa (najmniejsze kwadraty) na zakodowanych cechach, odsetek trafień na val. To kontrola poprawności kodowania, a nie eksperyment. Punkt odniesienia: persistence 50.7%.

| Wariant | Trafienia |
| --- | --- |
| konfiguracja bazowa | 53.0% |
| `mean_trend` | 51.8% |
| `mean` | 48.6% |
| wejścia per miasto, cel globalny | 41.0% |
| wejścia per miasto, cel `delta` | 52.9% |
| wejścia per miasto, cel per miasto | 54.9% |
| osobna regresja dla każdego miasta | 55.9% |

Dwa wnioski:

- Przy standaryzacji wejść per miasto i celu standaryzowanym globalnie model musi dla każdego miasta sam odtworzyć skalę temperatury. Model liniowy tego nie potrafi, a sieć może mieć z tym trudność. Wynik wariantu per miasto w E02 (H1) może więc zależeć od kodowania celu (E04, H3). Dlatego seria E02 dostała w planie i konspekcie piąty wariant: wejścia i cel temperatury per miasto. Jego punktem odniesienia jest wariant E04 z celem per miasto i wejściami standaryzowanymi globalnie.
- Osobna regresja liniowa dla każdego miasta daje 55.9%. To mocniejszy punkt odniesienia niż persistence i klimatologia.

## Pliki

Nowe:

- `src/weather_mlp/windows.py` - zakresy dat zbiorów, `split_labels`, `day_values` (wartości z wybranego dnia okna), `build_windows`, `split_windows`.
- `src/weather_mlp/features.py` - `FeatureConfig`, `Scaler`, `FeatureEncoder`, `Dataset`, `encode_day_of_year`, `build_datasets`.
- `tests/test_windows.py`, `tests/test_features.py` - testy.

Zmienione:

- `src/weather_mlp/daily.py` - `build_all_daily`: jedna tabela dzienna z plików train i test.
- `scripts/eda.py` - używa `windows.py` zamiast własnej kopii podziału i okien. Wykresy i tabele są identyczne jak wcześniej.
- `README.md` - opis podziału, okien i kodowania.
- `notes/project_plan.md` - odznaczony etap 4, usunięty etap prezentacji, zamiana na tensory w etapie 7, piąty wariant E02.
- `docs/outline/outline.tex`, `docs/outline/outline.pdf` - piąty wariant E02 i wyjątek od zasady jednego czynnika w protokole.
- `notes/project_description.md`, `.gitignore` - usunięte wzmianki o prezentacji.

## Testy

`tests/test_windows.py`:

- przesunięcia dni: wejścia to dni 4, 3 i 2 przed dniem `O`, dzień `X` jest pomijany,
- odrzucanie okien z brakującym wejściem lub celem, także gdy dnia w ogóle nie ma w tabeli,
- dzień `X` wymagany tylko na żądanie,
- żadne okno nie przekracza granicy zbiorów, a zbiory nie mają wspólnych dni,
- wartości z różnych miast się nie mieszają,
- liczba okien na prawdziwych danych (pomijany, gdy nie ma danych).

`tests/test_features.py`:

- wymiary wejść dla każdej agregacji i każdego kodowania miasta,
- kolejność dni w `flatten`, zgodność `blocks` z `flatten`, wartości średniej i trendu,
- wejścia nie zależą od dni `X` i `O`,
- statystyki pochodzą tylko z train (zmiana danych val i test ich nie zmienia),
- średnia 0 i wariancja 1 po standaryzacji (globalnie i per miasto), zakres 0 - 1 dla min-max,
- odwracalność każdego kodowania temperatury i definicja `delta`,
- one-hot, cykliczność dnia roku, wybór zmiennych, zapis statystyk do JSON,
- błędy: niekompletne okno, miasto bez okien treningowych, nieznane miasto, zła konfiguracja, brak dopasowania.

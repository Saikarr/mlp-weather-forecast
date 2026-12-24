# 06 - mlp-model

## Zakres

Wszystkie architektury sieci potrzebne w eksperymentach. Uczenie powstanie w następnym etapie.

Modele (`models.py`):

- `MLP` - dowolna liczba warstw ukrytych z ReLU i liniowe wyjście. Bez warstw ukrytych to model liniowy (regresja liniowa lub logistyczna).
- `DayBlockMLP` - jeden mały enkoder o wspólnych wagach czyta osobno każdy z trzech dni, a jego wyjścia razem z miastem i datą trafiają do głowicy (H5).
- `MultiTaskMLP` - wspólne warstwy ukryte i dwie głowice: temperatura i logit silnego wiatru (H8).
- `TwoStageMLP` - pierwsza sieć przewiduje wybrane wartości dnia `X`, druga przewiduje dzień `O` z tych samych wejść i z tej predykcji (H7). Obsługuje trzy warianty: uczenie łączne, zamrożoną pierwszą sieć (`freeze_first`) i wariant diagnostyczny z prawdziwymi wartościami dnia `X`.

Zasady:

- Sieci są złożone tylko z `nn.Linear` i własnego `forward`. `nn.ModuleList` służy wyłącznie do przechowywania warstw.
- Wszystkie modele przyjmują te same dwa wejścia (`weather`, `static`) i zwracają tablicę z jednym wierszem na okno, więc pętla uczenia będzie wspólna.
- Wyjście dla wiatru to logit. Sigmoid pojawi się w funkcji kosztu i przy przeliczaniu na prawdopodobieństwo.
- Wagi inicjalizujemy metodą He: odchylenie $\sqrt{2/n}$ dla warstw z ReLU i $\sqrt{1/n}$ dla warstwy wyjściowej, która nie ma ReLU. Biasy startują od zera.

Zadania opcjonalne (inne funkcje aktywacji i inne inicjalizacje) nie są zrobione.

## Liczba parametrów

| Model | Rozmiary | Parametry |
| --- | --- | --- |
| liniowy | 65 - 1 | 66 |
| `MLP` (baza) | 65 - 64 - 64 - 1 | 8449 |
| `DayBlockMLP` | enkoder 16 - 8, głowica 64 - 64 | 8553 |
| `DayBlockMLP` | enkoder 16 - 4, głowica 64 - 64 | 7717 |
| `MultiTaskMLP` | wspólne 64 - 64, głowice bez warstw ukrytych | 8514 |
| `TwoStageMLP` | po jednej warstwie 64 w każdej sieci, 2 wartości dnia `X` | 8771 |

Bloki dni z opisem 8 liczb na dzień nie są mniejsze od MLP z taką samą głowicą. Głowica dostaje 24 liczby zamiast 27 cech pogodowych, co oszczędza 192 wagi, a enkoder dodaje 296 parametrów. H5 mówi o mniejszej liczbie parametrów, więc w E05 opis dnia musi być krótszy, np. 4 liczby.

## Kontrola na prawdziwych danych

- `MLP` bez warstw ukrytych z wagami z metody najmniejszych kwadratów daje na val 53.0% trafień, czyli dokładnie tyle, ile regresja liniowa z etapu 4. Dane, model i odwracanie kodowania są więc zgodne.
- Każda architektura uczy się na pamięć próbki 256 okien (koszt spada poniżej 0.0001). To test, że gradient dociera wszędzie, a nie wynik.

## Pliki

Nowe:

- `src/weather_mlp/models.py` - modele i `count_parameters`.
- `tests/test_models.py` - testy.

Zmienione:

- `src/weather_mlp/reproducibility.py` - wersja PyTorch w metadanych.
- `tests/test_experiment.py` - sprawdzenie listy zapisywanych pakietów.
- `pyproject.toml`, `uv.lock` - zależność `torch`.
- `README.md` - opis modeli.
- `notes/project_plan.md` - odznaczony etap 6, uwaga do E05, zadanie dla etapu 7 (cele dnia `X`).

## Testy

`tests/test_models.py`:

- wymiary wyjść wszystkich modeli i ręcznie policzony przykład małej sieci,
- model bez warstw ukrytych jest liniowy,
- liczba parametrów policzona ręcznie dla każdej architektury,
- użyte są tylko `nn.Linear`, `nn.ModuleList` i własne klasy,
- odchylenie wag zgodne z metodą He, zerowe biasy, te same wagi dla tego samego seeda,
- `DayBlockMLP`: ten sam enkoder dostaje kolejno każdy dzień, kolejność dni ma znaczenie, złe wymiary wejścia kończą się błędem,
- `MultiTaskMLP`: koszt temperatury uczy warstwy wspólne i własną głowicę, a nie głowicę wiatru,
- `TwoStageMLP`: druga sieć dostaje predykcję dnia `X`, w uczeniu łącznym gradient dociera do pierwszej sieci, a po zamrożeniu nie,
- każdy parametr każdego modelu dostaje gradient.

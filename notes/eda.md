# Analiza eksploracyjna danych (EDA) - wnioski

Skrypt: `scripts/eda.py`. Wykresy: `docs/outline/figures/`, tabele: `docs/outline/tables/`.

```
uv run python scripts/eda.py
```

## Ustalenia dotyczące danych

- **Czas:** znaczniki czasu są w UTC. Maksimum dobowe temperatury wypada ok. 22-23 UTC na zachodnim wybrzeżu USA, ok. 19-20 UTC na wschodnim i ok. 11-12 UTC w Izraelu, czyli ok. 14-15 czasu lokalnego. Oś czasu jest kompletna: co godzinę, bez duplikatów i bez przerw.
- **Definicja doby: UTC (decyzja).** Doba w czasie lokalnym zmieniłaby cele i cechy, a więc i uczenie, a nie tylko prezentację wyników. Wszystkie miasta mają wspólne granice doby. W raporcie trzeba zaznaczyć, że np. dla Los Angeles doba to 16:00 - 16:00 czasu lokalnego.
- **Podział:** train 01.10.2012 - 30.11.2015, val 01.12.2015 - 30.11.2016, test 01.12.2016 - 30.11.2017.

## Reguły czyszczenia (zaimplementowane w `src/weather_mlp/cleaning.py`)

Wszystkie reguły tylko oznaczają wartości jako brakujące, niczego nie uzupełniają. Kolejność stosowania:

1. **Zamrożone rekordy.** Jeśli temperatura ma identyczną wartość przez $\geq 6$ kolejnych godzin, wszystkie zmienne danego miasta w tych godzinach są oznaczane jako brak. Temperatura jest podawana z dokładnością do setnych części kelwina, więc taka seria oznacza lukę wypełnioną kopią ostatniego rekordu. W tych godzinach pozostałe zmienne też są stałe w 97 - 99% przypadków (w innych godzinach w 38 - 76%). Najdłuższe serie: Beersheba 1069 h (ok. 45 dni od 06.11.2013), Jerusalem 798 h, Haifa 601 h, Nahariyya 600 h. Usuwa ok. 21 tys. godzin w train (1.6%), 2 tys. w val i 0.4 tys. w test, czyli ok. 2% dni i ok. 4% okien.
2. **Zakresy wartości.** Ciśnienie poza 950 - 1060 hPa jest oznaczane jako brak. Usuwa epizody ciśnienia mierzonego na poziomie stacji (ok. 820 - 850 hPa) w miastach położonych wysoko (Denver, Albuquerque, Las Vegas) i wiszące wartości 1090 - 1100 hPa w Vancouver (2013 - 2014). Najniższe wartości w miastach nadmorskich (np. New York 959 hPa) pozostają. Pozostałe zakresy są szerokie i w praktyce niczego nie usuwają: temperatura od -90 do 60 stopni C, wilgotność 0 - 100%, wiatr 0 - 60 m/s, kierunek 0 - 360 stopni.
3. **Pojedyncze skoki wiatru.** Godzina, w której prędkość przewyższa obie sąsiednie o $\geq 10$ m/s (np. 2, 41, 1), jest oznaczana jako brak. Ok. 140 godzin. Prawie każda z nich fałszywie tworzyłaby dzień z silnym wiatrem. Długotrwałe silne wiatry (np. huragan Sandy w New Yorku 30.10.2012) nie są usuwane.
4. **Pojedyncze skoki temperatury.** Godzina różniąca się o więcej niż 10 stopni C od obu sąsiadów, którzy różnią się między sobą o mniej niż 5 stopni, jest oznaczana jako brak. Ok. 120 godzin.

## Agregacja dzienna

- **`min_hours = 18` (decyzja).** Zmienna jest ważna w danym dniu, jeśli ma co najmniej 18 ważnych pomiarów godzinowych. 65 640 dni (ok. 97%) ma komplet 24 godzin, ok. 740 dni ma 18 - 23 godziny, ok. 700 dni ma 1 - 17 godzin, a 851 dni nie ma żadnego pomiaru (te dwie ostatnie grupy są odrzucane).
- **Kierunek wiatru.** Przy prędkości 0 m/s kierunek wynosi w danych zwykle 0 stopni (ok. 44 tys. z 119 tys. godzin bez wiatru), co przesuwałoby średni kierunek w stronę północy. Godziny bez wiatru wnoszą wektor zerowy do średnich $\sin$ i $\cos$.
- **Brakujące dni:** występują głównie w okresach 10.2012 - 01.2013 i 10.2013 - 01.2014 (zamrożone rekordy, brak wilgotności), a także w 10 - 11.2017 (dane 10 miast kończą się 28.10.2017: Vancouver, San Francisco, Miami, New York i 6 miast Izraela).

## Liczba okien `I I I X O`

Okno jest ważne, gdy 3 dni wejściowe mają wszystkie cechy, dzień `O` ma oba cele, a wszystkie 5 dni leży w tym samym zbiorze.

| Zbiór | Okna | Udział dni z silnym wiatrem |
| --- | --- | --- |
| train | 37 237 | 37.5% |
| val | 12 498 | 50.1% |
| test | 12 479 | 56.9% |

## Cele

- **Temperatura:** rozkład średniej dobowej jest podobny we wszystkich zbiorach (zakres ok. -25 do 40 stopni C). Wyraźny cykl roczny i duże różnice klimatyczne między miastami (średnie miesięczne: Miami od ok. 21 do 29 stopni C, Minneapolis od ok. -9 do 22 stopni C).
- **Silny wiatr:** udział dni z silnym wiatrem rośnie w czasie: 2013 - 2015 ok. 37 - 39%, 2016 ok. 50%, 2017 ok. 57%. Wzrost obejmuje większość miast i wszystkie miesiące, a średnia prędkość wiatru rośnie z ok. 2.4 do 3.2 m/s. Wzrost nie jest stopniowy: między czerwcem a lipcem 2015 udział skacze z 25% do 56%, a dni z wiatrem stale poniżej 2.5 m/s spadają z 23% do poniżej 1%. Podobne skoki są w 2013 i 2014. To najpewniej zmiana w źródle danych, a nie w klimacie. Wynika z tego przesunięcie rozkładu klas między train a val i test. AUC nie zależy od udziału klas, ale kalibracja prawdopodobieństw będzie gorsza. Trzeba to opisać w raporcie. Duże różnice między miastami: od ok. 10% (Beersheba) do ok. 70% (Montreal, Toronto).

## Autokorelacja (train, średnia po miastach)

| Przesunięcie [dni] | Temperatura | Anomalia temperatury | Silny wiatr |
| --- | --- | --- | --- |
| 1 | 0.94 | 0.73 | 0.39 |
| 2 | 0.88 | 0.44 | 0.25 |
| 3 | 0.85 | 0.28 | 0.22 |

Anomalia to temperatura minus klimatologia (średnia dla miasta i dnia roku, wygładzona). Ostatni dzień wejściowy jest 2 dni przed dniem `O`. Wysoka autokorelacja samej temperatury wynika głównie z sezonowości. Pominięcie dnia `X` mocno obniża informację o anomalii (z 0.73 do 0.44). Wiatr jest słabo przewidywalny z poprzednich dni.

## Proste predyktory odniesienia

| Predyktor | val | test |
| --- | --- | --- |
| Temperatura: persistence (ostatni dzień `I`), odsetek trafień / MAE | 50.7% / 2.77 | 50.3% / 2.94 |
| Temperatura: klimatologia (miasto, dzień roku), odsetek trafień / MAE | 42.3% / 3.12 | 44.9% / 3.11 |
| Wiatr: persistence (maks. prędkość w dniach `I`), AUC | 0.674 | 0.654 |
| Wiatr: klimatologia (miasto, miesiąc), AUC | 0.676 | 0.689 |

To dolna granica, którą sieć MLP powinna wyraźnie przekroczyć. Formalne baseline'y powstaną w etapie 5.

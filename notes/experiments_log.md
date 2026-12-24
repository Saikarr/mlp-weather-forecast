# Dziennik eksperymentów

Wszystkie wyniki pochodzą ze zbioru walidacyjnego (12 498 okien, 12.2015 - 11.2016) i są podane jako średnia $\pm$ odchylenie standardowe z 5 seedów (0 - 4). Zbiór testowy oceniamy tylko dla predyktorów odniesienia (E00). Różnice mniejsze niż rozrzut między seedami uznajemy za nieistotne.

Konfiguracja bazowa (`configs/base_temp.toml`, `configs/base_wind.toml`) jest taka sama we wszystkich seriach. Najlepsze warianty połączymy dopiero przy modelu końcowym.

Odtworzenie wyników serii:

```
uv run python scripts/run_experiment.py --config configs/experiments/<seria>.toml --workers 4
uv run python scripts/summarize_results.py <seria>
uv run python scripts/make_plots.py <seria> --reference e00_baselines
```

Serię E00 uruchamia `scripts/run_baselines.py`. Commity podane przy seriach pochodzą z branchy, więc po squash merge są widoczne w odpowiednim PR, a nie w historii `main`.

---

## Podsumowanie wyników częściowych (E00, E01, E02, E04)

| Hipoteza | Seria | Wynik |
| --- | --- | --- |
| H4: MAE i Huber dają więcej trafień niż MSE | E01 | potwierdzona (+1.1 do +1.3 pp. dla MAE i $\delta \leq 2$), ale bez spodziewanego wzrostu RMSE |
| H1: standaryzacja per miasto jest lepsza niż globalna | E02 | potwierdzona częściowo: tylko dla temperatury i tylko razem z celem per miasto (+0.9 pp.) |
| H3: przewidywanie zmiany jest lepsze niż wartości bezwzględnej | E04 | potwierdzona (+1.1 pp.) |

Wstępne wnioski:

- Sieć bazowa pokonuje predyktory odniesienia: 53.5% trafień wobec 52.8% regresji liniowej i AUC 0.739 wobec 0.722 regresji logistycznej.
- Dla temperatury trzy różne zmiany (funkcja kosztu, cel jako zmiana, wejścia i cel per miasto) dają podobny zysk, do ok. 54.6 - 54.9% trafień. Nie wiemy jeszcze, czy te zyski się sumują. Sprawdzimy to przy modelu końcowym.
- Dla wiatru żadna normalizacja nie jest lepsza od bazowej standaryzacji globalnej.
- Regresja liniowa dopasowana osobno do każdego miasta (36 modeli, jednorazowe sprawdzenie poza seriami) daje 55.9% trafień, czyli wciąż więcej niż każdy z tych wariantów.

Ograniczenia: wszystkie porównania dotyczą jednego roku walidacyjnego, a odchylenie między seedami nie obejmuje tego, że inny rok mógłby dać inne różnice. Na tym samym zbiorze działa też early stopping.

---

## E00. Predyktory odniesienia

- **Data:** 2026-12-24, **commit:** `704051b` (PR #12)
- **Hipoteza:** brak, punkt odniesienia.
- **Konfiguracja:** persistence, klimatologia oraz modele liniowe, czyli sieci bez warstw ukrytych (Adam, lr = $10^{-3}$, 5 seedów).

| Predyktor | Trafienia val [%] | Trafienia test [%] | AUC val | AUC test |
| --- | --- | --- | --- | --- |
| persistence | 50.7 | 50.3 | 0.674 | 0.654 |
| klimatologia | 42.3 | 44.9 | 0.676 | 0.689 |
| model liniowy / logistyczny | 52.8 $\pm$ 0.3 | 52.3 $\pm$ 0.2 | 0.722 $\pm$ 0.000 | 0.717 $\pm$ 0.000 |

**Wnioski:** najmocniejszym punktem odniesienia w obu zadaniach są modele liniowe.

---

## E01. Funkcja kosztu dla temperatury

- **Data:** 2026-12-24, **commit:** `704051b` (PR #12)
- **Hipoteza:** H4, MAE i Huber dają więcej trafień niż MSE, kosztem nieco wyższego RMSE.
- **Konfiguracja:** `configs/experiments/e01_losses.toml`, zmienia się tylko funkcja kosztu. Próg $\delta$ w stopniach C.

| Koszt | Trafienia [%] | MAE | RMSE | Bias |
| --- | --- | --- | --- | --- |
| MSE (baza) | 53.5 $\pm$ 0.3 | 2.43 $\pm$ 0.01 | 3.27 $\pm$ 0.02 | -0.49 $\pm$ 0.06 |
| Huber, $\delta = 8$ | 53.8 $\pm$ 0.5 | 2.42 $\pm$ 0.01 | 3.26 $\pm$ 0.02 | -0.43 $\pm$ 0.09 |
| Huber, $\delta = 4$ | 54.5 $\pm$ 0.4 | 2.39 $\pm$ 0.01 | 3.23 $\pm$ 0.01 | -0.35 $\pm$ 0.10 |
| Huber, $\delta = 2$ | 54.7 $\pm$ 0.3 | 2.38 $\pm$ 0.01 | 3.22 $\pm$ 0.01 | -0.32 $\pm$ 0.12 |
| Huber, $\delta = 1$ | 54.8 $\pm$ 0.3 | 2.38 $\pm$ 0.01 | 3.22 $\pm$ 0.01 | -0.30 $\pm$ 0.05 |
| Huber, $\delta = 0.5$ | 54.9 $\pm$ 0.3 | 2.37 $\pm$ 0.01 | 3.22 $\pm$ 0.01 | -0.28 $\pm$ 0.05 |
| MAE | 54.8 $\pm$ 0.2 | 2.38 $\pm$ 0.00 | 3.22 $\pm$ 0.01 | -0.27 $\pm$ 0.04 |

**Wnioski:**

- Główna część H4 jest potwierdzona. MAE i Huber z $\delta \leq 2$ dają o 1.1 - 1.3 pp. więcej trafień niż MSE, dla każdego z 5 seedów. Im mniejszy próg, tym lepiej, ale poniżej 2 stopni różnice mieszczą się w rozrzucie.
- Huber z $\delta = 8$ nie różni się istotnie od MSE. Prawie wszystkie błędy są mniejsze niż ten próg, więc obie funkcje działają podobnie.
- Spodziewany koszt, czyli wyższe RMSE, nie wystąpił. RMSE na val jest nawet niższe (3.22 wobec 3.27). Na train jest odwrotnie (MSE 3.04, MAE 3.11), więc sieć z MSE lepiej dopasowuje się do dużych błędów w danych uczących, ale nie przenosi się to na nowe dane. Część różnicy wynika też z mniejszego biasu.

---

## E02. Normalizacja wejść

- **Data:** 2026-12-24, **commit:** `704051b` (PR #12)
- **Hipoteza:** H1, standaryzacja per miasto daje więcej trafień niż globalna.
- **Konfiguracja:** `configs/experiments/e02_normalization.toml`. Zmienia się tylko normalizacja wejść, a w ostatnim wariancie dodatkowo cel temperatury jest standaryzowany per miasto.

| Normalizacja wejść | Trafienia [%] | RMSE | AUC |
| --- | --- | --- | --- |
| brak | 52.1 $\pm$ 1.3 | 3.31 $\pm$ 0.09 | 0.720 $\pm$ 0.006 |
| min-max | 54.6 $\pm$ 0.6 | 3.22 $\pm$ 0.01 | 0.730 $\pm$ 0.002 |
| standaryzacja globalna (baza) | 53.5 $\pm$ 0.3 | 3.27 $\pm$ 0.02 | 0.739 $\pm$ 0.001 |
| standaryzacja per miasto | 52.7 $\pm$ 0.3 | 3.33 $\pm$ 0.01 | 0.733 $\pm$ 0.003 |
| standaryzacja per miasto, cel per miasto | 54.6 $\pm$ 0.3 | 3.26 $\pm$ 0.02 | - |

Porównanie dla celu per miasto (różni się tylko normalizacja wejść):

| Wejścia | Trafienia [%] | RMSE |
| --- | --- | --- |
| globalnie (E04, `per_city`) | 53.7 $\pm$ 0.4 | 3.30 $\pm$ 0.03 |
| per miasto (E02, `per_city_target`) | 54.6 $\pm$ 0.3 | 3.26 $\pm$ 0.02 |

**Wnioski:**

- H1 jest potwierdzona częściowo. Same wejścia per miasto szkodzą: -0.8 pp. trafień i -0.006 AUC. Gdy cel temperatury też jest per miasto, wejścia per miasto dają o 0.9 pp. więcej trafień niż wejścia globalne.
- Prawdopodobna przyczyna: standaryzacja per miasto usuwa z wejść poziom temperatury danego miasta. Przy celu globalnym sieć musi go odtworzyć z kodu miasta. Przy celu per miasto nie jest to potrzebne. Podobnie dla wiatru: próg 6 m/s jest bezwzględny, więc informacja o poziomie wiatru w mieście jest potrzebna.
- Bez normalizacji uczenie jest niestabilne (rozrzut 1.3 pp., najlepsza epoka średnio 102) i wyniki są najsłabsze. W żadnym zadaniu sieć nie jest wtedy lepsza od modelu liniowego.
- Min-max wypada dla temperatury zaskakująco dobrze (+1.1 pp. względem bazy, ale z dużym rozrzutem), a dla wiatru gorzej (-0.009 AUC). Nie ma jednej normalizacji najlepszej dla obu zadań.

---

## E04. Kodowanie celu temperatury

- **Data:** 2026-12-24, **commit:** `704051b` (PR #12)
- **Hipoteza:** H3, przewidywanie zmiany względem ostatniego dnia wejściowego daje więcej trafień niż przewidywanie wartości bezwzględnej.
- **Konfiguracja:** `configs/experiments/e04_temperature_target.toml`, zmienia się tylko kodowanie celu.

| Cel | Trafienia [%] | RMSE | Bias | Najlepsza epoka |
| --- | --- | --- | --- | --- |
| wartość, standaryzacja globalna (baza) | 53.5 $\pm$ 0.3 | 3.27 $\pm$ 0.02 | -0.49 $\pm$ 0.06 | 28 |
| zmiana względem ostatniego dnia `I` | 54.6 $\pm$ 0.5 | 3.22 $\pm$ 0.01 | -0.41 $\pm$ 0.04 | 13 |
| wartość, standaryzacja per miasto | 53.7 $\pm$ 0.4 | 3.30 $\pm$ 0.03 | -0.58 $\pm$ 0.03 | 45 |

**Wnioski:**

- H3 jest potwierdzona. Przewidywanie zmiany daje o 1.1 pp. więcej trafień (dla każdego z 5 seedów), niższe RMSE, a najlepsza epoka przychodzi dwa razy wcześniej.
- Prawdopodobna przyczyna: sieć startuje w przybliżeniu od prognozy persistence i uczy się tylko poprawki, zamiast odtwarzać cały poziom temperatury.
- Sam cel per miasto, przy wejściach globalnych, nie zmienia wyniku istotnie. Pomaga dopiero razem z wejściami per miasto (E02).

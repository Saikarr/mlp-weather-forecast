# Dziennik eksperymentów

Wyniki serii pochodzą ze zbioru walidacyjnego (12 498 okien, 12.2015 - 11.2016) i są podane jako średnia $\pm$ odchylenie standardowe z 5 seedów (0 - 4), a w E08 i E16 z 20 seedów (0 - 19). Na zbiorze testowym oceniliśmy tylko predyktory odniesienia (E00) i, jeden raz, model końcowy (wpis "Model końcowy", a po nim analiza błędów). Różnice mniejsze niż rozrzut między seedami uznajemy za nieistotne.

Konfiguracja bazowa (`configs/base_temp.toml`, `configs/base_wind.toml`) jest taka sama we wszystkich seriach E00 - E08. Najlepsze warianty łączy seria E16.

Odtworzenie wyników serii:

```
uv run python scripts/run_experiment.py --config configs/experiments/<seria>.toml --workers 4
uv run python scripts/summarize_results.py <seria>
uv run python scripts/make_plots.py <seria> --reference e00_baselines
```

Serię E00 uruchamia `scripts/run_baselines.py`. Commity podane przy seriach pochodzą z branchy, więc po squash merge są widoczne w odpowiednim PR, a nie w historii `main`.

---

## Podsumowanie (E00 - E08)

Różnice trafień dla H1 - H7 pochodzą z porównań na 20 seedach (E08), a tam, gdzie ich nie było, z 5 seedów danej serii.

| Hipoteza | Seria | Wynik |
| --- | --- | --- |
| H1: standaryzacja per miasto jest lepsza niż globalna | E02 | potwierdzona częściowo: tylko dla temperatury i tylko razem z celem per miasto (+1.0 pp.) |
| H2: kod miasta pomaga, a współrzędne dorównują one-hot | E03 | potwierdzona częściowo: one-hot pomaga (+1.3 pp., +0.017 AUC), ale współrzędne są od niego słabsze (-0.8 pp., -0.015 AUC) |
| H3: przewidywanie zmiany jest lepsze niż wartości bezwzględnej | E04 | potwierdzona (+1.2 pp.) |
| H4: MAE i Huber dają więcej trafień niż MSE | E01 | potwierdzona (+1.3 pp. dla MAE), ale bez spodziewanego wzrostu RMSE |
| H5: bloki dni nie są gorsze, a mają mniej parametrów | E05 | niepotwierdzona: przy mniejszej liczbie parametrów wynik jest gorszy w obu zadaniach (-0.7 pp., -0.008 AUC) |
| H6: średnia i trend wystarczają, a sama średnia nie | E05 | potwierdzona dla temperatury (-0.3 pp. wobec -3.3 pp.). Dla wiatru trend nie ma znaczenia |
| H7: predykcja dnia `X` nie poprawia istotnie wyniku | E06, E08 | niepotwierdzona: poprawa jest mała, ale powtarzalna (+0.6 pp., dla wiatru najwyżej +0.002 AUC). To ok. 4% tego, co dałaby znajomość prawdziwego dnia `X` |
| H8: wspólny model dorównuje osobnym | E07 | potwierdzona dla $\lambda = 0.3$, przy połowie parametrów. Wiatr się nie poprawia |
| H9: rozrzut między seedami jest mniejszy niż różnice między wariantami | E08 | potwierdzona, ale 5 seedów nie rozstrzyga różnic mniejszych niż ok. 0.7 pp. |

Wnioski:

- Sieć bazowa pokonuje predyktory odniesienia: 53.5% trafień wobec 52.8% regresji liniowej i AUC 0.739 wobec 0.722 regresji logistycznej.
- Dla temperatury zysk dają: funkcja kosztu (MAE), cel jako zmiana, wejścia i cel per miasto (po 1.0 - 1.3 pp.) oraz dodatkowe uczenie na dniu `X` (0.6 pp.). Zyski z MAE, celu jako zmiana i dnia `X` prawie w całości się sumują, a skale per miasto nic do nich nie dodają (E16).
- Dla wiatru żaden wariant nie jest wyraźnie lepszy od bazowego. Najlepsze kończą przy AUC 0.739 - 0.741.
- Pominięcie dnia `X` kosztuje ok. 17 pp. trafień i 0.06 AUC. To wielokrotnie więcej niż jakakolwiek różnica między naszymi wariantami.
- Regresja liniowa dopasowana osobno do każdego miasta (36 modeli, jednorazowe sprawdzenie poza seriami) daje 55.9% trafień, czyli więcej niż każda z tych zmian osobno. Pokonuje ją dopiero ich połączenie.
- Model końcowy daje na zbiorze testowym 57.9% trafień i AUC 0.740 (wpis "Model końcowy").

Ograniczenia: wszystkie porównania dotyczą jednego roku walidacyjnego, a odchylenie między seedami nie obejmuje tego, że inny rok mógłby dać inne różnice. Na tym samym zbiorze działa też early stopping.

---

## Współczynnik uczenia konfiguracji bazowej

- **Data:** 2026-12-24, **commit:** `4ec2e88` (`main`), plik konfiguracyjny dodany w PR #16
- **Konfiguracja:** `configs/experiments/learning_rate.toml`, sieci bazowe z trzema współczynnikami uczenia, 5 seedów. Porównanie z prototypu powtórzone na zatwierdzonym kodzie, żeby raport opierał się na zapisanych uruchomieniach. Wyniki są takie same jak wtedy.

| lr | Trafienia [%] | AUC | Najlepsza epoka (temperatura / wiatr) |
| --- | --- | --- | --- |
| $10^{-3}$ | 53.7 $\pm$ 0.7 | 0.739 $\pm$ 0.003 | 12 / 6 |
| $3 \cdot 10^{-4}$ (baza) | 53.5 $\pm$ 0.3 | 0.739 $\pm$ 0.001 | 28 / 16 |
| $10^{-4}$ | 53.5 $\pm$ 0.4 | 0.739 $\pm$ 0.001 | 62 / 49 |

**Wnioski:** średnie są takie same w granicach rozrzutu. Zostaje $3 \cdot 10^{-4}$: rozrzut jest o połowę mniejszy niż przy $10^{-3}$, a uczenie ponad dwa razy krótsze niż przy $10^{-4}$.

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

## E03. Kodowanie miasta

- **Data:** 2026-12-24, **commit:** `1822825` (PR #13)
- **Hipoteza:** H2, jawny kod miasta poprawia wyniki, a współrzędne geograficzne dorównują one-hot przy mniejszej liczbie wejść.
- **Konfiguracja:** `configs/experiments/e03_city_encoding.toml`, zmienia się tylko kod miasta.

| Kod miasta | Wejścia miasta | Parametry | Trafienia [%] | RMSE | AUC |
| --- | --- | --- | --- | --- | --- |
| brak | 0 | 6145 | 52.3 $\pm$ 0.5 | 3.34 $\pm$ 0.01 | 0.722 $\pm$ 0.001 |
| współrzędne | 2 | 6273 | 52.9 $\pm$ 0.7 | 3.30 $\pm$ 0.01 | 0.724 $\pm$ 0.003 |
| one-hot (baza) | 36 | 8449 | 53.5 $\pm$ 0.3 | 3.27 $\pm$ 0.02 | 0.739 $\pm$ 0.001 |

**Wnioski:**

- Pierwsza część H2 jest potwierdzona. One-hot daje o 1.3 pp. więcej trafień i o 0.017 wyższe AUC niż brak kodu, dla każdego z 5 seedów. Bez kodu miasta sieć nie jest lepsza od modeli liniowych, które go dostają.
- Druga część nie jest potwierdzona. Współrzędne są słabsze od one-hot w obu zadaniach: o 0.6 pp. trafień (0.8 pp. na 20 seedach, E08) i o 0.015 AUC. Dla wiatru nie dają prawie nic.
- Prawdopodobna przyczyna: wietrzność nie zmienia się płynnie z położeniem. Udział dni z silnym wiatrem w train jest słabo powiązany z udziałem w najbliższym mieście (korelacja 0.38), np. w Ejlacie to 62%, a w Beer Szewie, 190 km dalej, 12%. Dla średniej temperatury ta korelacja wynosi 0.87, więc tam współrzędne pomagają bardziej. One-hot pozwala nauczyć się osobnej poprawki dla każdego miasta.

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

---

## E05. Agregacja dni wejściowych

- **Data:** 2026-12-24, **commit:** `1822825` (PR #13)
- **Hipotezy:** H5, bloki dni o wspólnych wagach nie są gorsze od MLP, a mają mniej parametrów. H6, średnia i trend wystarczają (18 wejść zamiast 27), a sama średnia (9 wejść) wyraźnie pogarsza wyniki.
- **Konfiguracja:** `configs/experiments/e05_aggregation.toml`. Bloki dni mają enkoder 16-4 (opis dnia z 4 liczb) lub 16-8 (z 8 liczb) i taką samą głowicę jak pozostałe warianty.

| Wariant | Parametry | Trafienia [%] | RMSE | AUC |
| --- | --- | --- | --- | --- |
| wszystkie dni, `flatten` (baza) | 8449 | 53.5 $\pm$ 0.3 | 3.27 $\pm$ 0.02 | 0.739 $\pm$ 0.001 |
| średnia i trend | 7873 | 53.7 $\pm$ 0.5 | 3.30 $\pm$ 0.02 | 0.735 $\pm$ 0.003 |
| średnia | 7297 | 50.2 $\pm$ 0.6 | 3.52 $\pm$ 0.02 | 0.735 $\pm$ 0.001 |
| bloki dni 16-4 | 7717 | 52.2 $\pm$ 1.1 | 3.33 $\pm$ 0.02 | 0.731 $\pm$ 0.002 |
| bloki dni 16-8 | 8553 | 52.7 $\pm$ 1.2 | 3.30 $\pm$ 0.03 | 0.734 $\pm$ 0.003 |

**Wnioski:**

- H5 nie jest potwierdzona. Bloki 16-4, które mają o 9% mniej parametrów niż baza, są słabsze w obu zadaniach: -1.3 pp. trafień (na 20 seedach, E08, -0.7 pp. i gorsze RMSE dla 18 z nich) i -0.008 AUC. Dłuższy opis dnia (16-8) zmniejsza stratę, ale nadal nie daje lepszego wyniku niż baza, choć parametrów jest już więcej.
- Bloki mają też ok. 2 razy większy rozrzut trafień między seedami niż baza (na 20 seedach). Sprawdziliśmy, że żaden z 4 neuronów opisu dnia nie jest stale nieaktywny, więc nie to jest przyczyną. Bloki są gorsze również na train (RMSE 3.19 wobec 3.04), co wskazuje na zbyt krótki opis dnia, a nie na przeuczenie.
- H6 jest potwierdzona dla temperatury. Średnia i trend dają prawie tyle samo trafień co pełne dni (na 20 seedach -0.3 pp., nieistotnie), choć RMSE jest nieco wyższe (3.31 wobec 3.25 na 20 seedach). Sama średnia traci 3.3 pp. i spada do poziomu persistence (50.7%).
- Dla wiatru oba warianty są tak samo dobre (0.735) i tylko o 0.003 słabsze od bazy. Kierunek zmian pogody pomaga więc przewidzieć temperaturę, ale nie wiatr.

---

## E06. Dzień pośredni `X`

- **Data:** 2026-12-24, **commit:** `1822825` (PR #13)
- **Hipoteza:** H7, predykcja dnia `X` jako dodatkowe wejście nie poprawia istotnie predykcji dnia `O`. Prawdziwe wartości `X` pokazują górne ograniczenie poprawy.
- **Konfiguracja:** `configs/experiments/e06_skipped_day.toml`. Pierwsza sieć przewiduje wszystkie 9 cech dnia `X`, a druga dostaje te predykcje razem z dniami `I`. Wszystkie warianty używają okien z kompletnym dniem `X` (36 688 w train i 12 451 w val), dlatego wynik bazy różni się trochę od innych serii.

| Wariant | Parametry | Trafienia [%] | RMSE | AUC |
| --- | --- | --- | --- | --- |
| bez dnia `X` (baza) | 8449 | 53.8 $\pm$ 0.5 | 3.26 $\pm$ 0.01 | 0.739 $\pm$ 0.001 |
| pierwsza sieć zamrożona | 17994 | 54.2 $\pm$ 0.3 | 3.25 $\pm$ 0.01 | 0.741 $\pm$ 0.002 |
| uczenie łączne | 17994 | 54.2 $\pm$ 0.3 | 3.25 $\pm$ 0.02 | 0.740 $\pm$ 0.002 |
| prawdziwy dzień `X` (diagnostycznie) | 17994 | 70.7 $\pm$ 0.3 | 2.17 $\pm$ 0.01 | 0.800 $\pm$ 0.001 |

Wariant diagnostyczny nie jest dozwoloną prognozą: używa danych, których w dniu prognozy nie znamy.

**Wnioski:**

- Na 5 seedach poprawa mieści się w rozrzucie (+0.3 pp. i +0.001 AUC), co zgadzałoby się z H7. Ponieważ dla trafień była bliska granicy rozrzutu, powtórzyliśmy porównanie na 20 seedach. Ostateczna ocena H7 jest przy E08.
- Znajomość dnia `X` dałaby 70.7% trafień i AUC 0.800. Pominięcie tego dnia kosztuje więc ok. 17 pp. trafień i 0.06 AUC.

---

## E07. Wspólny model dla obu zadań

- **Data:** 2026-12-24, **commit:** `1822825` (PR #13)
- **Hipoteza:** H8, wspólny model daje wyniki porównywalne z osobnymi, a dla wiatru może je poprawić.
- **Konfiguracja:** `configs/experiments/e07_multitask.toml`. Wspólne warstwy 64-64 i dwa wyjścia, koszt $L_{temp} + \lambda L_{wind}$. Na val koszt wiatru (ok. 0.60) jest ok. 5 razy większy niż koszt temperatury (ok. 0.11), więc oba składniki są równe przy $\lambda$ ok. 0.2.

| Wariant | Parametry | Trafienia [%] | RMSE | AUC | Najlepsza epoka |
| --- | --- | --- | --- | --- | --- |
| osobne modele (baza) | 2 x 8449 | 53.5 $\pm$ 0.3 | 3.27 $\pm$ 0.02 | 0.739 $\pm$ 0.001 | 28 / 16 |
| $\lambda = 0.03$ | 8514 | 53.6 $\pm$ 0.4 | 3.27 $\pm$ 0.02 | 0.717 $\pm$ 0.006 | 30 |
| $\lambda = 0.1$ | 8514 | 53.8 $\pm$ 0.2 | 3.26 $\pm$ 0.01 | 0.730 $\pm$ 0.002 | 36 |
| $\lambda = 0.3$ | 8514 | 53.8 $\pm$ 0.2 | 3.25 $\pm$ 0.01 | 0.737 $\pm$ 0.001 | 36 |
| $\lambda = 1$ | 8514 | 53.2 $\pm$ 0.6 | 3.26 $\pm$ 0.02 | 0.739 $\pm$ 0.001 | 29 |
| $\lambda = 3$ | 8514 | 51.9 $\pm$ 0.5 | 3.33 $\pm$ 0.02 | 0.740 $\pm$ 0.001 | 20 |

**Wnioski:**

- Główna część H8 jest potwierdzona. Przy $\lambda = 0.3$ jedna sieć daje wyniki porównywalne z dwiema osobnymi (53.8% i 0.737 wobec 53.5% i 0.739), a ma o połowę mniej parametrów niż one razem.
- Poprawy dla wiatru nie ma. Najwyższe AUC (0.740 przy $\lambda = 3$) różni się od osobnego modelu o 0.001, czyli mieści się w rozrzucie.
- $\lambda$ działa jak suwak między zadaniami. Za małe zaniedbuje wiatr (przy 0.03 AUC jest niższe niż w regresji logistycznej), a za duże temperaturę (przy 3 trafień jest mniej niż w regresji liniowej).

---

## E08. Powtarzalność

- **Data:** 2026-12-24, **commity:** `1822825` (konfiguracja bazowa) i `63158ca` (pozostałe porównania) (PR #13)
- **Hipoteza:** H9, rozrzut między seedami jest mniejszy niż różnice między najlepszymi i najgorszymi wariantami w E01 - E07.
- **Konfiguracja:** 20 seedów (0 - 19) w trzech plikach z `configs/experiments/`: `e08_repeatability.toml` (konfiguracja bazowa), `e08_key_variants.toml` (warianty temperatury z E01 - E05) i `e08_skipped_day.toml` (E06 z dodatkową siecią kontrolną).

### Rozrzut konfiguracji bazowej

| Miara | Średnia | Odchylenie | Najgorszy seed | Najlepszy seed |
| --- | --- | --- | --- | --- |
| Trafienia [%] | 53.5 | 0.58 | 52.2 | 54.8 |
| RMSE | 3.25 | 0.02 | 3.30 | 3.21 |
| AUC | 0.738 | 0.0013 | 0.736 | 0.740 |

Różnica między najlepszym i najgorszym wariantem serii (średnie z 5 seedów):

| Seria | Trafienia [pp.] | AUC |
| --- | --- | --- |
| E01 funkcja kosztu | 1.3 | - |
| E02 normalizacja | 2.5 | 0.019 |
| E03 kod miasta | 1.3 | 0.017 |
| E04 cel temperatury | 1.1 | - |
| E05 agregacja | 3.5 | 0.008 |
| E06 dzień `X` (bez wariantu diagnostycznego) | 0.3 | 0.001 |
| E07 wspólny model | 1.9 | 0.022 |

### Porównania temperatury na 20 seedach

| Wariant | Trafienia [%] | RMSE | Różnica trafień [pp.] | Lepszy dla |
| --- | --- | --- | --- | --- |
| baza | 53.5 $\pm$ 0.6 | 3.25 $\pm$ 0.02 | - | - |
| MAE (H4) | 54.9 $\pm$ 0.3 | 3.21 $\pm$ 0.01 | +1.3 | 20/20 |
| cel jako zmiana (H3) | 54.7 $\pm$ 0.4 | 3.22 $\pm$ 0.02 | +1.2 | 20/20 |
| wejścia per miasto (H1) | 52.4 $\pm$ 0.4 | 3.34 $\pm$ 0.02 | -1.2 | 1/20 |
| cel per miasto (H1) | 53.5 $\pm$ 0.3 | 3.29 $\pm$ 0.02 | 0.0 | 8/20 |
| wejścia i cel per miasto (H1) | 54.5 $\pm$ 0.3 | 3.26 $\pm$ 0.03 | +1.0 | 18/20 |
| współrzędne (H2) | 52.7 $\pm$ 0.4 | 3.30 $\pm$ 0.02 | -0.8 | 1/20 |
| średnia i trend (H6) | 53.3 $\pm$ 0.5 | 3.31 $\pm$ 0.02 | -0.3 | 7/20 |
| bloki dni 16-4 (H5) | 52.9 $\pm$ 1.2 | 3.31 $\pm$ 0.04 | -0.7 | 7/20 |
| bloki dni 16-8 (H5) | 53.2 $\pm$ 0.9 | 3.30 $\pm$ 0.03 | -0.3 | 8/20 |

### Dzień `X` na 20 seedach

Sieć kontrolna ma taką samą budowę i uczy się tak samo jak w wariancie łącznym, ale jej koszt nie obejmuje dnia `X`. Pokazuje, ile daje sama większa sieć.

| Wariant | Trafienia [%] | RMSE | AUC | Lepszy od bazy dla (trafienia / AUC) |
| --- | --- | --- | --- | --- |
| bez dnia `X` (baza) | 53.5 $\pm$ 0.5 | 3.25 $\pm$ 0.02 | 0.738 $\pm$ 0.002 | - |
| sieć kontrolna | 53.7 $\pm$ 0.4 | 3.27 $\pm$ 0.02 | 0.737 $\pm$ 0.002 | 12/20 / 4/20 |
| pierwsza sieć zamrożona | 54.2 $\pm$ 0.5 | 3.25 $\pm$ 0.02 | 0.741 $\pm$ 0.002 | 16/20 / 15/20 |
| uczenie łączne | 54.1 $\pm$ 0.5 | 3.24 $\pm$ 0.02 | 0.739 $\pm$ 0.002 | 16/20 / 14/20 |

**Wnioski:**

- H9 jest potwierdzona. Odchylenie między seedami (0.58 pp. i 0.0013 AUC) jest mniejsze niż różnice w każdej serii poza E06, gdzie poprawa jest bardzo mała.
- Pojedyncze uczenie nie wystarcza do porównań: najlepszy i najgorszy seed tej samej konfiguracji różnią się o 2.7 pp., czyli bardziej niż większość wariantów.
- Pięć seedów to za mało dla małych różnic. Pierwsze 5 seedów bazy dawało odchylenie 0.33 pp. zamiast 0.58 pp. Różnica dwóch średnich z 5 seedów ma błąd standardowy ok. 0.37 pp., więc pewne są dopiero różnice od ok. 0.7 pp. Przykład: średnia i trend wypadła na 5 seedach o 0.2 pp. lepiej od bazy, a na 20 o 0.3 pp. gorzej.
- Oceny H1 - H6 się nie zmieniają. MAE, cel jako zmiana oraz wejścia i cel per miasto wygrywają prawie dla każdego seeda.
- H7 nie jest potwierdzona. Dodatkowe uczenie na dniu `X` daje małą, ale powtarzalną poprawę: o ok. 0.6 pp. trafień i najwyżej 0.002 AUC. Nie wynika ona z większej sieci, bo sieć kontrolna nie jest istotnie lepsza od bazy. Predykcja dnia `X` rzeczywiście nie wnosi nowych danych wejściowych, ale prawdziwe wartości dnia `X` są w uczeniu dodatkowym sygnałem. W praktyce zysk jest niewielki: ok. 4% z 17 pp., które dałaby znajomość tego dnia.

---

## E16. Łączenie ulepszeń temperatury

- **Data:** 2026-12-24, **commit:** `cffc58f` (PR #14)
- **Pytanie:** czy zyski z E01 (MAE), E02 (skale per miasto), E04 (cel jako zmiana) i E06 (dodatkowe uczenie na dniu `X`) się sumują?
- **Konfiguracja:** `configs/experiments/e16_combinations.toml`, pełna siatka 16 wariantów po 20 seedów: koszt (MSE, MAE) x skale i cel (4 opcje) x uczenie na dniu `X` (nie, tak, pierwsza sieć zamrożona). Wszystkie warianty mają te same okna, z kompletnym dniem `X` (36 688 na train i 12 451 na val).

Trafienia na val [%]:

| Skale wejść / cel | MSE | MAE | MSE i dzień `X` | MAE i dzień `X` |
| --- | --- | --- | --- | --- |
| globalne / wartość | 53.5 $\pm$ 0.5 | 54.9 $\pm$ 0.4 | 54.2 $\pm$ 0.5 | 55.4 $\pm$ 0.4 |
| globalne / zmiana | 54.7 $\pm$ 0.4 | 56.0 $\pm$ 0.3 | 55.1 $\pm$ 0.5 | **56.3 $\pm$ 0.3** |
| per miasto / wartość per miasto | 54.4 $\pm$ 0.4 | 55.3 $\pm$ 0.4 | 54.8 $\pm$ 0.4 | 55.7 $\pm$ 0.3 |
| per miasto / zmiana | 53.9 $\pm$ 0.5 | 55.6 $\pm$ 0.3 | 54.7 $\pm$ 0.5 | 56.0 $\pm$ 0.3 |

**Wnioski:**

- Zyski z MAE, celu jako zmiana i dnia `X` prawie w całości się sumują: razem +2.8 pp., a suma osobnych zysków to 3.2 pp. MAE daje 0.9 - 1.6 pp. w każdym zestawieniu, a dzień `X` 0.3 - 0.8 pp.
- Skale per miasto nie dodają się do celu jako zmiana: razem dają mniej niż sam cel jako zmiana. Prawdopodobnie obie zmiany robią to samo, czyli usuwają różnice poziomu temperatury między miastami.
- Uczenie na dniu `X` poprawia trafienia, ale nie RMSE.

**Wybór modelu końcowego.** Regułę ustaliliśmy przed obejrzeniem wyników: bierzemy wariant z najwyższą średnią, chyba że prostszy jest od niego słabszy o mniej niż 2 błędy standardowe różnicy.

- Temperatura: MAE, cel jako zmiana, skale globalne i uczenie na dniu `X` (56.3%). Najlepszy prostszy wariant, czyli to samo bez dnia `X`, jest słabszy o 0.34 pp. przy błędzie standardowym 0.09 pp.
- Wiatr: uczenie na dniu `X` z E08 (AUC 0.741). Prostsza sieć bazowa jest słabsza o 0.002 przy błędzie standardowym poniżej 0.001.

---

## Model końcowy: ocena na zbiorze testowym

- **Data:** 2026-12-24, **commit:** `7c70665` (PR #14)
- **Konfiguracja:** `configs/final.toml`, 20 seedów (0 - 19). Modele wybrane w E16 (temperatura) i E08 (wiatr), dla porównania konfiguracje bazowe. Ocenę na zbiorze testowym wykonaliśmy jeden raz, po ustaleniu konfiguracji.
- **Uczenie:** każda sieć uczy się dwa razy z tym samym seedem. W fazie `train` na train, z early stopping na val. W fazie `refit` od nowa na train + val, przez tyle epok, ile wyszło w fazie `train`. Prognozą końcową jest średnia predykcji 20 sieci z fazy `refit`.
- **Odtworzenie:** `uv run python scripts/evaluate_final.py --workers 5`

Obie decyzje podjęliśmy bez zbioru testowego:

- Ponowne uczenie: w próbie na latach przesuniętych o rok wstecz (konfiguracja bazowa, 10 seedów, ocena na obecnym val) dało +1.9 pp. trafień i +0.006 AUC, dla każdego seeda.
- Uśrednianie: na val średnia z 20 sieci z wcześniejszych serii była lepsza od pojedynczej sieci o ok. 2 pp. trafień i 0.007 AUC.

### Temperatura, zbiór testowy (12 479 okien)

| Model | Uczony na | Trafienia [%] | MAE | RMSE |
| --- | --- | --- | --- | --- |
| klimatologia | train | 44.9 | 3.11 | 4.22 |
| persistence | - | 50.3 | 2.94 | 4.16 |
| regresja liniowa | train | 52.3 $\pm$ 0.2 | 2.52 | 3.38 |
| regresja liniowa per miasto | train + val | 55.2 | 2.41 | 3.29 |
| sieć bazowa, pojedyncza | train + val | 54.6 $\pm$ 0.3 | 2.43 | 3.31 |
| sieć bazowa, średnia z 20 | train + val | 56.6 | 2.34 | 3.20 |
| sieć końcowa, pojedyncza | train + val | 56.5 $\pm$ 0.4 | 2.36 | 3.25 |
| **sieć końcowa, średnia z 20** | train + val | **57.9** | **2.29** | **3.17** |

### Silny wiatr, zbiór testowy

| Model | Uczony na | AUC |
| --- | --- | --- |
| persistence | - | 0.654 |
| klimatologia | train | 0.689 |
| regresja logistyczna | train | 0.717 $\pm$ 0.000 |
| sieć bazowa, pojedyncza | train + val | 0.729 $\pm$ 0.003 |
| sieć bazowa, średnia z 20 | train + val | 0.735 |
| sieć końcowa, pojedyncza | train + val | 0.732 $\pm$ 0.002 |
| **sieć końcowa, średnia z 20** | train + val | **0.740** |

### Skąd bierze się wynik

| Model | Uczenie | Trafienia val [%] | Trafienia test [%] | AUC val | AUC test |
| --- | --- | --- | --- | --- | --- |
| bazowy, pojedynczy | train | 53.5 | 53.4 | 0.738 | 0.728 |
| końcowy, pojedynczy | train | 56.3 | 55.7 | 0.740 | 0.731 |
| końcowy, pojedynczy | train + val | - | 56.5 | - | 0.732 |
| końcowy, średnia z 20 | train | 57.8 | 57.2 | 0.749 | 0.740 |
| końcowy, średnia z 20 | train + val | - | 57.9 | - | 0.740 |

Przedziały 95% różnic na zbiorze testowym (bootstrap po całych tygodniach, 1000 losowań, liczy je `scripts/make_report.py`):

| Model końcowy wobec | Trafienia [pp.] | AUC |
| --- | --- | --- |
| średniej z 20 sieci bazowych | +1.3 (0.8 do 1.8) | +0.005 (0.003 do 0.007) |
| regresji liniowej per miasto | +2.7 (1.7 do 3.7) | - |
| regresji liniowej / logistycznej (1 seed) | +5.5 (4.3 do 6.7) | +0.024 (0.017 do 0.031) |

**Wnioski:**

- Model końcowy jest najlepszy w obu zadaniach i pokonuje wszystkie punkty odniesienia, także regresję liniową per miasto, która na val wygrywała z każdą pojedynczą zmianą sieci.
- Porównanie z regresją liniową i logistyczną nie wynika tylko z większej liczby danych: model końcowy uczony wyłącznie na train też jest wyraźnie lepszy (57.2% i 0.740 wobec 52.3% i 0.717).
- Wybór modelu na val przeniósł się na test. Zysk względem konfiguracji bazowej (pojedyncze sieci, uczenie na train) to +2.2 pp. na teście wobec +2.8 pp. na val.
- Ponowne uczenie na train + val dało +0.9 pp. trafień (20/20 seedów), a dla wiatru prawie nic (+0.001 AUC). Zysk jest mniejszy niż w próbie sprzed roku. Tam ponowne uczenie zwiększało zbiór uczący o połowę, a tutaj o jedną trzecią.
- Uśrednianie 20 sieci dało +1.4 pp. trafień i +0.009 AUC. Dla wiatru to więcej niż zmiana konfiguracji (+0.003).
- Wiatr na teście wypada o ok. 0.01 AUC słabiej niż na val, a temperatura o ok. 0.7 pp. Przyczyny sprawdzi analiza błędów.

Ograniczenia: test to jeden rok, a przedziały nie obejmują różnic między latami. Regresja liniowa i logistyczna były uczone tylko na train.

---

## Analiza błędów modelu końcowego

- **Data:** 2026-12-24 (PR #15)
- **Dane:** zapisane predykcje modelu końcowego (średnia z 20 sieci, faza `refit`) na zbiorze testowym, bez ponownego uczenia. Model się nie zmienił.
- **Odtworzenie:** `uv run python scripts/analyze_errors.py`. Liczby oznaczone (*) są w podsumowaniu `results/final/errors_summary_test.csv`, które zapisuje ten sam skrypt.

"Zmiana" to różnica temperatury między ostatnim dniem wejściowym a dniem `O`. Jej średnia wartość bezwzględna jest jednocześnie błędem MAE prognozy persistence.

### Pory roku

| Pora roku | Okna | Trafienia [%] | Persistence [%] | MAE | Średnia zmiana | MAE / zmiana | AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| zima | 3009 | 45.1 | 39.7 | 3.12 | 3.89 | 0.80 | 0.710 |
| wiosna | 3297 | 53.5 | 44.7 | 2.43 | 3.30 | 0.74 | 0.744 |
| lato | 3279 | 74.3 | 65.4 | 1.44 | 1.79 | 0.80 | 0.749 |
| jesień | 2894 | 57.7 | 50.4 | 2.23 | 2.82 | 0.79 | 0.690 |

### Miasta

Pełna tabela: `docs/report/tables/final_cities_test.tex`.

- Najwięcej trafień jest w Nahariyyi (85.6%), Tel Awiwie (84.4%) i Jerozolimie (84.0%), a najmniej w Denver (38.7%), Filadelfii (39.4%) i Kansas City (39.5%).
- Model jest lepszy od persistence w każdym z 36 miast, a od regresji liniowej per miasto w 30 (*).
- AUC w pojedynczych miastach wynosi od 0.54 (Vancouver) do 0.77 (Eilat), średnio 0.66 (*).

### Wielkość zmiany temperatury

| Prawdziwa zmiana | Okna | Trafienia [%] | Średnia zmiana prawdziwa | Średnia zmiana przewidziana |
| --- | --- | --- | --- | --- |
| poniżej -10 | 250 | 6.0 | -12.5 | -5.7 |
| -10 do -6 | 620 | 19.5 | -7.6 | -3.4 |
| -6 do -4 | 734 | 28.5 | -4.9 | -2.1 |
| -4 do -2 | 1396 | 51.4 | -2.9 | -1.3 |
| -2 do 2 | 6274 | 81.1 | 0.0 | -0.1 |
| 2 do 4 | 1637 | 50.3 | 2.9 | 0.9 |
| 4 do 6 | 780 | 25.0 | 4.9 | 1.7 |
| 6 do 10 | 597 | 9.5 | 7.5 | 2.4 |
| powyżej 10 | 191 | 0.0 | 13.0 | 4.9 |

### Silny wiatr

| Zbiór | Uczenie | Udział prawdziwy [%] | Średnia prognoza [%] | Błąd kalibracji (*) | AUC | Średnie AUC w mieście (*) |
| --- | --- | --- | --- | --- | --- | --- |
| val | train | 50.1 | 48.1 | 0.023 | 0.749 | 0.690 |
| test | train | 56.9 | 51.0 | 0.059 | 0.740 | 0.657 |
| test | train + val | 56.9 | 51.5 | 0.054 | 0.740 | 0.661 |

Błąd kalibracji to średnia różnica między przewidzianym prawdopodobieństwem a prawdziwym udziałem w 10 przedziałach, ważona liczbą okien.

**Wnioski, temperatura:**

- O wyniku decyduje przede wszystkim to, jak zmienna jest pogoda, a nie to, jak dobrze sieć zna dane miasto. Korelacja MAE ze średnią zmianą temperatury w miastach to 0.996 (*). W każdej porze roku i w każdym mieście błąd jest o 14 - 27% mniejszy niż błąd persistence.
- Połowa dni jest spokojna (zmiana do 2 stopni). Wtedy model trafia w 81% przypadków, a w pozostałe dni w 35% (*).
- Model przewiduje za małe zmiany: średnio od jednej trzeciej do prawie połowy prawdziwej. To rozsądna ostrożność, a nie błąd skali: gdy przewiduje zmianę o 1 stopień, prawdziwa wynosi średnio 1.08 stopnia (*). Po prostu z trzech dni zwykle nie widać, że nadchodzi duża zmiana.
- Największe błędy (15 - 16 stopni) to nagłe, przeważnie zimowe ocieplenia i ochłodzenia w głębi Ameryki Północnej. Błędów powyżej 10 stopni jest 121 (1% okien), 70% z nich zimą (*).
- Duże błędy występują tego samego dnia w wielu miastach: połowa ze 121 przypada na 13 dni (*). Błędy w miastach oddalonych o mniej niż 500 km mają średnią korelację 0.72, a w oddalonych o ponad 2000 km -0.01 (*). To ten sam front, którego sieć nie widzi, bo zna tylko dane jednego miasta.

**Wnioski, przesunięcie udziału silnego wiatru:**

- Udział dni z silnym wiatrem wzrósł względem train w 35 z 36 miast, a dni z bardzo słabym wiatrem (maksimum poniżej 2.5 m/s) prawie zniknęły: 15% na train, 7% na val i 2% na test (*). Udział zmienia się skokowo, najwyraźniej między czerwcem a lipcem 2015 (z 25% do 56%). Taki wzór wskazuje raczej na zmianę sposobu pomiaru lub źródła danych niż na zmianę pogody, ale nie możemy tego potwierdzić.
- Model częściowo nadąża za zmianą, bo widzi wyższe prędkości w dniach wejściowych (np. Jerozolima: 19% na train, 54% na teście, prognoza 47%). Nadal jednak zaniża prawdopodobieństwo średnio o 5 pp. Zaniżony jest cały przebieg krzywej kalibracji i 32 z 36 miast (*).
- Ponowne uczenie na train + val prawie nie poprawia kalibracji (0.059 -> 0.054).
- Na AUC zaniżenie nie wpływa bezpośrednio, bo AUC zależy tylko od kolejności prognoz. Trafność przy progu z val też prawie nie cierpi: 67.5% wobec 68.2% przy najlepszym ze sprawdzonych progów (0.4) (*).
- Spadek AUC z 0.749 do 0.740 ma inne źródło. Wewnątrz miast dni z silnym i słabym wiatrem trudniej na teście rozróżnić (średnie AUC 0.690 -> 0.657). Podobnie spada wynik regresji logistycznej (0.722 -> 0.717) i persistence (0.674 -> 0.654).

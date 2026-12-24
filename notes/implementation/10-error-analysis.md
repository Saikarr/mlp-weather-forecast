# 10 - error-analysis

## Zakres

Analiza błędów modelu końcowego na zbiorze testowym: per miasto, per pora roku, największe błędy oraz wpływ rosnącego udziału dni z silnym wiatrem. Korzysta z predykcji zapisanych w poprzednim PR, więc żadna sieć nie była uczona ponownie, a model końcowy się nie zmienił.

Najważniejsze wyniki:

- Błąd temperatury zależy prawie wyłącznie od tego, jak zmienna jest pogoda. Od 86% trafień w Nahariyyi do 39% w Denver, od 74% latem do 45% zimą. W każdym mieście i porze roku model jest lepszy od persistence o podobną część (14 - 27% mniejszy błąd).
- W dni spokojne (zmiana do 2 stopni, połowa okien) model trafia w 81% przypadków, w pozostałe w 35%. Dużych zmian zwykle nie widać w trzech dniach wejściowych.
- Największe błędy to zimowe fronty w głębi Ameryki Północnej, często ten sam dzień w wielu miastach.
- Udział silnego wiatru rośnie (37% na train, 57% na teście), a model zaniża jego prawdopodobieństwo średnio o 5 pp. Na AUC i trafność ma to mały wpływ.

Dokładne tabele, wnioski i ograniczenia są w `notes/experiments_log.md`.

## Pliki

Nowe:

- `src/weather_mlp/error_analysis.py` - tabele błędów: per grupa, według wielkości zmiany temperatury, największe błędy, udziały silnego wiatru.
- `src/weather_mlp/reporting.py` - wspólne funkcje do zapisu wykresów i tabel LaTeX, przeniesione ze skryptów.
- `scripts/analyze_errors.py` - tabele i wykresy analizy.
- `tests/test_error_analysis.py` - testy modułu.
- `docs/report/tables/`, `docs/report/figures/` - 3 tabele i 5 wykresów do raportu.

Zmienione:

- `src/weather_mlp/metrics.py` - tabela kalibracji.
- `scripts/make_plots.py`, `scripts/summarize_results.py` - korzystają z `reporting.py`. Ich wyniki się nie zmieniły.
- `README.md`, `notes/experiments_log.md`, `notes/project_plan.md` - opis analizy.

## Testy

Doszło 7 testów, razem jest ich 280. Sprawdzają, że:

- zmiana temperatury jest liczona od ostatniego dnia wejściowego,
- metryki grup, podział według wielkości zmiany i kolejność największych błędów zgadzają się z ręcznie policzonym przykładem,
- AUC miasta bez dni z silnym wiatrem jest puste, zamiast przerywać analizę,
- tabela kalibracji porównuje prawdopodobieństwa z udziałami i odrzuca wartości spoza przedziału od 0 do 1,
- skrypt działa od uczenia do wykresów na małych danych, a tabele opisują te same okna co zapisane metryki.

# 11 - report

## Zakres

Raport końcowy (`docs/report/report.pdf`, 23 strony). Zawiera streszczenie, wstęp, opis danych, miar i punktów odniesienia, sieci, metod uczenia (propagacja wsteczna, SGD na mini-batchach, momentum, Adam, early stopping), hipotezy, wszystkie serie eksperymentów, model końcowy, analizę błędów, wnioski i bibliografię (13 pozycji, każda cytowana). Najwięcej miejsca zajmują hipotezy, eksperymenty i wyniki. Raport można czytać bez dostępu do repozytorium: nie odwołuje się do gita, notatek ani testów.

Wyniki się nie zmieniły. Doszły tylko dwie rzeczy:

- Porównanie współczynników uczenia z prototypu powtórzyliśmy jako zwykłą serię (`learning_rate`), żeby raport opierał się na zapisanych uruchomieniach. Liczby są takie same jak wtedy.
- W danych o wietrze widać, że udział dni z silnym wiatrem zmienia się skokowo, najwyraźniej między czerwcem a lipcem 2015. Przemawia to za zmianą sposobu pomiaru, a nie pogody.

Większość liczb podawanych wcześniej jako obliczenia jednorazowe (przedziały ufności, podsumowanie analizy błędów) liczą teraz skrypty. Dwie różnią się nieznacznie od poprzednich i są poprawione w `notes/experiments_log.md`: przedziały ufności (najwyżej o 0.1 pp. i 0.001 AUC) oraz liczba dni z połową największych błędów (13 zamiast 12). Jednorazowe pozostały: porównanie kryteriów early stopping, udział silnego wiatru w Ejlacie i Beer Szewie (E03) oraz próba ponownego uczenia na latach przesuniętych o rok.

Serii opcjonalnych E09 - E15 nie wykonujemy.

## Pliki

Nowe:

- `docs/report/report.tex`, `docs/report/sections/`, `docs/report/references.bib`, `docs/report/report.pdf` - raport, jeden plik na rozdział.
- `docs/report/tables/report_*.tex`, `docs/report/figures/report_*.pdf` - tabele i wykresy raportu z polskimi opisami. Z analizy błędów raport używa wykresów `final_difficulty`, `final_changes` i `final_wind_share`.
- `scripts/make_report.py` - tworzy te tabele i wykresy z zapisanych wyników, bez uczenia sieci.
- `src/weather_mlp/comparison.py` - różnice między wariantami w parach tych samych seedów i bootstrap po całych blokach.
- `configs/experiments/learning_rate.toml` - porównanie współczynników uczenia.
- `tests/test_comparison.py` - testy modułu.

Zmienione:

- `scripts/analyze_errors.py` - polskie opisy wykresów i podsumowanie liczb podawanych w raporcie (`results/final/errors_summary_test.csv`).
- `docs/report/figures/final_*_test.pdf`, `docs/report/tables/final_*_test.tex` - te same wyniki z polskimi opisami.
- `tests/test_scripts.py` - test skryptu raportu i podsumowania analizy błędów.
- `README.md`, `notes/eda.md`, `notes/experiments_log.md`, `notes/project_plan.md` - opis raportu, poprawione liczby, zamknięte otwarte decyzje.

## Testy

Doszło 6 testów, a test plików konfiguracyjnych objął nową serię. Razem jest ich 287. Nowe sprawdzają, że:

- różnice, błąd standardowy i liczba wygranych seedów zgadzają się z ręcznie policzonym przykładem,
- bootstrap losuje całe bloki i daje ten sam wynik dla tego samego ziarna,
- tabele raportu pokazują średnie i odchylenia zapisanych uruchomień (sprawdzane na losowych wynikach),
- podsumowanie analizy błędów opisuje te same okna co zapisane metryki.

# 03 - outline

## Zakres

Konspekt projektu (kamień milowy 1) w LaTeX, po polsku. PDF ma 7 stron, w tym bibliografia. Zawiera:

- opis problemu zrozumiały bez znajomości treści zadania: okno `I I I X O`, dwa cele, miary sukcesu, ograniczenia dotyczące architektury,
- opis danych: źródło, reguły czyszczenia (z przykładem zamrożonego rekordu), agregacja dzienna w UTC, podział chronologiczny, liczba okien, najważniejsze obserwacje z EDA (przesunięcie udziału silnego wiatru, autokorelacja), predyktory odniesienia,
- model i metodę uczenia w skrócie: MLP, wariant z blokami dni o wspólnych wagach, funkcje kosztu (MSE, MAE, Huber, BCE), SGD, momentum, Adam, inicjalizacja, early stopping,
- 9 hipotez H1 - H9 pogrupowanych według obszarów badań: kodowanie wejść i wyjść, miary błędu, architektura (bloki dni o wspólnych wagach), agregacja okna, dzień pośredni, model wspólny dla obu zadań, powtarzalność,
- plan badań: protokół (jeden czynnik naraz, co najmniej 5 ziaren, wybór na walidacji, test jednorazowo), konfiguracja bazowa, serie E00 - E08 z przypisanymi hipotezami,
- ogólną architekturę programu (części programu i diagram przepływu danych, bez szczegółów implementacji),
- bibliografię ograniczoną do kluczowych pozycji (8, wszystkie cytowane w tekście): źródło danych, propagacja wsteczna, momentum, Adam, inicjalizacja Xavier i He, funkcja Hubera, analiza ROC.

Liczba hipotez została ograniczona z 14 do 9. Do konspektu nie trafiły hipotezy dotyczące funkcji aktywacji, głębokości sieci, inicjalizacji wag, optymalizatorów i ważenia klas w BCE. W planie projektu są opisane jako hipotezy dodatkowe HO1 - HO5 z opcjonalnymi seriami E09 - E13. Plan używa tej samej numeracji hipotez i serii co konspekt.

Do uzupełnienia przed oddaniem: autorzy na stronie tytułowej (placeholder) i potwierdzenie źródła zbioru danych w bibliografii. Wykresy z EDA mają podpisy osi po angielsku.

## Pliki

Nowe:

- `docs/outline/outline.tex` - źródło konspektu.
- `docs/outline/references.bib` - bibliografia (biblatex + biber).
- `docs/outline/outline.pdf` - skompilowany konspekt.

Zmienione:

- `.gitignore` - pliki pomocnicze biblatex (`*.bcf`, `*.run.xml`).
- `README.md` - kompilacja konspektu.
- `notes/project_plan.md` - hipotezy główne H1 - H9 i dodatkowe HO1 - HO5, nowa numeracja i priorytety serii eksperymentów, priorytety zadań etapów 4, 6 i 7 dopasowane do hipotez, odznaczony etap 3, zaktualizowane decyzje.

## Testy

Brak zmian w kodzie. Konspekt kompiluje się bez błędów, bez nierozwiązanych odwołań i bez przepełnionych linii (`latexmk -pdf outline.tex`).

# 03 - outline-fixes

## Zakres

Przegląd konspektu po ograniczeniu hipotez do H1 - H9. Konspekt opisuje teraz tylko to, co planujemy zaimplementować i przetestować w seriach E00 - E08.

Usunięte pozostałości po hipotezach przeniesionych do opcjonalnych:

- **Funkcje aktywacji:** sieć używa tylko ReLU, bez porównania ReLU, tanh i sigmoidu.
- **Optymalizatory:** sekcja o uczeniu nie zapowiada porównania SGD, momentum i Adama. Opisuje podstawową regułę SGD i stosowany optymalizator Adam (pełne wzory).
- **Inicjalizacja wag:** tylko metoda He, bez metody Xaviera.
- **Bibliografia:** usunięte pozycje Polyak (momentum) i Glorot (Xavier), które nie są już cytowane. Zostało 6 pozycji.
- **Przesunięcie udziału silnego wiatru:** konspekt nie obiecuje już analizy kalibracji, tylko zaznacza, że przesunięcie trzeba brać pod uwagę przy interpretacji wyników.

Dodane:

- akapit "Warianty modelu" z opisem wszystkich testowanych modyfikacji: bloki dni o wspólnych wagach (H5), predykcja dnia pośredniego (H7), model wspólny dla obu zadań (H8). Wcześniej opisane były tylko bloki dni.

Żeby konspekt zmieścił się na 7 stronach, skrócone zostały opisy wariantów w tabeli serii eksperymentów (każdy wiersz mieści się w jednej linii) i opis części "kodowanie" w architekturze programu.

Plan i opis projektu dopasowane do konspektu:

- tanh, sigmoid, inne inicjalizacje oraz SGD i SGD z momentum są oznaczone jako opcjonalne [O] i potrzebne tylko w seriach E09, E12, E13,
- poprawione numery serii po zmianie numeracji (wariant diagnostyczny dnia `X` w E06, powtarzalność w E08),
- `project_description.md` wymienia obszary badań odpowiadające hipotezom H1 - H9, a pozostałe jako opcjonalne.

## Pliki

Zmienione:

- `docs/outline/outline.tex` - autorzy, sekcja o modelu i uczeniu, akapit o wariantach modelu, hipoteza H8, tabela serii eksperymentów, architektura programu.
- `docs/outline/references.bib` - usunięte niecytowane pozycje.
- `docs/outline/outline.pdf` - ponownie skompilowany konspekt (7 stron).
- `notes/project_plan.md` - priorytety zadań w etapach 6 i 7, numery serii, decyzja o autorach.
- `notes/project_description.md` - obszary badań.

## Testy

Brak zmian w kodzie. Konspekt kompiluje się bez błędów, bez nierozwiązanych odwołań i bez przepełnionych linii.

# 03 - outline-h6

## Zakres

Poprawka hipotezy H6 (agregacja okna) w konspekcie i planie.

Poprzednia wersja H6 zakładała, że agregacja statystyczna (średnia, minimum, maksimum i trend z trzech dni) zmniejsza liczbę wejść. Przy oknie z trzech dni jest odwrotnie: spłaszczenie to 9 x 3 = 27 wejść pogodowych, a cztery statystyki to 9 x 4 = 36 wejść. Wariant ze statystykami i pełnym ostatnim dniem (45 wejść) pozwalał przy zawężonych statystykach dokładnie odtworzyć wszystkie trzy dni, więc nie był agregacją.

Nowa wersja H6: agregacja do średniej i trendu każdej cechy (18 wejść) nie powoduje istotnej utraty jakości, a pominięcie trendu (sama średnia, 9 wejść) wyraźnie pogarsza wyniki. Hipoteza sprawdza teraz rzeczywistą kompresję okna: średnia i trend zachowują poziom i kierunek zmian, a odrzucają tylko odchylenie środkowego dnia.

Warianty agregacji w serii E05: `flatten` (27 wejść), `mean_trend` (18), `mean` (9) i `blocks` (bloki dni z H5).

Przy okazji poprawione zdanie we wstępie planu, które wymagało, żeby hipotezy w konspekcie obejmowały funkcje aktywacji. Aktywacje są hipotezą opcjonalną.

## Pliki

Zmienione:

- `docs/outline/outline.tex` - treść H6, warianty serii E05.
- `docs/outline/outline.pdf` - ponownie skompilowany konspekt (7 stron).
- `notes/project_plan.md` - warianty agregacji w etapie 4, seria E05, H6 w sekcji 5, zdanie o obszarach hipotez we wstępie.
- `notes/project_description.md` - obszar agregacji w liście obszarów badań.

## Testy

Brak zmian w kodzie. Konspekt kompiluje się bez błędów, bez nierozwiązanych odwołań i bez przepełnionych linii.

# Predykcja pogody z wykorzystaniem sieci MLP - opis projektu

## Idea

Projekt na przedmiot Sieci Neuronowe. Budujemy klasyczną wielowarstwową sieć neuronową (MLP) uczoną propagacją wsteczną (SGD / Adam), która na podstawie historycznych danych pogodowych przewiduje pogodę dla danego miasta. Oceniany jest głównie proces badawczy (hipotezy, eksperymenty, analiza) i jego opis w raporcie, a dopiero w drugiej kolejności sama jakość predykcji.

## Zadanie

Okno czasowe `I I I X O` (5 kolejnych dni, okna zachodzą na siebie):

- `I I I` - trzy dni, z których pochodzą dane wejściowe,
- `X` - dzień pomijany (nie jest wejściem),
- `O` - dzień, dla którego robimy predykcję.

Model przewiduje dla dnia `O`:

1. **Średnią dobową temperaturę** (regresja). Trafienie: błąd bezwzględny $\leq 2$ stopnie C. Główna miara: odsetek trafień.
2. **Dość silny wiatr** (klasyfikacja binarna). Klasa pozytywna: co najmniej jeden pomiar w ciągu dnia z prędkością wiatru $\geq 6$ m/s. Obowiązkowa miara: AUC na zbiorze testowym.

## Dane

Pomiary godzinowe z 36 miast (USA, Kanada, Izrael) w folderze `data/`: temperatura (w kelwinach), wilgotność, ciśnienie, prędkość i kierunek wiatru, opis pogody, a także współrzędne miast. Zbiór treningowy obejmuje okres 10.2012 - 11.2016, testowy 12.2016 - 11.2017. Dane godzinowe agregujemy do dni, a zbiór walidacyjny wydzielamy chronologicznie z końca zbioru treningowego.

## Ograniczenia

- Tylko klasyczny MLP (fully connected). Niedozwolone: RNN, LSTM, GRU, CNN, attention, batch normalization, dropout, gotowe architektury typu `Sequential`.
- Sieć składamy samodzielnie z elementarnych warstw (`nn.Linear`) i własnego `forward`.
- Dozwolone optymalizatory z rodziny SGD (SGD, momentum, Adam), ale w raporcie trzeba szczegółowo opisać ich działanie.
- Brak przecieków informacji (chronologiczny podział, statystyki normalizacji liczone tylko na zbiorze treningowym).
- Powtarzalność: wiele uruchomień z różnymi seedami, zapis wersji kodu, seedów, podziału danych i parametrów.

## Obszary badań (hipotezy H1 - H9)

- kodowanie danych wejściowych i wyjściowych (normalizacja globalna / per miasto, kodowanie miasta, kodowanie celu temperatury),
- funkcje kosztu dla temperatury (MSE, MAE, Huber),
- architektura sieci (bloki dni ze wspólnymi wagami),
- agregacja danych z okna (spłaszczanie, średnia i trend),
- predykcja dnia pośredniego `X` jako wejście do predykcji dnia `O`,
- osobne modele vs jeden model z dwoma wyjściami (multitask),
- powtarzalność wyników między seedami.

Opcjonalnie, jeśli starczy czasu: funkcje aktywacji, liczba warstw i neuronów, inicjalizacja wag, optymalizatory, ważenie klas w BCE (hipotezy HO1 - HO5 w planie).

## Technologie

Python, PyTorch, uv, ruff, pytest. Eksperymenty uruchamiane skryptami z plikami konfiguracyjnymi. Konspekt, raport i prezentacja w LaTeX.

## Plan realizacji (w skrócie)

1. **Konspekt** - opis problemu, wstępna analiza danych, hipotezy, plan badań, architektura programu.
2. **Prototyp** - pipeline danych, baseline'y, sieć MLP, pętla uczenia, infrastruktura eksperymentów.
3. **Wyniki częściowe** - pierwsze serie eksperymentów i wstępna analiza.
4. **Oddanie końcowe** - pozostałe eksperymenty, model końcowy, raport i prezentacja.

Szczegółowy plan: [project_plan.md](project_plan.md).

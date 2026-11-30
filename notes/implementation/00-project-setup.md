# 00 - project-setup

## Zakres

Przygotowanie repozytorium i szkieletu projektu:

- repozytorium git z gałęzią `main`,
- pakiet Pythona `weather_mlp` w układzie `src/` zarządzany przez uv (Python 3.12),
- konfiguracja ruff (lint i formatowanie) oraz pytest,
- `.gitignore` i README,
- minimalny test, dzięki któremu wszystkie kontrole przed push przechodzą.

Dane (`data/`, ok. 71 MB) nie są przechowywane w repozytorium. README opisuje, gdzie je umieścić i jaki mają układ.

## Pliki

Nowe:

- `pyproject.toml` - metadane pakietu `weather-mlp`, konfiguracja ruff (długość linii 88, reguły `E`, `F`, `I`, `UP`, `B`) i pytest, zależności deweloperskie `ruff` i `pytest`.
- `uv.lock` - zablokowane wersje zależności.
- `.python-version` - wersja Pythona dla uv (3.12).
- `.gitignore` - środowisko wirtualne, cache, dane, wyniki eksperymentów, pliki pomocnicze LaTeX.
- `README.md` - opis projektu, instalacja, układ danych, kontrole przed push, struktura katalogów.
- `src/weather_mlp/__init__.py` - pakiet, udostępnia `__version__`.
- `tests/test_package.py` - test importu pakietu.
- `notes/project_description.md`, `notes/project_plan.md` - opis i plan projektu.

## Testy

- `tests/test_package.py` - sprawdza, że pakiet się importuje i zwraca poprawną wersję (`0.1.0`). Służy głównie jako test dymny konfiguracji pytest i instalacji pakietu.

# MARKET AI 17.5 — audyt edukacyjny

Bazą jest v17.4. Ten dodatek jest niezależny od codziennego raportu: nie zmienia systemu punktacji, zasad symulacji, istniejącego workflow ani historii portfela. Nie wysyła wiadomości do Discorda i nie składa zleceń.

## Ustalenia audytu v17.4

- Licznik nieprawidłowych wierszy w walk-forward widzi jedynie odchylenia pozostałe po wstępnym czyszczeniu. Sumowanie liczników z okien o rosnącej historii liczyłoby część wierszy wielokrotnie.
- `int(n * 0.70)` może zaniżyć granicę o jedną sesję przez arytmetykę zmiennoprzecinkową (np. n=180). Nowy audyt używa dzielenia całkowitego `n * 7 // 10`; nie zmienia kodu bazowego.
- Trzy okna testowe przy stałych parametrach są retrospektywnym testem stabilności, a nie ponownym trenowaniem modelu. Oglądany wcześniej okres OOS nie stanowi niezależnej przyszłej walidacji.
- Lista instrumentów i skorygowane dane dostawcy nie są archiwum point-in-time. Benchmark EW_UNIVERSE nie jest oficjalnym indeksem WIG.
- Z dostępnych wcześniejszych raportów v17.4 nie wynika dowód stabilnej przewagi nad benchmarkiem.

## Metoda

`historical_audit.py` pobiera historię dzienną i liczy surowe odrzucenia przed wyznaczaniem wskaźników. Kategorie są rozłączne: data, duplikat (pozostaje ostatni), brak/nieskończoność, niepoprawny znak, mały błąd zakresu OHLC (do 1e-8 względnie), większy błąd zakresu. Obie kategorie OHLC są odrzucane, a próg służy wyłącznie diagnozie, nie przypisuje przyczyny. Zerowy wolumen to osobna flaga zaakceptowanych wierszy. Błędy schematu i pobrania są liczone osobno; sumy odrzuceń nie obejmują całych nieprawidłowych schematów.

Ostatnie 30% wspólnego kalendarza dzieli się na trzy rozłączne okna. W każdym obowiązuje próg minimum 100 historycznych obserwacji w dwóch latach przed początkiem okna. Obliczenia wskaźników nie wychodzą poza koniec okna. Pięć ustalonych horyzontów (3, 5, 7, 10, 15 sesji) korzysta z dokładnie tych samych historii, benchmarku i kosztów v17.4. Test salda oraz granic wszystkich transakcji jest obowiązkowy. Każdy wariant startuje od tego samego wirtualnego kapitału; wyników nie sumuje się ani nie wybiera zwycięzcy.

Grupy RSI (<30, 30–70, >70), MACD względem linii sygnałowej, SMA20 względem SMA50 oraz dotychczasowe oceny 0–10 opisują średnią i medianę zmian close-to-close w drugiej, bezpośrednio kolejnej wspólnej sesji. Obie daty znajdują się w oknie; brak danych lub niekompletny zestaw wskaźników wyklucza parę. Liczność nie oznacza niezależnych obserwacji; brak wnioskowania przyczynowego lub rekomendacji.

## Uruchamianie i wyniki

Nowy workflow wykonuje testy i zapisuje osobny artefakt JSON z jakością danych, zbiorczymi statystykami i wynikami retrospektywnej symulacji. Ma uprawnienia wyłącznie do odczytu repozytorium. Dotychczasowy workflow pozostaje bez zmian. Lokalnie zaliczono 23 testy (16 dotychczasowych i 7 nowych), z zastąpionym modułem yfinance — bez pobierania danych. Testy syntetyczne obejmują odrzucenia, ich bilans, schemat, strefy czasowe, błędy źródła, luki, granice okien, wszystkie horyzonty oraz zgodność salda. Przy niewystarczających danych skrypt kończy się błędem zamiast przedstawiać niepełny audyt jako poprawny.

Wyniki są edukacyjną analizą historyczną, a nie prognozą lub rekomendacją inwestycyjną.

# MARKET AI 17.6 — walidacja metody historycznej SIGG

Wynik v17.5 (14/15 retrospektywnych symulacji poniżej benchmarku) nie dowodzi stabilności modelu. Nie zmieniamy ani nie dostrajamy zasad inwestowania na już oglądanej próbce. Ten niezależny moduł sprawdza poprawność pomiaru, nie generuje sygnałów i nie wysyła raportów na Discorda.

## Wykryte ograniczenia v17.5

- Grupy RSI/MACD/SMA korzystają z kompletnego zestawu wszystkich wskaźników. Bez liczników braków nie wiadomo, ile obserwacji odrzucono z powodu innego wskaźnika. v17.6 rozlicza wszystkie potencjalne pary oraz osobno dostępność każdej rodziny; grupy historyczne zachowują dotychczasową metodę dla porównywalności.
- Brak benchmarku nie zmieniał statusu okna v17.5. v17.6 niezależnie odtwarza dzienne wartości i ich liczności, wymaga co najmniej 10 zwrotów każdej sesji, porównuje wynik i oznacza brak lub rozbieżność jako niekompletną walidację.
- Wcześniejszy audyt nie identyfikował dokładnej wersji wejściowych danych. v17.6 zapisuje SHA-256 oczyszczonych OHLCV i wersje bibliotek. Hash wykrywa zmianę danych, ale nie jest kopią surowej historii.
- Dane skorygowane i współczesna lista instrumentów nie są point-in-time. Test prefiksów sprawdza obliczenia wskaźników na dostępnych danych, nie wyklucza zmian dostawcy ani survivorship bias.

## Raport

Osobne liczniki braków pierwszej i następnej sesji (kategorie rozłączne), błędnej etykiety, zerowego wolumenu i brakujących cech. Sumy grup RSI, MACD, SMA i punktacji muszą odpowiadać liczbie kompletnych par. Sprawdzana jest chronologia i pokrycie OOS, poprawność zakresu punktacji, zgodność benchmarku i bilans surowych wierszy. Każdy kwalifikujący się instrument ma test zgodności wskaźników na prefiksie przed i na końcu okna z obliczeniami z pełnej historii. Brak danych nie jest sukcesem.

Workflow tylko do odczytu zapisuje raport 17.6 i powtórzenie 17.5 z tych samych wejść. Bazowa strategia, koszty, codzienny workflow i raporty pozostają bez zmian. Wyniki nie są prognozą ani rekomendacją inwestycyjną.

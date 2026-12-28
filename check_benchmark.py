
import requests
import pandas as pd
from io import StringIO

url = "https://stooq.com/q/d/l/?s=wig20&i=d"

print("TEST STQOO: WIG20")
print("URL:", url)

try:
    response = requests.get(url, timeout=30)

    print("HTTP:", response.status_code)
    print("Content-Type:", response.headers.get("Content-Type"))
    print("Odpowiedź:")
    print(response.text[:500])

    if response.status_code == 200 and "Date" in response.text:
        data = pd.read_csv(StringIO(response.text))

        print("\nLiczba rekordów:", len(data))
        print("Kolumny:", list(data.columns))
        print("\nPoczątek:")
        print(data.head(3))
        print("\nKoniec:")
        print(data.tail(3))
    else:
        print("\nNie udało się pobrać poprawnego CSV.")

except Exception as error:
    print("BŁĄD:", repr(error))


import requests
from datetime import datetime

for ticker in ["WIG20.WA", "WIG.WA"]:
    print(f"\n===== {ticker} =====")

    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"

    try:
        response = requests.get(
            url,
            params={"range": "5y", "interval": "1d"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=30
        )

        print("HTTP:", response.status_code)

        if response.status_code != 200:
            print(response.text[:500])
            continue

        data = response.json()
        result = data["chart"]["result"]

        if not result:
            print("BRAK DANYCH:", data["chart"].get("error"))
            continue

        result = result[0]
        timestamps = result.get("timestamp", [])

        print("Liczba notowań:", len(timestamps))

        if timestamps:
            print(
                "Pierwsza data:",
                datetime.fromtimestamp(timestamps[0])
            )
            print(
                "Ostatnia data:",
                datetime.fromtimestamp(timestamps[-1])
            )

    except Exception as error:
        print("BŁĄD:", repr(error))

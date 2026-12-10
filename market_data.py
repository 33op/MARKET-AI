import math
import warnings
from datetime import datetime

import pandas as pd
import yfinance as yf


VERSION = "17.2"

HISTORY_PERIOD = "5y"
INTERVAL = "1d"
MIN_SESSIONS = 60
MAX_DATA_AGE_DAYS = 7


def safe_float(value, default=0.0):
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def calculate_rsi(close, period=14):
    """RSI zgodny z obliczeniami używanymi w backteście."""
    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    avg_loss = losses.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0)

    # W całkowicie płaskim okresie RSI pozostaje NaN.
    # safe_float(..., 50) zastosuje neutralną wartość przy analizie.
    return rsi


def calculate_indicators(data):
    """Wskaźniki liczone tak samo jak w backtest.py v16.9."""
    data = data.copy()

    close = data["Close"]
    volume = data["Volume"]

    data["SMA20"] = close.rolling(20).mean()
    data["SMA50"] = close.rolling(50).mean()
    data["SMA20_RISING"] = data["SMA20"] > data["SMA20"].shift(5)

    data["RSI"] = calculate_rsi(close)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    data["MACD"] = ema12 - ema26
    data["MACD_SIGNAL"] = data["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    # Średnia obejmuje 20 wcześniejszych sesji, bez bieżącej.
    data["AVG_VOLUME"] = volume.shift(1).rolling(20).mean()
    data["VOLUME_RATIO"] = (
        volume / data["AVG_VOLUME"].replace(0, float("nan"))
    )

    data["MOMENTUM_5"] = (close / close.shift(5) - 1) * 100
    data["MOMENTUM_20"] = (close / close.shift(20) - 1) * 100
    data["DAILY_CHANGE"] = close.pct_change() * 100

    data["VOLATILITY"] = (
        close.pct_change().rolling(20).std()
        * math.sqrt(252)
        * 100
    )

    # Jedna sesja jest potwierdzona, gdy wszystkie trzy warunki
    # trendu są spełnione. CONFIRMED_DAYS liczy takie sesje z 3 ostatnich.
    confirmation_condition = (
        (close > data["SMA20"])
        & (data["SMA20"] > data["SMA50"])
        & (data["MACD"] > data["MACD_SIGNAL"])
    )
    data["CONFIRMED_DAYS"] = (
        confirmation_condition.astype(int).rolling(3).sum()
    )

    return data


def calculate_signal(row):
    """Ta sama punktacja i logika sygnalu co w backtest.py v16.9."""
    score = 0

    price = safe_float(row.get("Close"))
    sma20 = safe_float(row.get("SMA20"))
    sma50 = safe_float(row.get("SMA50"))

    rsi = safe_float(row.get("RSI"), 50)
    macd = safe_float(row.get("MACD"))
    macd_signal = safe_float(row.get("MACD_SIGNAL"))

    momentum5 = safe_float(row.get("MOMENTUM_5"))
    momentum20 = safe_float(row.get("MOMENTUM_20"))

    volume_ratio = safe_float(row.get("VOLUME_RATIO"))
    daily_change = safe_float(row.get("DAILY_CHANGE"))
    volatility = safe_float(row.get("VOLATILITY"))

    confirmed = int(safe_float(row.get("CONFIRMED_DAYS")))

    strengths = []
    risk_factors = []
    penalties = []

    if price > sma20:
        score += 1
        strengths.append("Cena powyzej SMA20")

    if sma20 > sma50:
        score += 1
        strengths.append("SMA20 powyzej SMA50")

    if bool(row.get("SMA20_RISING", False)):
        score += 1
        strengths.append("Rosnaca SMA20")

    if macd > macd_signal:
        score += 2
        strengths.append("MACD powyzej linii sygnalowej")
    else:
        risk_factors.append("MACD ponizej linii sygnalowej")

    if 50 <= rsi <= 65:
        score += 2
        strengths.append("RSI w korzystnym zakresie")
    elif 40 <= rsi < 50 or 65 < rsi <= 70:
        score += 1

    # Wykupienie opisujemy jako czynnik ryzyka tutaj.
    # Punkty odejmujemy tylko raz, w sekcji KAR poniżej.
    if rsi > 80:
        risk_factors.append("Wysokie wykupienie RSI")
    elif rsi > 70:
        risk_factors.append("Podwyzszone RSI")

    if momentum5 > 0:
        score += 1
    elif momentum5 < 0:
        risk_factors.append("Ujemne momentum 5-sesyjne")

    if momentum20 > 0:
        score += 1
    elif momentum20 < 0:
        risk_factors.append("Ujemne momentum 20-sesyjne")

    if volume_ratio >= 1.2 and daily_change > 0:
        score += 1
        strengths.append("Wzrost przy podwyzszonym wolumenie")

    # Zachowujemy wynik bazowy przed odjęciem kar.
    raw_score = score

    # Kary naliczane jednokrotnie, zgodnie z backtest.py v16.9.
    score_penalty = 0

    if rsi > 80:
        score -= 2
        score_penalty += 2
        penalties.append("Ekstremalne wykupienie RSI")
    elif rsi > 70:
        score -= 1
        score_penalty += 1
        penalties.append("Wykupienie RSI")

    if daily_change >= 10:
        score -= 2
        score_penalty += 2
        penalties.append("Silny wzrost jednodniowy: ryzyko pogoni za kursem")
    elif daily_change >= 5:
        score -= 1
        score_penalty += 1
        penalties.append("Duzy wzrost jednodniowy")

    if volume_ratio >= 4:
        score -= 1
        score_penalty += 1
        penalties.append("Ekstremalny wolumen")

    if volatility >= 60:
        score -= 2
        score_penalty += 2
        penalties.append("Bardzo wysoka zmiennosc")
    elif volatility >= 40:
        score -= 1
        score_penalty += 1
        penalties.append("Wysoka zmiennosc")

    score = max(0, min(10, score))

    if score >= 7 and confirmed >= 2:
        signal = "POZYTYWNY"
    elif score >= 4:
        signal = "NEUTRALNY"
    else:
        signal = "NEGATYWNY"

    return {
        "score": int(score),
        "raw_score": int(raw_score),
        "signal": signal,
        "confirmed": int(confirmed),
        "score_penalty": int(score_penalty),
        "strengths": strengths,
        "risk_factors": risk_factors,
        "penalties": penalties,
    }


def analyze_market(ticker):
    warnings_list = []

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = yf.Ticker(ticker).history(
                period=HISTORY_PERIOD,
                interval=INTERVAL,
                auto_adjust=True
            )

        if data is None or data.empty:
            return None

        required = {"Close", "Volume"}
        if not required.issubset(data.columns):
            return None

        data = data.copy().sort_index()
        data = data[~data.index.duplicated(keep="last")]

        if getattr(data.index, "tz", None) is not None:
            data.index = data.index.tz_localize(None)

        for column in ("Close", "Volume"):
            data[column] = pd.to_numeric(data[column], errors="coerce")

        data = data.dropna(subset=["Close", "Volume"])
        data = data[
            (data["Close"] > 0)
            & data["Close"].map(math.isfinite)
            & data["Volume"].map(math.isfinite)
            & (data["Volume"] >= 0)
        ]

        if len(data) < MIN_SESSIONS:
            return None

        latest_date = pd.Timestamp(data.index[-1]).date()
        today = datetime.now().date()
        data_age_days = max(0, (today - latest_date).days)

        if data_age_days > 3:
            warnings_list.append(
                f"Ostatnia sesja notowan ma {data_age_days} dni kalendarzowych"
            )

        if data_age_days > MAX_DATA_AGE_DAYS:
            warnings_list.append(
                f"Dane sa nieaktualne: {data_age_days} dni"
            )

        data = calculate_indicators(data)

        if len(data) < 2:
            return None

        # Używamy faktycznie ostatniej sesji z danych. Nie usuwamy
        # jej po cichu, gdy wskaźnik jest NaN, bo wtedy data i kurs
        # mogłyby pochodzić z różnych sesji.
        latest = data.iloc[-1]
        previous = data.iloc[-2]
        required_indicators = [
            "SMA20", "SMA50", "RSI", "MACD", "MACD_SIGNAL",
            "MOMENTUM_5", "MOMENTUM_20", "VOLATILITY",
            "CONFIRMED_DAYS", "DAILY_CHANGE", "VOLUME_RATIO"
        ]
        if latest[required_indicators].isna().any():
            return None

        price = safe_float(latest["Close"])
        previous_close = safe_float(previous["Close"])
        if price <= 0 or previous_close <= 0:
            return None

        daily_change = safe_float(latest["DAILY_CHANGE"])
        sma20 = safe_float(latest["SMA20"])
        sma50 = safe_float(latest["SMA50"])
        rsi = safe_float(latest["RSI"], 50)
        macd = safe_float(latest["MACD"])
        macd_signal = safe_float(latest["MACD_SIGNAL"])
        volume_ratio = safe_float(latest["VOLUME_RATIO"])
        momentum_5 = safe_float(latest["MOMENTUM_5"])
        momentum_20 = safe_float(latest["MOMENTUM_20"])
        volatility = safe_float(latest["VOLATILITY"])

        signal_result = calculate_signal(latest)
        score = signal_result["score"]
        signal = signal_result["signal"]
        confirmed_days = signal_result["confirmed"]
        score_penalty = signal_result["score_penalty"]

        # Silny dzienny spadek nie zmienia automatycznie sygnalu trendu,
        # ale podnosi oceniane ryzyko i dodaje wyrazne ostrzezenie.
        daily_change_alert = None
        if daily_change <= -8:
            daily_change_alert = "SILNY SPADEK DZIENNY - sprawdz przyczyne ruchu"
        elif daily_change <= -5:
            daily_change_alert = "DUZY SPADEK DZIENNY - podwyzszone ryzyko"
        elif daily_change >= 8:
            daily_change_alert = "SILNY WZROST DZIENNY - ryzyko pogoni za kursem"
        elif daily_change >= 5:
            daily_change_alert = "DUZY WZROST DZIENNY - uwaga na wejscie po wybiciu"

        if daily_change_alert:
            warnings_list.append(daily_change_alert)

        if data_age_days > MAX_DATA_AGE_DAYS:
            signal = "NEUTRALNY"
            warnings_list.append(
                "Wymuszono sygnal neutralny z powodu starych danych"
            )

        if (
            volatility >= 60
            or score_penalty >= 3
            or abs(daily_change) >= 8
        ):
            risk = "WYSOKIE"
        elif (
            volatility >= 35
            or score_penalty >= 2
            or abs(daily_change) >= 5
        ):
            risk = "UMIARKOWANE"
        else:
            risk = "NISKIE"

        trend = (
            "WZROSTOWY" if price > sma20 > sma50
            else "SPADKOWY" if price < sma20 < sma50
            else "BOCZNY"
        )

        return {
            "ticker": ticker,
            "date": str(latest_date),
            "price": round(price, 4),
            "change": round(daily_change, 2),
            "daily_change": round(daily_change, 2),
            "RSI": round(rsi, 2),
            "trend": trend,
            "signal": signal,
            "score": int(score),
            "raw_score": int(signal_result["raw_score"]),
            "score_penalty": int(score_penalty),
            "risk": risk,
            "MACD": round(macd, 6),
            "MACD_SIGNAL": round(macd_signal, 6),
            "volume_ratio": round(volume_ratio, 2),
            "volatility": round(volatility, 2),
            "confirmed_days": int(confirmed_days),
            "confirmation_days": int(confirmed_days),
            "momentum_5d": round(momentum_5, 2),
            "momentum_20d": round(momentum_20, 2),
            "momentum": {
                "5d": round(momentum_5, 2),
                "20d": round(momentum_20, 2)
            },
            "daily_change_alert": daily_change_alert,
            "data_status": (
                "AKTUALNE"
                if data_age_days <= MAX_DATA_AGE_DAYS
                else "NIEAKTUALNE"
            ),
            "data_age_days": int(data_age_days),
            "sessions_count": int(len(data)),
            "strengths": signal_result["strengths"],
            "risk_factors": signal_result["risk_factors"],
            "warnings": warnings_list,
            "penalties": signal_result["penalties"]
        }

    except Exception as error:
        print(f"Blad analizy {ticker}: {error}")
        return None

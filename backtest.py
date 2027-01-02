
import math
import warnings
from collections import Counter

import pandas as pd
import yfinance as yf


VERSION = "17.4"

INITIAL_CAPITAL = 20000.0
MAX_POSITIONS = 3
MAX_POSITION_WEIGHT = 0.30
MIN_CASH_WEIGHT = 0.10

HISTORY_PERIOD = "5y"
MIN_SESSIONS = 100
MIN_CALENDAR_SESSIONS = 150
MIN_SIGNAL_HISTORY = 60

COMMISSION_RATE = 0.003
SLIPPAGE_RATE = 0.001

HOLDING_PERIODS = [3, 5, 7, 10, 15]
DEFAULT_HOLDING_SESSIONS = 3

BENCHMARK = "EW_UNIVERSE"


# ============================================================
# FUNKCJE POMOCNICZE
# ============================================================

def safe_float(value, default=0.0):
    try:
        result = float(value)
        if math.isnan(result) or math.isinf(result):
            return default
        return result
    except (TypeError, ValueError):
        return default


def normalize_index(index):
    index = pd.to_datetime(index)

    if getattr(index, "tz", None) is not None:
        index = index.tz_localize(None)

    return index.normalize()


def download_history(ticker, period=HISTORY_PERIOD):
    """Pobiera skorygowane dane OHLCV potrzebne do symulacji."""
    try:
        data = yf.download(
            ticker,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False
        )

        if data is None or data.empty:
            return None

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        required = ["Open", "Close", "High", "Low", "Volume"]

        if not all(column in data.columns for column in required):
            return None

        data = data[required].copy()
        data.index = normalize_index(data.index)
        data = data[~data.index.duplicated(keep="last")]
        data = data.sort_index()

        for column in required:
            data[column] = pd.to_numeric(
                data[column],
                errors="coerce"
            )

        data = data.dropna(
            subset=["Open", "Close", "High", "Low", "Volume"]
        )

        data = data[
            (data["Open"] > 0)
            & (data["Close"] > 0)
            & (data["High"] > 0)
            & (data["Low"] > 0)
            & (data["Volume"] >= 0)
        ]

        if len(data) < MIN_SESSIONS:
            return None

        return data

    except Exception as error:
        print(f"BACKTEST {ticker}: błąd pobierania danych: {error}")
        return None


# ============================================================
# WSKAŹNIKI
# ============================================================

def calculate_indicators(data):
    data = data.copy()

    close = data["Close"]
    volume = data["Volume"]

    data["SMA20"] = close.rolling(20).mean()
    data["SMA50"] = close.rolling(50).mean()

    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))
    data["RSI"] = 100 - (100 / (1 + rs))

    data.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "RSI"
    ] = 100

    data.loc[
        (avg_gain == 0) & (avg_loss > 0),
        "RSI"
    ] = 0

    data["EMA12"] = close.ewm(
        span=12,
        adjust=False
    ).mean()

    data["EMA26"] = close.ewm(
        span=26,
        adjust=False
    ).mean()

    data["MACD"] = data["EMA12"] - data["EMA26"]

    data["MACD_SIGNAL"] = data["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    data["AVG_VOLUME"] = volume.shift(1).rolling(20).mean()

    data["VOLUME_RATIO"] = (
        volume / data["AVG_VOLUME"].replace(0, float("nan"))
    )

    data["MOMENTUM_5"] = (
        close / close.shift(5) - 1
    ) * 100

    data["MOMENTUM_20"] = (
        close / close.shift(20) - 1
    ) * 100

    data["DAILY_CHANGE"] = close.pct_change() * 100

    data["VOLATILITY"] = (
        close.pct_change()
        .rolling(20)
        .std()
        * math.sqrt(252)
        * 100
    )

    data["SMA20_RISING"] = (
        data["SMA20"] > data["SMA20"].shift(5)
    )

    condition = (
        (close > data["SMA20"])
        & (data["SMA20"] > data["SMA50"])
        & (data["MACD"] > data["MACD_SIGNAL"])
    )

    data["CONFIRMED_DAYS"] = (
        condition.astype(int).rolling(3).sum()
    )

    return data


# ============================================================
# SYGNAŁ MARKET AI
# ============================================================

def calculate_signal(row):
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

    confirmed = int(
        safe_float(row.get("CONFIRMED_DAYS"))
    )

    if price > sma20:
        score += 1

    if sma20 > sma50:
        score += 1

    if bool(row.get("SMA20_RISING", False)):
        score += 1

    if macd > macd_signal:
        score += 2

    if 50 <= rsi <= 65:
        score += 2
    elif 40 <= rsi < 50 or 65 < rsi <= 70:
        score += 1

    if momentum5 > 0:
        score += 1

    if momentum20 > 0:
        score += 1

    if volume_ratio >= 1.2 and daily_change > 0:
        score += 1

    if rsi > 80:
        score -= 2
    elif rsi > 70:
        score -= 1

    if daily_change >= 10:
        score -= 2
    elif daily_change >= 5:
        score -= 1

    if volume_ratio >= 4:
        score -= 1

    if volatility >= 60:
        score -= 2
    elif volatility >= 40:
        score -= 1

    score = max(0, min(10, score))

    if score >= 7 and confirmed >= 2:
        signal = "POZYTYWNY"
    elif score >= 4:
        signal = "NEUTRALNY"
    else:
        signal = "NEGATYWNY"

    return {
        "score": score,
        "signal": signal,
        "confirmed": confirmed
    }


# ============================================================
# KOSZTY TRANSAKCJI
# ============================================================

def transaction_cost_breakdown(price, shares):
    gross = max(0.0, safe_float(price) * int(shares))

    return {
        "gross": gross,
        "slippage": gross * SLIPPAGE_RATE,
        "commission": gross * COMMISSION_RATE
    }


def apply_buy_cost(price, shares):
    costs = transaction_cost_breakdown(price, shares)

    return (
        costs["gross"]
        + costs["slippage"]
        + costs["commission"]
    )


def apply_sell_cost(price, shares):
    costs = transaction_cost_breakdown(price, shares)

    return (
        costs["gross"]
        - costs["slippage"]
        - costs["commission"]
    )


def calculate_buy_gross(price, shares):
    return safe_float(price) * int(shares)


def calculate_sell_gross(price, shares):
    return safe_float(price) * int(shares)


# ============================================================
# STATYSTYKI
# ============================================================

def max_drawdown(equity_curve):
    if not equity_curve:
        return 0.0

    peak = safe_float(equity_curve[0])
    worst = 0.0

    for raw_value in equity_curve:
        value = safe_float(raw_value)

        peak = max(peak, value)

        if peak > 0:
            drawdown = (value / peak - 1) * 100
            worst = min(worst, drawdown)

    return worst


def calculate_profit_factor(trades):
    profits = sum(
        trade["net_profit"]
        for trade in trades
        if trade["net_profit"] > 0
    )

    losses = abs(sum(
        trade["net_profit"]
        for trade in trades
        if trade["net_profit"] < 0
    ))

    if losses == 0:
        return float("inf") if profits > 0 else 0.0

    return profits / losses


def _trade_brief(trade):
    """Zwraca prosty, bezpieczny do raportowania opis transakcji."""
    entry_date = pd.Timestamp(trade.get("entry_date"))
    exit_date = pd.Timestamp(trade.get("exit_date"))

    holding_days = (exit_date - entry_date).days
    total_cost = (
        safe_float(trade.get("buy_commission"))
        + safe_float(trade.get("sell_commission"))
        + safe_float(trade.get("buy_slippage"))
        + safe_float(trade.get("sell_slippage"))
    )

    return {
        "ticker": str(trade.get("ticker", "BRAK")),
        "entry_date": entry_date.strftime("%Y-%m-%d"),
        "exit_date": exit_date.strftime("%Y-%m-%d"),
        "entry_score": int(safe_float(trade.get("entry_score"))),
        "shares": int(safe_float(trade.get("shares"))),
        "entry_price": safe_float(trade.get("entry_price")),
        "exit_price": safe_float(trade.get("exit_price")),
        "gross_profit": safe_float(trade.get("gross_profit")),
        "net_profit": safe_float(trade.get("net_profit")),
        "total_costs": total_cost,
        "holding_days": holding_days,
        "mae_pct": safe_float(trade.get("mae_pct")),
        "mfe_pct": safe_float(trade.get("mfe_pct")),
        "mae_pl": safe_float(trade.get("mae_pl")),
        "mfe_pl": safe_float(trade.get("mfe_pl")),
        "mae_date": str(trade.get("mae_date", "")),
        "mfe_date": str(trade.get("mfe_date", ""))
    }


def _trade_group_statistics(trades):
    """Statystyki grupy transakcji, liczone na wyniku netto."""
    if not trades:
        return {
            "trades": 0,
            "gross_profit": 0.0,
            "net_profit": 0.0,
            "average_net": 0.0,
            "median_net": 0.0,
            "win_rate": 0.0,
            "average_win": 0.0,
            "average_loss": 0.0,
            "profit_factor": 0.0
        }

    net_values = [safe_float(trade.get("net_profit")) for trade in trades]
    winners = [value for value in net_values if value > 0]
    losers = [value for value in net_values if value < 0]

    average_win = sum(winners) / len(winners) if winners else 0.0
    average_loss = sum(losers) / len(losers) if losers else 0.0
    loss_size = abs(average_loss)

    return {
        "trades": len(trades),
        "gross_profit": sum(
            safe_float(trade.get("gross_profit")) for trade in trades
        ),
        "net_profit": sum(net_values),
        "average_net": sum(net_values) / len(net_values),
        "median_net": float(pd.Series(net_values).median()),
        "win_rate": len(winners) / len(trades) * 100,
        "average_win": average_win,
        "average_loss": average_loss,
        "win_loss_ratio": (
            average_win / loss_size if loss_size > 0 else None
        ),
        "profit_factor": calculate_profit_factor(trades)
    }


def build_trade_diagnostics(trades):
    """Buduje diagnostykę transakcji i miesięczny rozkład wyniku.

    Wynik miesięczny przypisujemy do miesiąca zamknięcia pozycji,
    ponieważ dopiero wtedy zysk lub strata są zrealizowane.
    """
    net_values = [safe_float(trade.get("net_profit")) for trade in trades]
    mae_values = [safe_float(trade.get("mae_pct")) for trade in trades]
    mfe_values = [safe_float(trade.get("mfe_pct")) for trade in trades]
    mae_pl_values = [safe_float(trade.get("mae_pl")) for trade in trades]
    mfe_pl_values = [safe_float(trade.get("mfe_pl")) for trade in trades]
    winners = [trade for trade in trades if safe_float(trade.get("net_profit")) > 0]
    losers = [trade for trade in trades if safe_float(trade.get("net_profit")) < 0]
    breakeven = [trade for trade in trades if safe_float(trade.get("net_profit")) == 0]

    winner_values = [safe_float(trade.get("net_profit")) for trade in winners]
    loser_values = [safe_float(trade.get("net_profit")) for trade in losers]

    average_win = sum(winner_values) / len(winner_values) if winner_values else 0.0
    average_loss = sum(loser_values) / len(loser_values) if loser_values else 0.0

    sorted_winners = sorted(
        winners, key=lambda trade: safe_float(trade.get("net_profit")), reverse=True
    )
    sorted_losers = sorted(
        losers, key=lambda trade: safe_float(trade.get("net_profit"))
    )

    monthly_groups = {}
    for trade in trades:
        try:
            month = pd.Timestamp(trade.get("exit_date")).strftime("%Y-%m")
        except Exception:
            month = "BRAK_DATY"
        monthly_groups.setdefault(month, []).append(trade)

    monthly_breakdown = {}
    for month in sorted(monthly_groups):
        month_trades = monthly_groups[month]
        stats = _trade_group_statistics(month_trades)
        stats["total_costs"] = sum(
            safe_float(trade.get("buy_commission"))
            + safe_float(trade.get("sell_commission"))
            + safe_float(trade.get("buy_slippage"))
            + safe_float(trade.get("sell_slippage"))
            for trade in month_trades
        )
        monthly_breakdown[month] = stats

    return {
        "winning_trades": len(winners),
        "losing_trades": len(losers),
        "breakeven_trades": len(breakeven),
        "average_win": average_win,
        "average_loss": average_loss,
        "win_loss_ratio": (
            average_win / abs(average_loss) if average_loss < 0 else None
        ),
        "median_trade": float(pd.Series(net_values).median()) if net_values else 0.0,
        "average_mae_pct": sum(mae_values) / len(mae_values) if mae_values else 0.0,
        "median_mae_pct": float(pd.Series(mae_values).median()) if mae_values else 0.0,
        "average_mfe_pct": sum(mfe_values) / len(mfe_values) if mfe_values else 0.0,
        "median_mfe_pct": float(pd.Series(mfe_values).median()) if mfe_values else 0.0,
        "average_mae_pl": sum(mae_pl_values) / len(mae_pl_values) if mae_pl_values else 0.0,
        "average_mfe_pl": sum(mfe_pl_values) / len(mfe_pl_values) if mfe_pl_values else 0.0,
        "best_trade": _trade_brief(sorted_winners[0]) if sorted_winners else None,
        "worst_trade": _trade_brief(sorted_losers[0]) if sorted_losers else None,
        "top_winners": [_trade_brief(trade) for trade in sorted_winners[:5]],
        "top_losers": [_trade_brief(trade) for trade in sorted_losers[:5]],
        "monthly_breakdown": monthly_breakdown
    }


def summarize_period(
    starting_capital,
    ending_capital,
    equity_curve,
    trades,
    include_trade_diagnostics=True
):
    net_return = (
        (ending_capital / starting_capital) - 1
    ) * 100 if starting_capital else 0.0

    gross_profit = sum(
        trade["gross_profit"] for trade in trades
    )

    net_profit = sum(
        trade["net_profit"] for trade in trades
    )

    total_commission = sum(
        trade["buy_commission"] + trade["sell_commission"]
        for trade in trades
    )

    total_slippage = sum(
        trade["buy_slippage"] + trade["sell_slippage"]
        for trade in trades
    )

    total_buy_gross = sum(
        trade.get("buy_gross", 0.0) for trade in trades
    )

    total_sell_gross = sum(
        trade.get("sell_gross", 0.0) for trade in trades
    )

    total_buy_commission = sum(
        trade["buy_commission"] for trade in trades
    )

    total_sell_commission = sum(
        trade["sell_commission"] for trade in trades
    )

    total_buy_slippage = sum(
        trade["buy_slippage"] for trade in trades
    )

    total_sell_slippage = sum(
        trade["sell_slippage"] for trade in trades
    )

    total_transaction_costs = total_commission + total_slippage

    average_transaction_cost = (
        total_transaction_costs / len(trades) if trades else 0.0
    )

    transaction_cost_pct = (
        total_transaction_costs / starting_capital * 100
        if starting_capital else 0.0
    )

    winners = [
        trade for trade in trades
        if trade["net_profit"] > 0
    ]

    average_trade = (
        net_profit / len(trades)
        if trades else 0.0
    )

    win_rate = (
        len(winners) / len(trades) * 100
        if trades else 0.0
    )

    score_breakdown = {}

    for score in range(11):
        group = [
            trade for trade in trades
            if trade.get("entry_score") == score
        ]

        if not group:
            continue

        group_net_profit = sum(
            trade["net_profit"] for trade in group
        )

        group_wins = sum(
            1 for trade in group
            if trade["net_profit"] > 0
        )

        group_stats = _trade_group_statistics(group)
        score_breakdown[score] = {
            "trades": len(group),
            "net_profit": group_net_profit,
            "average_net": group_net_profit / len(group),
            "win_rate": group_wins / len(group) * 100,
            "average_win": group_stats["average_win"],
            "average_loss": group_stats["average_loss"],
            "win_loss_ratio": group_stats.get("win_loss_ratio"),
            "median_net": group_stats["median_net"],
            "profit_factor": group_stats["profit_factor"],
            "average_mae_pct": sum(
                safe_float(trade.get("mae_pct")) for trade in group
            ) / len(group),
            "average_mfe_pct": sum(
                safe_float(trade.get("mfe_pct")) for trade in group
            ) / len(group)
        }

    gross_return = (
        (net_profit + total_commission + total_slippage)
        / starting_capital
    ) * 100 if starting_capital else 0.0

    return {
        "starting_capital": starting_capital,
        "ending_capital": ending_capital,
        "capital": ending_capital,
        "return": net_return,
        "gross_return": gross_return,
        "drawdown": max_drawdown(equity_curve),
        "trades": len(trades),
        "win_rate": win_rate,
        "average_trade": average_trade,
        "profit_factor": calculate_profit_factor(trades),
        "score_breakdown": score_breakdown,
        "equity_curve": equity_curve,
        "gross_profit": gross_profit,
        "net_profit": net_profit,
        "total_commission": total_commission,
        "total_slippage": total_slippage,
        "total_transaction_costs": total_transaction_costs,
        "total_buy_gross": total_buy_gross,
        "total_sell_gross": total_sell_gross,
        "total_turnover": total_buy_gross + total_sell_gross,
        "total_buy_commission": total_buy_commission,
        "total_sell_commission": total_sell_commission,
        "total_buy_slippage": total_buy_slippage,
        "total_sell_slippage": total_sell_slippage,
        "average_transaction_cost": average_transaction_cost,
        "transaction_cost_pct": transaction_cost_pct,
        "trades_by_ticker": dict(
            Counter(trade["ticker"] for trade in trades)
        ),
        "trade_diagnostics": (
            build_trade_diagnostics(trades)
            if include_trade_diagnostics else {}
        )
    }


# ============================================================
# PRZYGOTOWANIE RYNKU
# ============================================================

def prepare_market(instruments):
    market = {}

    print("\nBACKTEST: pobieranie danych historycznych...")

    for index, ticker in enumerate(instruments, start=1):
        print(
            f"[{index}/{len(instruments)}] "
            f"Pobieranie {ticker}..."
        )

        history = download_history(ticker)

        if history is None:
            continue

        try:
            market[ticker] = calculate_indicators(history)
        except Exception as error:
            print(f"BACKTEST {ticker}: błąd wskaźników: {error}")

    return market


def build_market_calendar(market):
    dates = set()

    for data in market.values():
        dates.update(data.index)

    return sorted(dates)


# ============================================================
# WARTOŚĆ PORTFELA
# ============================================================

def get_position_value(position):
    price = safe_float(position.get("last_price"))

    if price <= 0:
        return 0.0

    return apply_sell_cost(
        price,
        position["shares"]
    )


def calculate_portfolio_value(cash, positions):
    return cash + sum(
        get_position_value(position)
        for position in positions.values()
    )


# ============================================================
# ROZLICZANIE TRANSAKCJI
# ============================================================

def close_position(
    ticker,
    position,
    exit_date,
    exit_price,
    cash,
    trades
):
    shares = position["shares"]

    buy_costs = transaction_cost_breakdown(
        position["entry_price"],
        shares
    )

    sell_costs = transaction_cost_breakdown(
        exit_price,
        shares
    )

    gross_buy = buy_costs["gross"]
    gross_sell = sell_costs["gross"]

    net_buy = (
        gross_buy
        + buy_costs["commission"]
        + buy_costs["slippage"]
    )

    net_sell = (
        gross_sell
        - sell_costs["commission"]
        - sell_costs["slippage"]
    )

    gross_profit = gross_sell - gross_buy
    net_profit = net_sell - net_buy

    cash += net_sell

    trades.append({
        "ticker": ticker,
        "entry_date": position["entry_date"],
        "exit_date": exit_date,
        "entry_price": position["entry_price"],
        "exit_price": exit_price,
        "shares": shares,
        "entry_score": int(position.get("score", 0)),
        "entry_confirmed": int(position.get("confirmed", 0)),
        "gross_profit": gross_profit,
        "net_profit": net_profit,
        "buy_gross": gross_buy,
        "sell_gross": gross_sell,
        "buy_cost": (
            buy_costs["commission"] + buy_costs["slippage"]
        ),
        "sell_cost": (
            sell_costs["commission"] + sell_costs["slippage"]
        ),
        "buy_commission": buy_costs["commission"],
        "sell_commission": sell_costs["commission"],
        "buy_slippage": buy_costs["slippage"],
        "sell_slippage": sell_costs["slippage"],
        "min_low_price": safe_float(position.get("min_low_price", position["entry_price"])),
        "max_high_price": safe_float(position.get("max_high_price", position["entry_price"])),
        "mae_pct": (
            (safe_float(position.get("min_low_price", position["entry_price"]))
             / position["entry_price"] - 1) * 100
        ),
        "mfe_pct": (
            (safe_float(position.get("max_high_price", position["entry_price"]))
             / position["entry_price"] - 1) * 100
        ),
        "mae_pl": (
            safe_float(position.get("min_low_price", position["entry_price"]))
            - position["entry_price"]
        ) * shares,
        "mfe_pl": (
            safe_float(position.get("max_high_price", position["entry_price"]))
            - position["entry_price"]
        ) * shares,
        "mae_date": str(position.get("mae_date", position["entry_date"])),
        "mfe_date": str(position.get("mfe_date", position["entry_date"]))
    })

    return cash


# ============================================================
# SYMULACJA PORTFELA
# ============================================================

def run_portfolio_simulation(
    market,
    calendar,
    start_date,
    end_date,
    holding_sessions,
    score_filter=None,
    min_confirmation=2,
    entry_delay_sessions=0,
    include_trade_details=False
):
    if holding_sessions < 1:
        raise ValueError(
            "holding_sessions musi wynosić co najmniej 1."
        )

    if min_confirmation not in (2, 3):
        raise ValueError(
            "min_confirmation musi wynosić 2 lub 3."
        )

    if entry_delay_sessions not in (0, 1):
        raise ValueError(
            "entry_delay_sessions musi wynosić 0 lub 1."
        )

    cash = INITIAL_CAPITAL
    positions = {}
    trades = []
    equity_curve = [INITIAL_CAPITAL]
    last_prices = {}

    simulation_dates = [
        date for date in calendar
        if start_date <= date <= end_date
    ]

    for date in simulation_dates:

        # ----------------------------------------------------
        # SYGNAŁY: dane dostępne przed dzisiejszą sesją
        # ----------------------------------------------------

        candidates = []

        for ticker, data in market.items():

            if ticker in positions:
                continue

            if date not in data.index:
                continue

            entry_price = safe_float(data.at[date, "Open"])

            if entry_price <= 0:
                continue

            available = data.loc[data.index < date]

            if len(available) < MIN_SIGNAL_HISTORY:
                continue

            signal_index = (
                len(available) - 1 - entry_delay_sessions
            )

            if signal_index < 1:
                continue

            current_row = available.iloc[signal_index]
            previous_row = available.iloc[signal_index - 1]
            latest_row = available.iloc[-1]

            required_columns = [
                "Close", "SMA20", "SMA50", "RSI",
                "MACD", "MACD_SIGNAL", "MOMENTUM_5",
                "MOMENTUM_20", "VOLATILITY", "CONFIRMED_DAYS"
            ]

            if current_row[required_columns].isna().any():
                continue

            if previous_row[required_columns].isna().any():
                continue

            if latest_row[required_columns].isna().any():
                continue

            current_signal = calculate_signal(current_row)
            previous_signal = calculate_signal(previous_row)
            latest_signal = calculate_signal(latest_row)

            current_qualifies = (
                current_signal["score"] >= 7
                and current_signal["confirmed"] >= min_confirmation
            )

            previous_qualifies = (
                previous_signal["score"] >= 7
                and previous_signal["confirmed"] >= min_confirmation
            )

            is_new_signal = (
                current_qualifies
                and not previous_qualifies
            )

            if not is_new_signal:
                continue

            # Przy opóźnionym wejściu sygnał musi nadal
            # spełniać warunki w dniu poprzedzającym zakup.
            if entry_delay_sessions > 0:
                latest_qualifies = (
                    latest_signal["score"] >= 7
                    and latest_signal["confirmed"] >= min_confirmation
                )

                if not latest_qualifies:
                    continue

            # Filtry punktacji A/B/C.
            # Punktacja pochodzi z ostatniej dostępnej sesji,
            # czyli z momentu faktycznego wejścia.
            score = int(latest_signal["score"])

            if score_filter == "exclude_9" and score == 9:
                continue

            if score_filter == "only_7_8" and score not in (7, 8):
                continue

            candidates.append({
                "ticker": ticker,
                "score": score,
                "confirmed": int(latest_signal["confirmed"]),
                "entry_price": entry_price
            })

        candidates.sort(
            key=lambda item: (
                item["score"],
                item["confirmed"]
            ),
            reverse=True
        )

        # ----------------------------------------------------
        # ZAKUPY: wykonanie na Open
        # ----------------------------------------------------

        for candidate in candidates:

            if len(positions) >= MAX_POSITIONS:
                break

            ticker = candidate["ticker"]
            price = candidate["entry_price"]

            if ticker in positions:
                continue

            portfolio_value = calculate_portfolio_value(
                cash,
                positions
            )

            max_position_value = (
                portfolio_value * MAX_POSITION_WEIGHT
            )

            minimum_cash = (
                portfolio_value * MIN_CASH_WEIGHT
            )

            available_cash = cash - minimum_cash

            budget = min(
                max_position_value,
                available_cash
            )

            if budget <= 0:
                continue

            estimated_unit_cost = (
                price * (
                    1 + COMMISSION_RATE + SLIPPAGE_RATE
                )
            )

            shares = math.floor(
                budget / estimated_unit_cost
            )

            if shares <= 0:
                continue

            total_cost = apply_buy_cost(price, shares)

            if total_cost > available_cash:
                continue

            cash -= total_cost

            ticker_dates = market[ticker].index
            future_sessions = ticker_dates[
                ticker_dates >= date
            ]

            planned_exit_date = (
                future_sessions[holding_sessions - 1]
                if len(future_sessions) >= holding_sessions
                else None
            )

            positions[ticker] = {
                "ticker": ticker,
                "entry_date": date,
                "entry_price": price,
                "shares": shares,
                "last_price": price,
                "planned_exit_date": planned_exit_date,
                "score": candidate["score"],
                "confirmed": candidate["confirmed"],
                "min_low_price": price,
                "max_high_price": price,
                "mae_date": date,
                "mfe_date": date
            }

        # ----------------------------------------------------
        # SPRZEDAŻE: wykonanie na Close
        # ----------------------------------------------------

        for ticker, position in list(positions.items()):

            data = market[ticker]

            if date in data.index:
                day_low = safe_float(data.at[date, "Low"])
                day_high = safe_float(data.at[date, "High"])

                if day_low > 0 and day_low < safe_float(position.get("min_low_price")):
                    position["min_low_price"] = day_low
                    position["mae_date"] = date

                if day_high > 0 and day_high > safe_float(position.get("max_high_price")):
                    position["max_high_price"] = day_high
                    position["mfe_date"] = date

            exit_date = position.get("planned_exit_date")

            if exit_date is None or date < exit_date:
                continue

            if date not in data.index:
                continue

            exit_price = safe_float(data.at[date, "Close"])

            if exit_price <= 0:
                continue

            cash = close_position(
                ticker,
                position,
                date,
                exit_price,
                cash,
                trades
            )

            del positions[ticker]

        # ----------------------------------------------------
        # WYCENA NA KONIEC SESJI
        # ----------------------------------------------------

        for ticker, data in market.items():
            if date in data.index:
                close_price = safe_float(data.at[date, "Close"])

                if close_price > 0:
                    last_prices[ticker] = close_price

        for ticker, position in positions.items():
            if ticker in last_prices:
                position["last_price"] = last_prices[ticker]

        equity = calculate_portfolio_value(cash, positions)
        equity_curve.append(equity)

    # ========================================================
    # KOŃCOWA LIKWIDACJA
    # ========================================================

    for ticker, position in list(positions.items()):

        data = market[ticker]
        available = data.loc[data.index <= end_date]

        if available.empty:
            continue

        exit_date = available.index[-1]
        exit_price = safe_float(available.iloc[-1]["Close"])

        if exit_price <= 0:
            continue

        cash = close_position(
            ticker,
            position,
            exit_date,
            exit_price,
            cash,
            trades
        )

        del positions[ticker]

    ending_capital = cash
    equity_curve.append(ending_capital)

    result = summarize_period(
        INITIAL_CAPITAL,
        ending_capital,
        equity_curve,
        trades
    )

    reconciliation = (
        ending_capital
        - INITIAL_CAPITAL
        - result["net_profit"]
    )

    result["reconciliation_error"] = reconciliation

    if include_trade_details:
        result["trade_details"] = trades

    return result


# ============================================================
# BENCHMARK EW_UNIVERSE
# ============================================================

def benchmark_return(market, start_date, end_date, *, fixed_sessions=None):
    """EW_UNIVERSE od otwarcia pierwszej sesji do zamknięcia ostatniej."""
    try:
        start = pd.Timestamp(start_date).normalize()
        end = pd.Timestamp(end_date).normalize()
        lookback_start = end - pd.DateOffset(years=2)
        if not lookback_start <= start <= end:
            print(f"BACKTEST: nieprawidłowy zakres dat {BENCHMARK}.")
            return None

        close_by_ticker = {}
        first_opens = {}
        sessions = set()

        for ticker, data in market.items():
            if not isinstance(data, pd.DataFrame) or "Close" not in data.columns:
                continue

            window = data.loc[(data.index >= lookback_start) & (data.index <= end)]
            sessions.update(window.index[window.index >= start])
            close = pd.to_numeric(window["Close"], errors="coerce")
            close = close.where((close > 0) & (close < float("inf")))

            # Próg historii dotyczy tylko notowań dostępnych do końca testu.
            if fixed_sessions is None and close.count() < MIN_SESSIONS:
                continue
            close_by_ticker[ticker] = close.loc[close.index >= start]
            if start in window.index and "Open" in window.columns:
                opening = safe_float(window.at[start, "Open"])
                if opening > 0:
                    first_opens[ticker] = opening

        if len(close_by_ticker) < 10:
            print(
                f"BACKTEST: za mało instrumentów do zbudowania "
                f"{BENCHMARK} ({len(close_by_ticker)})."
            )
            return None

        # W walk-forward skład już ustalono przed pierwszym otwarciem.
        if fixed_sessions is not None:
            sessions = set(fixed_sessions)
        if start not in sessions or end not in sessions:
            print(f"BACKTEST: brak sesji granicznej {BENCHMARK} ({start.date()} - {end.date()}).")
            return None

        # Pierwszego dnia portfel może wejść na otwarciu. Później liczymy
        # od poprzedniego zamknięcia, uwzględniając również ruch nocny.
        prices = pd.DataFrame(close_by_ticker).reindex(sorted(sessions))
        bases = prices.shift(1)
        bases.loc[start] = pd.Series(first_opens, dtype=float).reindex(prices.columns)
        daily_returns = (prices / bases - 1).replace(
            [float("inf"), float("-inf")], float("nan")
        )
        if fixed_sessions is not None and (daily_returns.count(axis=1) < 10).any():
            print("WALK-FORWARD: mniej niż 10 zwrotów w co najmniej jednej sesji.")
            return None
        mean_returns = daily_returns.mean(axis=1, skipna=True)
        missing = mean_returns.index[mean_returns.isna()]
        if len(missing):
            print(f"BACKTEST: brak stóp zwrotu {BENCHMARK} w dniu {missing[0].date()}.")
            return None

        print(
            f"BACKTEST: {BENCHMARK} | "
            f"{len(close_by_ticker)} instrumentów | "
            f"{len(mean_returns)} sesji | "
            f"{start.date()} (otwarcie) - {end.date()} (zamknięcie) | "
            f"indeks równoważony"
        )
        return float(((1.0 + mean_returns).prod() - 1.0) * 100)

    except Exception as error:
        print(f"BACKTEST: błąd benchmarku {BENCHMARK}: {error}")
        return None


# ============================================================
# EKSPERYMENT ZASAD WYJŚCIA (TE SAME WEJŚCIA)
# ============================================================

def replay_fixed_trades_with_exit_policy(
    market,
    trades,
    stop_loss_pct=None,
    take_profit_pct=None
):
    """Testuje wyjście SL/TP na stałej liście wejść i wielkości pozycji.

    Wykorzystuje dzienne OHLC. Jeśli SL i TP zostaną naruszone w tej samej
    świecy, przyjmuje konserwatywnie SL jako pierwszy. Przy luce przez poziom
    realizuje wyjście po cenie Open. Koszty pozostają takie jak w bazowym modelu.
    """
    if stop_loss_pct is not None and stop_loss_pct <= 0:
        raise ValueError("stop_loss_pct musi być dodatni.")
    if take_profit_pct is not None and take_profit_pct <= 0:
        raise ValueError("take_profit_pct musi być dodatni.")

    adjusted_trades = []
    stop_exits = 0
    target_exits = 0
    time_exits = 0

    for trade in trades:
        ticker = trade["ticker"]
        data = market.get(ticker)
        if data is None or data.empty:
            raise ValueError(
                f"Brak danych OHLC dla transakcji {ticker}."
            )

        entry_date = pd.Timestamp(trade["entry_date"]).normalize()
        base_exit_date = pd.Timestamp(trade["exit_date"]).normalize()
        entry_price = safe_float(trade["entry_price"])
        shares = int(trade["shares"])

        if entry_price <= 0 or shares <= 0:
            raise ValueError(
                f"Nieprawidłowa cena wejścia lub liczba akcji: {ticker}."
            )

        stop_price = (
            entry_price * (1 - stop_loss_pct / 100)
            if stop_loss_pct is not None else None
        )
        target_price = (
            entry_price * (1 + take_profit_pct / 100)
            if take_profit_pct is not None else None
        )

        period = data.loc[
            (data.index >= entry_date)
            & (data.index <= base_exit_date)
        ]

        exit_price = safe_float(trade["exit_price"])
        exit_date = base_exit_date
        if period.empty:
            raise ValueError(
                f"Brak świec w okresie transakcji: {ticker}."
            )

        exit_reason = "TIME"
        min_low = entry_price
        max_high = entry_price
        mae_date = entry_date
        mfe_date = entry_date

        for date, row in period.iterrows():
            day_open = safe_float(row.get("Open"))
            day_low = safe_float(row.get("Low"))
            day_high = safe_float(row.get("High"))

            if day_low > 0 and day_low < min_low:
                min_low = day_low
                mae_date = date
            if day_high > 0 and day_high > max_high:
                max_high = day_high
                mfe_date = date

            # Dzienna świeca nie pokazuje kolejności ruchu. Gdy oba poziomy
            # zostały dotknięte, pierwszeństwo ma stop-loss (wariant ostrożny).
            stop_hit = False
            target_hit = False

            if stop_price is not None:
                if day_open > 0 and day_open <= stop_price:
                    exit_price = day_open
                    exit_reason = "STOP_GAP"
                    stop_hit = True
                elif day_low > 0 and day_low <= stop_price:
                    exit_price = stop_price
                    exit_reason = "STOP"
                    stop_hit = True

            if stop_hit:
                exit_date = pd.Timestamp(date).normalize()
                break

            if target_price is not None:
                if day_open > 0 and day_open >= target_price:
                    exit_price = day_open
                    exit_reason = "TARGET_GAP"
                    target_hit = True
                elif day_high > 0 and day_high >= target_price:
                    exit_price = target_price
                    exit_reason = "TARGET"
                    target_hit = True

            if target_hit:
                exit_date = pd.Timestamp(date).normalize()
                break

        if exit_reason.startswith("STOP"):
            stop_exits += 1
        elif exit_reason.startswith("TARGET"):
            target_exits += 1
        else:
            time_exits += 1
            # Dla wyjścia czasowego utrzymujemy bazową cenę zamknięcia.
            exit_price = safe_float(trade["exit_price"])
            exit_date = base_exit_date

        buy = transaction_cost_breakdown(entry_price, shares)
        sell = transaction_cost_breakdown(exit_price, shares)

        gross_profit = sell["gross"] - buy["gross"]
        net_profit = (
            gross_profit
            - buy["commission"]
            - buy["slippage"]
            - sell["commission"]
            - sell["slippage"]
        )

        adjusted = dict(trade)
        adjusted.update({
            "exit_date": exit_date,
            "exit_price": exit_price,
            "exit_reason": exit_reason,
            "gross_profit": gross_profit,
            "net_profit": net_profit,
            "buy_commission": buy["commission"],
            "sell_commission": sell["commission"],
            "buy_slippage": buy["slippage"],
            "sell_slippage": sell["slippage"],
            "mae_pct": (min_low / entry_price - 1) * 100,
            "mfe_pct": (max_high / entry_price - 1) * 100,
            "mae_pl": (min_low - entry_price) * shares,
            "mfe_pl": (max_high - entry_price) * shares,
            "mae_date": mae_date,
            "mfe_date": mfe_date
        })
        adjusted_trades.append(adjusted)

    if len(adjusted_trades) != len(trades):
        raise ValueError(
            "Test wyjść nie rozliczył wszystkich transakcji bazowych."
        )

    stats = _trade_group_statistics(adjusted_trades)
    net_profit = sum(
        safe_float(trade.get("net_profit")) for trade in adjusted_trades
    )
    gross_profit = sum(
        safe_float(trade.get("gross_profit")) for trade in adjusted_trades
    )

    return {
        "trades": len(adjusted_trades),
        "net_profit": net_profit,
        "gross_profit": gross_profit,
        "net_return_on_initial_capital": (
            net_profit / INITIAL_CAPITAL * 100 if INITIAL_CAPITAL else 0.0
        ),
        "average_net": stats["average_net"],
        "median_net": stats["median_net"],
        "win_rate": stats["win_rate"],
        "profit_factor": stats["profit_factor"],
        "stop_exits": stop_exits,
        "target_exits": target_exits,
        "time_exits": time_exits,
        "average_mae_pct": (
            sum(safe_float(t.get("mae_pct")) for t in adjusted_trades)
            / len(adjusted_trades) if adjusted_trades else 0.0
        ),
        "average_mfe_pct": (
            sum(safe_float(t.get("mfe_pct")) for t in adjusted_trades)
            / len(adjusted_trades) if adjusted_trades else 0.0
        )
    }


def run_exit_policy_comparison(market, fixed_trades):
    """Mały zestaw testów wyjścia na tych samych wejściach OOS."""
    policies = {
        "A_time_only_3_sessions": (None, None),
        "B_stop_2_pct": (2.0, None),
        "C_stop_3_pct": (3.0, None),
        "D_target_2_pct": (None, 2.0),
        "E_target_3_pct": (None, 3.0),
        "F_stop_2_target_3": (2.0, 3.0),
        "G_stop_3_target_4": (3.0, 4.0)
    }

    return {
        name: replay_fixed_trades_with_exit_policy(
            market,
            fixed_trades,
            stop_loss_pct=stop_loss,
            take_profit_pct=take_profit
        )
        for name, (stop_loss, take_profit) in policies.items()
    }


# ============================================================
# EKSPERYMENT WRAŻLIWOŚCI NA KOSZTY
# ============================================================

def replay_fixed_trades_with_costs(
    market,
    calendar,
    test_start,
    test_end,
    trades,
    commission_rate,
    slippage_rate
):
    """Przelicza identyczne transakcje przy zadanych kosztach."""

    entries_by_date = {}
    exits_by_date = {}

    def date_key(value):
        return pd.Timestamp(value).normalize()

    for trade_index, trade in enumerate(trades):
        entry_date = date_key(trade["entry_date"])
        exit_date = date_key(trade["exit_date"])

        if entry_date < date_key(test_start) or entry_date > date_key(test_end):
            raise ValueError(
                f"Transakcja {trade['ticker']} ma datę wejścia poza okresem OOS."
            )

        if exit_date < date_key(test_start) or exit_date > date_key(test_end):
            raise ValueError(
                f"Transakcja {trade['ticker']} ma datę wyjścia poza okresem OOS."
            )

        entries_by_date.setdefault(entry_date, []).append(
            (trade_index, trade)
        )
        exits_by_date.setdefault(exit_date, []).append(
            (trade_index, trade)
        )

    cash = INITIAL_CAPITAL
    open_positions = {}
    last_prices = {}
    adjusted_trades = []
    equity_curve = [INITIAL_CAPITAL]

    simulation_dates = [
        date_key(date)
        for date in calendar
        if date_key(test_start) <= date_key(date) <= date_key(test_end)
    ]

    def calculate_costs(price, shares):
        gross = price * shares
        commission = gross * commission_rate
        slippage = gross * slippage_rate

        return {
            "gross": gross,
            "commission": commission,
            "slippage": slippage
        }

    for date in simulation_dates:

        # Zakupy są rozliczane na Open, tak jak w głównej symulacji.
        for trade_index, trade in entries_by_date.get(date, []):
            shares = int(trade["shares"])
            entry_price = safe_float(trade["entry_price"])

            if shares <= 0 or entry_price <= 0:
                raise ValueError(
                    f"Nieprawidłowa transakcja wejścia: {trade['ticker']}."
                )

            buy = calculate_costs(entry_price, shares)
            cash -= buy["gross"] + buy["commission"] + buy["slippage"]

            open_positions[trade_index] = {
                "ticker": trade["ticker"],
                "shares": shares,
                "trade": trade
            }

        # Aktualizacja ostatnich dostępnych cen zamknięcia.
        for ticker, data in market.items():
            if date in data.index:
                close_price = safe_float(data.at[date, "Close"])
                if close_price > 0:
                    last_prices[ticker] = close_price

        # Sprzedaże są rozliczane na Close.
        for trade_index, trade in exits_by_date.get(date, []):
            position = open_positions.pop(trade_index, None)

            if position is None:
                raise ValueError(
                    f"Brak otwartej pozycji przy sprzedaży: {trade['ticker']}."
                )

            shares = position["shares"]
            exit_price = safe_float(trade["exit_price"])
            entry_price = safe_float(trade["entry_price"])

            if exit_price <= 0:
                raise ValueError(
                    f"Nieprawidłowa cena wyjścia: {trade['ticker']}."
                )

            buy = calculate_costs(entry_price, shares)
            sell = calculate_costs(exit_price, shares)

            cash += sell["gross"] - sell["commission"] - sell["slippage"]

            gross_profit = sell["gross"] - buy["gross"]
            net_profit = (
                gross_profit
                - buy["commission"]
                - buy["slippage"]
                - sell["commission"]
                - sell["slippage"]
            )

            adjusted = dict(trade)
            adjusted.update({
                "gross_profit": gross_profit,
                "net_profit": net_profit,
                "buy_gross": buy["gross"],
                "sell_gross": sell["gross"],
                "buy_cost": buy["commission"] + buy["slippage"],
                "sell_cost": sell["commission"] + sell["slippage"],
                "buy_commission": buy["commission"],
                "sell_commission": sell["commission"],
                "buy_slippage": buy["slippage"],
                "sell_slippage": sell["slippage"]
            })
            adjusted_trades.append(adjusted)

        # Wycena na koniec sesji z kosztami hipotetycznej likwidacji.
        equity = cash

        for position in open_positions.values():
            ticker = position["ticker"]
            price = last_prices.get(ticker, position["trade"]["entry_price"])
            value = safe_float(price) * position["shares"]
            liquidation_cost = value * (commission_rate + slippage_rate)
            equity += value - liquidation_cost

        equity_curve.append(equity)

    if open_positions:
        raise ValueError(
            "Test kosztów zakończył się z nierozliczonymi pozycjami."
        )

    if len(adjusted_trades) != len(trades):
        raise ValueError(
            "Liczba rozliczonych transakcji różni się od bazowej."
        )

    ending_capital = cash

    result = summarize_period(
        INITIAL_CAPITAL,
        ending_capital,
        equity_curve,
        adjusted_trades,
        include_trade_diagnostics=False
    )

    result["reconciliation_error"] = (
        ending_capital
        - INITIAL_CAPITAL
        - result["net_profit"]
    )

    return result


def run_cost_sensitivity_comparison(
    market,
    calendar,
    test_start,
    test_end,
    holding_sessions=5
):
    """Porównuje koszty na dokładnie tej samej liście transakcji."""

    # Siatka kosztów: każda kombinacja korzysta z dokładnie tych
    # samych dat, cen i liczby akcji. Stawki dotyczą JEDNEJ strony
    # transakcji (osobno zakup i sprzedaż).
    commission_rates = (0.0, 0.0005, 0.001, 0.0015, 0.002, 0.003)
    slippage_rates = (0.0, 0.0005, 0.001)

    scenarios = {}
    for commission in commission_rates:
        for slippage in slippage_rates:
            name = (
                f"commission_{commission * 100:.2f}%"
                f"__slippage_{slippage * 100:.2f}%"
            )
            scenarios[name] = (commission, slippage)

    baseline = run_portfolio_simulation(
        market,
        calendar,
        test_start,
        test_end,
        holding_sessions,
        include_trade_details=True
    )

    fixed_trades = baseline["trade_details"]
    results = {}

    for name, (commission, slippage) in scenarios.items():
        results[name] = replay_fixed_trades_with_costs(
            market,
            calendar,
            test_start,
            test_end,
            fixed_trades,
            commission,
            slippage
        )

    return results


# ============================================================
# GŁÓWNY BACKTEST
# ============================================================

def empty_backtest_report(instruments_count=0, calendar_sessions=0):
    return {
        "version": VERSION,
        "instruments": instruments_count,
        "calendar_sessions": calendar_sessions,
        "train": {},
        "out_of_sample": {},
        "benchmark": None,
        "benchmark_name": BENCHMARK,
        "test_start": None,
        "test_end": None,
        "costs_included": True,
        "commission_rate": COMMISSION_RATE,
        "slippage_rate": SLIPPAGE_RATE,
        "holding_sessions": DEFAULT_HOLDING_SESSIONS,
        "holding_comparison": {},
        "score_filter_comparison": {},
        "confirmation_comparison": {},
        "entry_timing_comparison": {},
        "cost_sensitivity_comparison": {},
        "exit_policy_comparison": {}
    }


def walk_forward(market, calendar, split, requested):
    """Trzy rozłączne okna OOS, stałe parametry i rosnąca historia."""
    history = list(calendar[:split])
    oos = list(calendar[split:])
    if not history or len(oos) < 3 * DEFAULT_HOLDING_SESSIONS:
        return []

    folds = []
    for i in range(3):
        dates = oos[len(oos) * i // 3:len(oos) * (i + 1) // 3]
        start, end = dates[0], dates[-1]
        print(f"WALK-FORWARD {i+1}/3 | {start.date()} - {end.date()}", flush=True)
        eligible = {}
        gaps = 0
        invalid = 0
        for ticker, data in market.items():
            # Nie używamy wskaźników z pełnej próby ani późniejszych notowań.
            prices = data.loc[data.index <= end, ["Open", "High", "Low", "Close", "Volume"]]
            prices = prices.replace([math.inf, -math.inf], float("nan"))
            valid = (
                prices.notna().all(axis=1)
                & (prices["Low"] > 0) & (prices["Volume"] >= 0)
                & (prices["Low"] <= prices[["Open", "Close"]].min(axis=1))
                & (prices["High"] >= prices[["Open", "Close"]].max(axis=1))
            )
            invalid += int((~valid).sum())
            prices = prices.loc[valid]
            past = prices.loc[(prices.index < start) &
                              (prices.index >= start - pd.DateOffset(years=2))]
            if len(past) < MIN_SESSIONS:
                continue
            gaps += len(dates) - int(prices.index.isin(dates).sum())
            eligible[ticker] = calculate_indicators(prices)

        fold = {
            "start": start, "end": end, "history_end": history[-1],
            "sessions": len(dates), "eligible": len(eligible),
            "missing": gaps, "invalid": invalid,
            "unavailable": requested - len(market),
            "benchmark": None, "portfolio": None, "scores": {},
        }
        folds.append(fold)
        history = history + dates
        if len(eligible) < 10:
            continue

        result = run_portfolio_simulation(
            eligible, history, start, end, DEFAULT_HOLDING_SESSIONS,
            include_trade_details=True,
        )
        if abs(result["reconciliation_error"]) > 0.01 or any(
            not start <= trade["entry_date"] <= trade["exit_date"] <= end
            for trade in result["trade_details"]
        ):
            raise ValueError("Niespójne daty lub saldo w teście walk-forward")
        fold.update(
            portfolio=result["return"], trades=result["trades"],
            scores=result["score_breakdown"],
            benchmark=benchmark_return(eligible, start, end, fixed_sessions=dates),
        )
    return folds


def run_backtest(instruments):
    print("\n" + "=" * 65)
    print(f"MARKET AI v{VERSION} | BACKTEST PORTFELOWY")
    print("=" * 65)

    market = prepare_market(instruments)

    if not market:
        print("BACKTEST: brak danych do symulacji.")
        return empty_backtest_report()

    calendar = build_market_calendar(market)

    if len(calendar) < MIN_CALENDAR_SESSIONS:
        print(
            "BACKTEST: za mało sesji do wiarygodnego podziału."
        )

        return empty_backtest_report(
            len(market),
            len(calendar)
        )

    split_index = int(len(calendar) * 0.70)

    if split_index <= 60 or split_index >= len(calendar):
        print("BACKTEST: nieprawidłowy podział danych.")

        return empty_backtest_report(
            len(market),
            len(calendar)
        )

    train_start = calendar[60]
    train_end = calendar[split_index - 1]

    test_start = calendar[split_index]
    test_end = calendar[-1]

    print(f"\nInstrumenty: {len(market)}")
    print(f"Liczba sesji: {len(calendar)}")

    print(
        f"Okres treningowy: {train_start.date()} - "
        f"{train_end.date()}"
    )

    print(
        f"Okres testowy OOS: {test_start.date()} - "
        f"{test_end.date()}"
    )

    holding_comparison = {}

    for holding in HOLDING_PERIODS:

        print(
            f"\nBACKTEST: testowanie trzymania "
            f"pozycji przez {holding} sesji..."
        )

        train_result = run_portfolio_simulation(
            market,
            calendar,
            train_start,
            train_end,
            holding
        )

        test_result = run_portfolio_simulation(
            market,
            calendar,
            test_start,
            test_end,
            holding,
            include_trade_details=(holding == DEFAULT_HOLDING_SESSIONS)
        )

        holding_comparison[holding] = {
            "train": train_result,
            "out_of_sample": test_result
        }

    selected = holding_comparison[
        DEFAULT_HOLDING_SESSIONS
    ]

    # --------------------------------------------------------
    # EKSPERYMENT ZASAD WYJŚCIA NA TYCH SAMYCH WEJŚCIACH
    # --------------------------------------------------------

    fixed_entry_trades = selected["out_of_sample"].get("trade_details", [])
    exit_policy_comparison = run_exit_policy_comparison(
        market,
        fixed_entry_trades
    )

    baseline_exit_net = safe_float(
        exit_policy_comparison.get("A_time_only_3_sessions", {}).get("net_profit")
    )
    baseline_portfolio_net = safe_float(
        selected["out_of_sample"].get("net_profit")
    )
    if not math.isclose(
        baseline_exit_net,
        baseline_portfolio_net,
        rel_tol=0.0,
        abs_tol=0.01
    ):
        raise RuntimeError(
            "Test wyjść nie zgadza się z bazowym wynikiem transakcji: "
            f"{baseline_exit_net:.2f} vs {baseline_portfolio_net:.2f} PLN."
        )

    # --------------------------------------------------------
    # EKSPERYMENT FILTRA PUNKTACJI A/B/C
    # --------------------------------------------------------

    score_filter_comparison = {
        "A_baseline": selected["out_of_sample"],

        "B_exclude_9": run_portfolio_simulation(
            market,
            calendar,
            test_start,
            test_end,
            DEFAULT_HOLDING_SESSIONS,
            score_filter="exclude_9"
        ),

        "C_only_7_8": run_portfolio_simulation(
            market,
            calendar,
            test_start,
            test_end,
            DEFAULT_HOLDING_SESSIONS,
            score_filter="only_7_8"
        )
    }

    # --------------------------------------------------------
    # EKSPERYMENT POTWIERDZENIA 2/3 VS 3/3
    # --------------------------------------------------------

    confirmation_comparison = {
        "A_confirmation_2": selected["out_of_sample"],

        "B_confirmation_3": run_portfolio_simulation(
            market,
            calendar,
            test_start,
            test_end,
            DEFAULT_HOLDING_SESSIONS,
            min_confirmation=3
        )
    }

    # --------------------------------------------------------
    # EKSPERYMENT MOMENTU WEJŚCIA
    # --------------------------------------------------------

    entry_timing_comparison = {
        "A_immediate": selected["out_of_sample"],

        "B_delayed_1_session": run_portfolio_simulation(
            market,
            calendar,
            test_start,
            test_end,
            DEFAULT_HOLDING_SESSIONS,
            min_confirmation=2,
            entry_delay_sessions=1
        )
    }

    # --------------------------------------------------------
    # EKSPERYMENT WPŁYWU KOSZTÓW (OOS, 3 I 5 SESJI)
    # --------------------------------------------------------
    # Każdy wariant trzymania ma własną bazową listę transakcji.
    # W obrębie danego wariantu wszystkie 18 scenariuszy kosztów
    # odtwarza dokładnie te same daty, ceny i liczby akcji.

    cost_sensitivity_comparison = {}

    for holding in (3, 5):
        holding_cost_results = run_cost_sensitivity_comparison(
            market,
            calendar,
            test_start,
            test_end,
            holding_sessions=holding
        )

        for variant, result in holding_cost_results.items():
            cost_sensitivity_comparison[
                f"holding_{holding}_sessions__{variant}"
            ] = result

    benchmark = benchmark_return(
        market,
        test_start,
        test_end
    )

    report = {
        "version": VERSION,
        "instruments": len(market),
        "calendar_sessions": len(calendar),
        "train": selected["train"],
        "out_of_sample": selected["out_of_sample"],
        "walk_forward": walk_forward(market, calendar, split_index, len(instruments)),
        "benchmark": benchmark,
        "benchmark_name": BENCHMARK,
        "test_start": test_start,
        "test_end": test_end,
        "costs_included": True,
        "commission_rate": COMMISSION_RATE,
        "slippage_rate": SLIPPAGE_RATE,
        "holding_sessions": DEFAULT_HOLDING_SESSIONS,
        "holding_comparison": holding_comparison,
        "score_filter_comparison": score_filter_comparison,
        "confirmation_comparison": confirmation_comparison,
        "entry_timing_comparison": entry_timing_comparison,
        "cost_sensitivity_comparison": cost_sensitivity_comparison,
        "exit_policy_comparison": exit_policy_comparison
    }

    # ========================================================
    # RAPORT KONSOLI
    # ========================================================

    print("\n" + "=" * 65)
    print(f"WYNIKI BACKTESTU MARKET AI v{VERSION}")
    print("=" * 65)

    for holding in HOLDING_PERIODS:

        result = holding_comparison[holding]["out_of_sample"]

        print(f"\nTRZYMANIE: {holding} SESJI")

        print(
            f"Kapitał końcowy: "
            f"{result['ending_capital']:,.2f} PLN"
        )

        print(
            f"Stopa zwrotu netto portfela: "
            f"{result['return']:+.2f}%"
        )

        print(
            f"Stopa zwrotu brutto portfela: "
            f"{result['gross_return']:+.2f}%"
        )

        print(
            f"Maksymalne obsunięcie: "
            f"{result['drawdown']:.2f}%"
        )

        print(f"Liczba transakcji: {result['trades']}")
        print(f"Skuteczność: {result['win_rate']:.2f}%")
        print(f"Profit factor: {result['profit_factor']:.2f}")

        print(
            f"Średni wynik transakcji: "
            f"{result['average_trade']:+.2f} PLN"
        )

        print(
            f"Prowizje łącznie: "
            f"{result['total_commission']:,.2f} PLN"
        )

        print(
            f"Poślizg łącznie: "
            f"{result['total_slippage']:,.2f} PLN"
        )

        print(
            f"Wszystkie koszty: "
            f"{result['total_transaction_costs']:,.2f} PLN"
        )

        print(
            f"Wartość zakupów brutto: "
            f"{result['total_buy_gross']:,.2f} PLN"
        )

        print(
            f"Wartość sprzedaży brutto: "
            f"{result['total_sell_gross']:,.2f} PLN"
        )

        print(
            f"Łączny obrót (kupno + sprzedaż): "
            f"{result['total_turnover']:,.2f} PLN"
        )

        print(
            f"Prowizja kupno / sprzedaż: "
            f"{result['total_buy_commission']:,.2f} / "
            f"{result['total_sell_commission']:,.2f} PLN"
        )

        print(
            f"Poślizg kupno / sprzedaż: "
            f"{result['total_buy_slippage']:,.2f} / "
            f"{result['total_sell_slippage']:,.2f} PLN"
        )

        print(
            f"Średni koszt zamkniętej transakcji: "
            f"{result['average_transaction_cost']:,.2f} PLN"
        )

        print(
            f"Koszty jako część kapitału początkowego: "
            f"{result['transaction_cost_pct']:.2f}%"
        )

        print(
            f"Kontrola księgowa: "
            f"{result['reconciliation_error']:.8f} PLN"
        )

        if abs(result["reconciliation_error"]) > 0.01:
            print(
                "UWAGA: wynik portfela nie zgadza się "
                "z sumą transakcji!"
            )

        pf = result["profit_factor"]

        if math.isinf(pf):
            pf_text = "brak stratnych transakcji"
        else:
            pf_text = f"{pf:.2f}"

        print(f"Profit factor: {pf_text}")

        print("\nWYNIKI WEDŁUG PUNKTACJI SYGNAŁU:")

        for score, stats in sorted(
            result["score_breakdown"].items()
        ):
            print(
                f"Wynik {score}/10 | "
                f"Transakcje: {stats['trades']} | "
                f"Średni wynik: {stats['average_net']:+.2f} PLN | "
                f"Łączny wynik: {stats['net_profit']:+.2f} PLN | "
                f"Skuteczność: {stats['win_rate']:.1f}%"
            )

    # --------------------------------------------------------
    # RAPORT MAE / MFE I TESTÓW ZASAD WYJŚCIA
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("TESTY ZASAD WYJŚCIA (TE SAME WEJŚCIA, OOS, 3 SESJE)")
    print("Wyniki są sumą P/L na stałej liście wejść i liczbie akcji.")
    print("Nie przeliczają ponownie dostępności gotówki ani nowych wejść.")
    print("=" * 65)

    for variant, stats in exit_policy_comparison.items():
        pf = stats["profit_factor"]
        pf_text = "∞" if math.isinf(pf) else f"{pf:.2f}"
        print(
            f"{variant}: netto {stats['net_profit']:+,.2f} PLN | "
            f"zwrot od kapitału początkowego "
            f"{stats['net_return_on_initial_capital']:+.2f}% | "
            f"PF {pf_text} | wygrane {stats['win_rate']:.1f}% | "
            f"SL {stats['stop_exits']} | TP {stats['target_exits']} | "
            f"czas {stats['time_exits']}"
        )

    # --------------------------------------------------------
    # RAPORT FILTRA PUNKTACJI
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("EKSPERYMENT FILTRA PUNKTACJI (OOS, 3 SESJE)")
    print("=" * 65)

    for variant, result in score_filter_comparison.items():

        pf = result["profit_factor"]
        pf_text = "∞" if math.isinf(pf) else f"{pf:.2f}"

        print(
            f"{variant}: {result['return']:+.2f}% | "
            f"kapitał {result['ending_capital']:,.2f} PLN | "
            f"DD {result['drawdown']:.2f}% | "
            f"transakcje {result['trades']} | "
            f"PF {pf_text}"
        )

    # --------------------------------------------------------
    # RAPORT POTWIERDZENIA 2/3 VS 3/3
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("EKSPERYMENT POTWIERDZENIA SYGNAŁU (OOS)")
    print("=" * 65)

    for variant, result in confirmation_comparison.items():

        pf = result["profit_factor"]
        pf_text = "∞" if math.isinf(pf) else f"{pf:.2f}"

        print(
            f"{variant}: {result['return']:+.2f}% | "
            f"kapitał {result['ending_capital']:,.2f} PLN | "
            f"DD {result['drawdown']:.2f}% | "
            f"transakcje {result['trades']} | "
            f"PF {pf_text}"
        )

    # --------------------------------------------------------
    # RAPORT MOMENTU WEJŚCIA
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("EKSPERYMENT MOMENTU WEJŚCIA (OOS)")
    print("=" * 65)

    for variant, result in entry_timing_comparison.items():

        pf = result["profit_factor"]
        pf_text = "∞" if math.isinf(pf) else f"{pf:.2f}"

        print(
            f"{variant}: {result['return']:+.2f}% | "
            f"kapitał {result['ending_capital']:,.2f} PLN | "
            f"DD {result['drawdown']:.2f}% | "
            f"transakcje {result['trades']} | "
            f"PF {pf_text}"
        )

    # --------------------------------------------------------
    # RAPORT WRAŻLIWOŚCI NA KOSZTY
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("EKSPERYMENT WPŁYWU KOSZTÓW (OOS, 3 I 5 SESJI)")
    print("36 wyników: po 18 kombinacji kosztów dla każdego czasu trzymania.")
    print("W obrębie każdego czasu trzymania transakcje bazowe są identyczne we wszystkich scenariuszach.")
    print("Stawki prowizji i poślizgu liczone osobno przy zakupie i sprzedaży.")
    print("=" * 65)

    for variant, result in cost_sensitivity_comparison.items():
        pf = result["profit_factor"]
        pf_text = "∞" if math.isinf(pf) else f"{pf:.2f}"

        # Stawki są zakodowane w nazwie scenariusza i dotyczą
        # pojedynczej strony: zakup albo sprzedaż.
        print(
            f"{variant}: {result['return']:+.2f}% | "
            f"kapitał {result['ending_capital']:,.2f} PLN | "
            f"DD {result['drawdown']:.2f}% | "
            f"transakcje {result['trades']} | "
            f"PF {pf_text} | "
            f"prowizje {result['total_commission']:,.2f} PLN | "
            f"poślizg {result['total_slippage']:,.2f} PLN | "
            f"koszty {result['total_transaction_costs']:,.2f} PLN"
        )

    # --------------------------------------------------------
    # BENCHMARK EW_UNIVERSE
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print(f"PORÓWNANIE Z {BENCHMARK}")
    print("=" * 65)

    if benchmark is None:
        print(f"Brak danych benchmarku {BENCHMARK}.")
    else:
        print(f"{BENCHMARK}: {benchmark:+.2f}%")

    print(
        f"MARKET AI ({DEFAULT_HOLDING_SESSIONS} sesje): "
        f"{selected['out_of_sample']['return']:+.2f}%"
    )

    print("\nKoszty uwzględnione:")
    print(f"Prowizja: {COMMISSION_RATE * 100:.2f}%")
    print(f"Poślizg: {SLIPPAGE_RATE * 100:.2f}%")

    print("\nBACKTEST ZAKOŃCZONY.")
    print("=" * 65)

    return report

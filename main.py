
import os
import math
import json
import urllib.request
import urllib.error
from datetime import datetime

import yfinance as yf
import pandas as pd

from market_data import analyze_market
from instruments import INSTRUMENTS
from performance import update_performance
from sectors import get_sector
from backtest import run_backtest
from portfolio import (
    update_portfolio_history,
    format_statistics as format_portfolio_statistics
)


# ============================================================
# KONFIGURACJA
# ============================================================

PROJECT_NAME = "MARKET AI"
VERSION = "17.4"

VIRTUAL_CAPITAL = 20000.00
RESERVE_AMOUNT = 2000.00
INVESTMENT_BUDGET = VIRTUAL_CAPITAL - RESERVE_AMOUNT

MAX_CANDIDATES_FOR_DIVERSIFICATION = 30
MAX_POSITIONS = 3

CORRELATION_PERIOD = "6mo"
HIGH_CORRELATION = 0.85
MEDIUM_CORRELATION = 0.70

DISCORD_WEBHOOK = os.getenv("DISCORD_WEBHOOK")


# ============================================================
# PODSTAWOWE FUNKCJE
# ============================================================

def money(value):
    try:
        return (
            f"{float(value):,.2f} PLN"
            .replace(",", " ")
        )
    except (TypeError, ValueError):
        return "BRAK DANYCH"


def safe_float(value, default=0.0):
    try:
        number = float(value)

        if math.isfinite(number):
            return number

    except (TypeError, ValueError):
        pass

    return default


def ranking_key(result):
    return (
        safe_float(result.get("score")),
        safe_float(result.get("confirmation_days")),
        safe_float(result.get("momentum_20d")),
        safe_float(result.get("momentum_5d"))
    )


def format_performance(statistics):
    if not statistics:
        return "Brak danych historycznych."

    lines = []

    if not isinstance(statistics, dict):
        return "Nieprawidłowy format danych historycznych."

    for signal, horizons in statistics.items():
        if not isinstance(horizons, dict):
            continue

        lines.append(f"**{str(signal).upper()}**")

        for horizon, values in horizons.items():
            if not isinstance(values, dict):
                continue

            count = values.get("count", 0)

            if count == 0:
                continue

            average = safe_float(values.get("average"))
            median = safe_float(values.get("median"))
            positive = safe_float(values.get("positive"))

            lines.append(
                f"{horizon}: {average:+.2f}% średnio | "
                f"mediana {median:+.2f}% | "
                f"dodatnie {positive:.1f}% | "
                f"próby: {count}"
            )

    return "\n".join(lines) if lines else "Za mało danych."


def get_signal_summary(results):
    summary = {
        "POZYTYWNY": 0,
        "NEUTRALNY": 0,
        "NEGATYWNY": 0
    }

    for result in results:
        signal = str(
            result.get("signal", "")
        ).upper()

        if signal in summary:
            summary[signal] += 1

    return summary


def get_daily_movers(results, limit=10):
    """Zwraca największe dzienne wzrosty i spadki z przeanalizowanych spółek."""
    valid = []

    for result in results:
        raw_change = result.get("change")

        try:
            change = float(raw_change)
        except (TypeError, ValueError):
            continue

        if not math.isfinite(change):
            continue

        item = dict(result)
        item["change"] = change
        valid.append(item)

    gainers = sorted(
        (item for item in valid if item["change"] > 0),
        key=lambda item: item["change"],
        reverse=True
    )[:limit]

    losers = sorted(
        (item for item in valid if item["change"] < 0),
        key=lambda item: item["change"]
    )[:limit]

    return gainers, losers


def format_daily_movers(results, limit=10):
    gainers, losers = get_daily_movers(results, limit=limit)
    lines = ["**NAJWIĘKSZE WZROSTY DNIA**"]

    if gainers:
        for item in gainers:
            lines.append(
                f"{item['change']:+.2f}% | "
                f"{item.get('ticker', 'BRAK')} | "
                f"{safe_float(item.get('score')):.0f}/10 | "
                f"{str(item.get('signal', 'BRAK'))[:12]}"
            )
    else:
        lines.append("Brak dodatnich zmian dziennych.")

    lines.extend(["", "**NAJWIĘKSZE SPADKI DNIA**"])

    if losers:
        for item in losers:
            lines.append(
                f"{item['change']:+.2f}% | "
                f"{item.get('ticker', 'BRAK')} | "
                f"{safe_float(item.get('score')):.0f}/10 | "
                f"{str(item.get('signal', 'BRAK'))[:12]}"
            )
    else:
        lines.append("Brak ujemnych zmian dziennych.")

    return "\n".join(lines)


# ============================================================
# FORMATOWANIE BACKTESTU v16.2
# ============================================================

def format_walk_forward(folds):
    lines = [
        "**WALK-FORWARD | 3 okna | stałe reguły**",
        "Każde okno zaczyna się od 20 000 PLN i kończy zamknięciem pozycji. "
        "Wyników nie sumujemy. Skład ustalany przed oknem na podstawie obecnej listy spółek.",
    ]
    for f in folds:
        lines.append(
            f"**{f['start'].date()} – {f['end'].date()}** | {f['sessions']} sesji | "
            f"{f['eligible']} spółek | historia do {f['history_end'].date()}"
        )
        if f["missing"] or f["invalid"] or f["unavailable"]:
            lines.append(
                f"Uwaga! Brakujące notowania w oknie: {f['missing']}, "
                f"odrzucone wiersze do końca okna: {f['invalid']}, "
                f"instrumenty bez pełnych danych wejściowych: {f['unavailable']}."
            )
        if f["portfolio"] is None:
            lines.append("Za mało spółek z co najmniej 100 wcześniejszymi sesjami.")
            continue
        value, ref = f["portfolio"], f["benchmark"]
        comparison = ("EW_UNIVERSE: brak danych" if ref is None else
                      f"EW_UNIVERSE {ref:+.2f}% | różnica {value-ref:+.2f} p.p.")
        lines.append(f"Portfel netto {value:+.2f}% | {comparison} | {f['trades']} transakcji")
        for score, stats in sorted(f["scores"].items()):
            lines.append(
                f"{score}/10 | n={stats['trades']} | zyskowne {stats['win_rate']:.1f}% | "
                f"średnio netto {stats['average_net']:+.2f} PLN"
            )
    return lines


def format_backtest_results(results):
    if not results:
        return "Brak wyników backtestu."

    if not isinstance(results, dict):
        return (
            "Nieprawidłowy format wyników backtestu. "
            "Oczekiwano raportu portfelowego."
        )

    lines = [
        f"**BACKTEST PORTFELOWY v{results.get('version', VERSION)}**",
        f"Instrumenty: {results.get('instruments', 0)}",
        f"Liczba sesji: {results.get('calendar_sessions', 0)}",
        ""
    ]

    test_start = results.get("test_start")
    test_end = results.get("test_end")

    if test_start is not None and test_end is not None:
        lines.append(
            f"Okres testowy: {test_start.date()} - "
            f"{test_end.date()}"
        )

    if results.get("walk_forward"):
        lines.extend(format_walk_forward(results["walk_forward"]))

    comparison = results.get("holding_comparison", {})
    selected_holding = results.get("holding_sessions", 3)

    selected_item = comparison.get(selected_holding)
    if selected_item is None:
        selected_item = comparison.get(str(selected_holding))

    selected_test = (
        selected_item.get("out_of_sample", {})
        if isinstance(selected_item, dict)
        else {}
    )

    score_breakdown = selected_test.get("score_breakdown", {})

    # --------------------------------------------------------
    # DIAGNOSTYKA TRANSAKCJI DLA DOMYŚLNEGO HORYZONTU
    # --------------------------------------------------------

    diagnostics = selected_test.get("trade_diagnostics", {})

    if isinstance(diagnostics, dict) and diagnostics:
        ratio = diagnostics.get("win_loss_ratio")
        ratio_text = f"{safe_float(ratio):.2f}" if ratio is not None else "brak"

        lines.extend([
            "",
            f"**DIAGNOSTYKA TRANSAKCJI ({selected_holding} SESJE, OOS)**",
            (
                f"Wygrane: {diagnostics.get('winning_trades', 0)} | "
                f"Przegrane: {diagnostics.get('losing_trades', 0)} | "
                f"Bez zmiany: {diagnostics.get('breakeven_trades', 0)}"
            ),
            (
                f"Średnia wygrana: {money(diagnostics.get('average_win', 0))} | "
                f"Średnia strata: {money(diagnostics.get('average_loss', 0))}"
            ),
            (
                f"Śr. wygrana / śr. strata: {ratio_text} | "
                f"Mediana transakcji: {money(diagnostics.get('median_trade', 0))}"
            ),
            (
                f"Średnie MAE: {safe_float(diagnostics.get('average_mae_pct')):+.2f}% "
                f"(mediana {safe_float(diagnostics.get('median_mae_pct')):+.2f}%) | "
                f"średnie MFE: {safe_float(diagnostics.get('average_mfe_pct')):+.2f}% "
                f"(mediana {safe_float(diagnostics.get('median_mfe_pct')):+.2f}%)"
            ),
            (
                f"Średni ruch niekorzystny: {money(diagnostics.get('average_mae_pl', 0))} | "
                f"średni ruch korzystny: {money(diagnostics.get('average_mfe_pl', 0))}"
            )
        ])

        def format_trade_line(trade):
            if not isinstance(trade, dict):
                return None
            return (
                f"{trade.get('ticker', 'BRAK')} | "
                f"{safe_float(trade.get('net_profit')):+.2f} PLN | "
                f"{trade.get('entry_score', 0)}/10 | "
                f"{trade.get('entry_date', '?')} → {trade.get('exit_date', '?')} | "
                f"MAE {safe_float(trade.get('mae_pct')):+.2f}% / "
                f"MFE {safe_float(trade.get('mfe_pct')):+.2f}% | "
                f"koszty {money(trade.get('total_costs', 0))}"
            )

        top_winners = diagnostics.get("top_winners", [])
        top_losers = diagnostics.get("top_losers", [])

        lines.extend(["", "**5 NAJWIĘKSZYCH ZYSKÓW**"])
        if top_winners:
            lines.extend(
                line for line in (format_trade_line(item) for item in top_winners)
                if line
            )
        else:
            lines.append("Brak zyskownych transakcji.")

        lines.extend(["", "**5 NAJWIĘKSZYCH STRAT**"])
        if top_losers:
            lines.extend(
                line for line in (format_trade_line(item) for item in top_losers)
                if line
            )
        else:
            lines.append("Brak stratnych transakcji.")

        monthly = diagnostics.get("monthly_breakdown", {})
        lines.extend(["", "**WYNIKI MIESIĘCZNE (MIESIĄC ZAMKNIĘCIA POZYCJI)**"])
        if monthly:
            for month, stats in sorted(monthly.items()):
                lines.append(
                    f"{month}: n={stats.get('trades', 0)} | "
                    f"netto={safe_float(stats.get('net_profit')):+.0f} PLN | "
                    f"śr.={safe_float(stats.get('average_net')):+.1f} PLN | "
                    f"wygrane={safe_float(stats.get('win_rate')):.0f}% | "
                    f"koszty={money(stats.get('total_costs', 0))}"
                )
        else:
            lines.append("Brak danych miesięcznych.")

    lines.append("")
    lines.append(
        f"**SKUTECZNOŚĆ WEDŁUG PUNKTACJI "
        f"({selected_holding} SESJE, OOS)**"
    )

    if isinstance(score_breakdown, dict) and score_breakdown:
        for score, stats in sorted(
            score_breakdown.items(),
            key=lambda item: int(item[0])
        ):
            if not isinstance(stats, dict):
                continue

            score_pf = stats.get("profit_factor", 0)
            score_pf_text = (
                "∞"
                if isinstance(score_pf, (int, float)) and math.isinf(score_pf)
                else f"{safe_float(score_pf):.2f}"
            )

            lines.append(
                f"{score}/10: "
                f"n={stats.get('trades', 0)}, "
                f"netto={safe_float(stats.get('net_profit')):+.0f} PLN, "
                f"śr.={safe_float(stats.get('average_net')):+.1f} PLN, "
                f"wygrane={safe_float(stats.get('win_rate')):.0f}% | "
                f"śr. wygrana={safe_float(stats.get('average_win')):+.1f} PLN | "
                f"śr. strata={safe_float(stats.get('average_loss')):+.1f} PLN | "
                f"PF={score_pf_text} | "
                f"MAE={safe_float(stats.get('average_mae_pct')):+.2f}% | "
                f"MFE={safe_float(stats.get('average_mfe_pct')):+.2f}%"
            )
    else:
        lines.append("Brak danych score_breakdown.")

   
    # --------------------------------------------------------
    # TESTY ZASAD WYJŚCIA NA TYCH SAMYCH WEJŚCIACH
    # --------------------------------------------------------

    exit_policies = results.get("exit_policy_comparison", {})
    if isinstance(exit_policies, dict) and exit_policies:
        lines.extend([
            "",
            "**TESTY WYJŚĆ (OOS, TE SAME WEJŚCIA I LICZBY AKCJI)**",
            "To porównanie transakcyjne, nie pełna symulacja portfela po wcześniejszych wyjściach.",
            "Gdy dzienna świeca dotyka SL i TP, przyjęto konserwatywnie SL jako pierwszy."
        ])

        exit_labels = {
            "A_time_only_3_sessions": "A. Tylko wyjście po 3 sesjach",
            "B_stop_2_pct": "B. Stop-loss 2%",
            "C_stop_3_pct": "C. Stop-loss 3%",
            "D_target_2_pct": "D. Take-profit 2%",
            "E_target_3_pct": "E. Take-profit 3%",
            "F_stop_2_target_3": "F. SL 2% / TP 3%",
            "G_stop_3_target_4": "G. SL 3% / TP 4%"
        }

        for key in (
            "A_time_only_3_sessions",
            "B_stop_2_pct",
            "C_stop_3_pct",
            "D_target_2_pct",
            "E_target_3_pct",
            "F_stop_2_target_3",
            "G_stop_3_target_4"
        ):
            stats = exit_policies.get(key)
            if not isinstance(stats, dict):
                continue

            pf = stats.get("profit_factor", 0)
            pf_text = (
                "∞" if isinstance(pf, (int, float)) and math.isinf(pf)
                else f"{safe_float(pf):.2f}"
            )
            lines.append(
                f"{exit_labels[key]}: {safe_float(stats.get('net_profit')):+,.2f} PLN | "
                f"{safe_float(stats.get('net_return_on_initial_capital')):+.2f}% kapitału | "
                f"PF {pf_text} | win {safe_float(stats.get('win_rate')):.1f}% | "
                f"SL {stats.get('stop_exits', 0)} / "
                f"TP {stats.get('target_exits', 0)} / "
                f"czas {stats.get('time_exits', 0)}"
            )
    else:
        lines.extend(["", "**TESTY WYJŚĆ**", "Brak danych exit_policy_comparison."])

    # Kontrolowany test wariantów filtra punktacji na tym samym okresie OOS.
    score_variants = results.get("score_filter_comparison", {})

    if score_variants:
        lines.extend([
            "",
            "**TEST FILTRA PUNKTACJI (OOS, 3 SESJE)**"
        ])

        variant_names = {
            "A_baseline": "A. Bazowa",
            "B_exclude_9": "B. Bez wyniku 9/10",
            "C_only_7_8": "C. Tylko 7/10 i 8/10"
        }

        for variant_key in (
            "A_baseline", "B_exclude_9", "C_only_7_8"
        ):
            variant = score_variants.get(variant_key)

            if not isinstance(variant, dict):
                continue

            pf = variant.get("profit_factor", 0)
            pf_text = (
                "∞" if isinstance(pf, (int, float)) and math.isinf(pf)
                else f"{safe_float(pf):.2f}"
            )

            lines.extend([
                "",
                f"**{variant_names[variant_key]}**",
                (
                    f"Wynik: {safe_float(variant.get('return')):+.2f}% | "
                    f"Kapitał: {money(variant.get('ending_capital', 0))}"
                ),
                (
                    f"DD: {safe_float(variant.get('drawdown')):.2f}% | "
                    f"Transakcje: {variant.get('trades', 0)} | "
                    f"PF: {pf_text}"
                ),
                "Rozkład punktacji:"
            ])

            breakdown = variant.get("score_breakdown", {})

            if isinstance(breakdown, dict) and breakdown:
                for score, stats in sorted(
                    breakdown.items(),
                    key=lambda item: int(item[0])
                ):
                    if not isinstance(stats, dict):
                        continue

                    lines.append(
                        f"  {score}/10: "
                        f"n={stats.get('trades', 0)}, "
                        f"netto={safe_float(stats.get('net_profit')):+.0f} PLN, "
                        f"śr.={safe_float(stats.get('average_net')):+.1f} PLN, "
                        f"wygrane={safe_float(stats.get('win_rate')):.0f}%"
                    )
            else:
                lines.append("  Brak danych score_breakdown.")


    if not comparison:
        lines.append("Brak danych porównawczych.")
        return "\n".join(lines)

    lines.append("")
    lines.append("**PORÓWNANIE CZASU TRZYMANIA POZYCJI**")

    # Pokazujemy wszystkie horyzonty obecne w raporcie backtestu.
    # Obsługujemy zarówno klucze liczbowe, jak i tekstowe.
    holding_keys = sorted(comparison.keys(), key=lambda value: int(value))

    for holding_key in holding_keys:
        holding = int(holding_key)
        item = comparison.get(holding_key)

        if item is None:
            item = comparison.get(str(holding))

        if not item:
            continue

        train = item.get("train", {})
        test = item.get("out_of_sample", {})

        lines.extend([
            "",
            f"**TRZYMANIE: {holding} SESJI**",
            (
                f"Trening: "
                f"{safe_float(train.get('return')):+.2f}% | "
                f"Kapitał: "
                f"{money(train.get('ending_capital', 0))}"
            ),
            (
                f"Test OOS: "
                f"{safe_float(test.get('return')):+.2f}% | "
                f"Kapitał: "
                f"{money(test.get('ending_capital', 0))}"
            ),
            (
                f"Wynik brutto OOS: "
                f"{safe_float(test.get('gross_return')):+.2f}%"
            ),
            (
                f"Obsunięcie OOS: "
                f"{safe_float(test.get('drawdown')):.2f}%"
            ),
            (
                f"Transakcje: {test.get('trades', 0)} | "
                f"Skuteczność: "
                f"{safe_float(test.get('win_rate')):.1f}%"
            ),
            (
                f"Średnia transakcja: "
                f"{safe_float(test.get('average_trade')):+.2f} PLN"
            ),
            (
                f"Koszty: {money(test.get('total_transaction_costs', 0))} | "
                f"obrót: {money(test.get('total_turnover', 0))}"
            ),
            (
                f"Prowizja: {money(test.get('total_commission', 0))} | "
                f"poślizg: {money(test.get('total_slippage', 0))}"
            )
        ])

        profit_factor = safe_float(
            test.get("profit_factor")
        )

        lines.append(
            f"Profit factor: {profit_factor:.2f}"
        )

    # --------------------------------------------------------
    # EKSPERYMENT WRAŻLIWOŚCI NA KOSZTY (18 SCENARIUSZY x 2)
    # --------------------------------------------------------

    cost_comparison = results.get("cost_sensitivity_comparison", {})

    if isinstance(cost_comparison, dict) and cost_comparison:
        lines.extend([
            "",
            "**WRAŻLIWOŚĆ NA KOSZTY: 3 I 5 SESJI (36 SCENARIUSZY)**",
            "Stawki prowizji i poślizgu dotyczą osobno kupna oraz sprzedaży.",
            "W ramach każdego horyzontu scenariusze odtwarzają tę samą listę transakcji."
        ])

        def scenario_rate(scenario_key, rate_name):
            for part in str(scenario_key).split("__"):
                if part.startswith(rate_name + "_"):
                    try:
                        return float(part[len(rate_name) + 1:].replace("%", ""))
                    except (TypeError, ValueError):
                        return float("inf")
            return float("inf")

        for holding in (3, 5):
            prefix = f"holding_{holding}_sessions__"
            scenarios = [
                (key, value)
                for key, value in cost_comparison.items()
                if str(key).startswith(prefix) and isinstance(value, dict)
            ]
            scenarios.sort(key=lambda item: (
                scenario_rate(item[0], "commission"),
                scenario_rate(item[0], "slippage")
            ))

            lines.extend([
                "",
                f"**KOSZTY: {holding} SESJE ({len(scenarios)}/18 SCENARIUSZY)**"
            ])

            if not scenarios:
                lines.append("Brak wyników dla tego horyzontu.")
                continue

            for scenario_key, scenario in scenarios:
                commission_pct = scenario_rate(scenario_key, "commission")
                slippage_pct = scenario_rate(scenario_key, "slippage")
                pf = scenario.get("profit_factor", 0)
                pf_text = (
                    "∞" if isinstance(pf, (int, float)) and math.isinf(pf)
                    else f"{safe_float(pf):.2f}"
                )

                lines.append(
                    f"Prow. {commission_pct:.2f}% | Pośl. {slippage_pct:.2f}%: "
                    f"{safe_float(scenario.get('return')):+.2f}% | "
                    f"kap. {money(scenario.get('ending_capital', 0))} | "
                    f"DD {safe_float(scenario.get('drawdown')):.2f}% | "
                    f"n={scenario.get('trades', 0)} | PF {pf_text} | "
                    f"prow. {money(scenario.get('total_commission', 0))} | "
                    f"pośl. {money(scenario.get('total_slippage', 0))} | "
                    f"koszty {money(scenario.get('total_transaction_costs', 0))}"
                )
    else:
        lines.extend([
            "",
            "**WRAŻLIWOŚĆ NA KOSZTY**",
            "Brak danych cost_sensitivity_comparison."
        ])

    benchmark = results.get("benchmark")
    benchmark_name = str(results.get("benchmark_name") or "EW_UNIVERSE")

    lines.extend([
        "",
        f"**PORÓWNANIE Z {benchmark_name}**",
        (
            f"{benchmark_name}: {benchmark:+.2f}%"
            if benchmark is not None
            else f"{benchmark_name}: brak danych"
        ),
        "Własny indeks równoważony. Nie jest oficjalnym indeksem GPW. "
        "Okres od otwarcia pierwszej sesji do zamknięcia ostatniej."
    ])

    lines.extend([
        "",
        f"Domyślny wariant raportu: {selected_holding} sesje.",
        (
            f"Prowizja: "
            f"{safe_float(results.get('commission_rate')) * 100:.2f}%"
        ),
        (
            f"Poślizg: "
            f"{safe_float(results.get('slippage_rate')) * 100:.2f}%"
        ),
        "",
        "Wyniki historyczne nie gwarantują przyszłych wyników.",
        "Symulacja edukacyjna SIGG, bez składania rzeczywistych zleceń."
    ])

    return "\n".join(lines)


# ============================================================
# KANDYDACI DO PORTFELA
# ============================================================

def get_candidates(results):
    candidates = []

    for result in results:
        signal = str(
            result.get("signal", "")
        ).upper()

        score = safe_float(
            result.get("score")
        )

        confirmation = safe_float(
            result.get("confirmation_days")
        )
        price = safe_float(result.get("price"))
        ticker = str(result.get("ticker", "")).strip()

        if (
            ticker
            and price > 0
            and score >= 7
            and confirmation >= 2
            and signal == "POZYTYWNY"
        ):
            candidates.append(result)

    candidates.sort(
        key=ranking_key,
        reverse=True
    )

    return candidates[
        :MAX_CANDIDATES_FOR_DIVERSIFICATION
    ]


# ============================================================
# KORELACJE
# ============================================================

def download_correlation_data(tickers):
    if not tickers:
        return pd.DataFrame()

    try:
        data = yf.download(
            tickers=tickers,
            period=CORRELATION_PERIOD,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True
        )

        if data is None or data.empty:
            return pd.DataFrame()

        if isinstance(data.columns, pd.MultiIndex):

            level0 = data.columns.get_level_values(0)
            level1 = data.columns.get_level_values(1)

            if "Close" in level0:
                prices = data.xs(
                    "Close",
                    axis=1,
                    level=0
                )

            elif "Close" in level1:
                prices = data.xs(
                    "Close",
                    axis=1,
                    level=1
                )

            else:
                return pd.DataFrame()

        else:
            if "Close" not in data.columns:
                return pd.DataFrame()

            prices = data[["Close"]].copy()

            if len(tickers) == 1:
                prices.columns = tickers

        if isinstance(prices, pd.Series):
            prices = prices.to_frame()

        prices.index = pd.to_datetime(prices.index)

        if getattr(prices.index, "tz", None) is not None:
            prices.index = prices.index.tz_localize(None)

        prices.index = prices.index.normalize()

        prices = prices[
            ~prices.index.duplicated(keep="last")
        ]

        prices = prices.sort_index()

        for column in prices.columns:
            prices[column] = pd.to_numeric(
                prices[column],
                errors="coerce"
            )

        prices = prices.dropna(
            axis=1,
            how="all"
        )

        # Nie usuwamy całych sesji tylko dlatego,
        # że jedna spółka nie miała notowań.
        return prices

    except Exception as error:
        print(
            f"Błąd pobierania korelacji: {error}"
        )

        return pd.DataFrame()


def calculate_correlation_matrix(tickers):
    if len(tickers) < 2:
        return pd.DataFrame()

    prices = download_correlation_data(tickers)

    if prices.empty:
        return pd.DataFrame()

    returns = prices.pct_change(fill_method=None)

    # Korelacja liczona parami.
    # Brak notowań jednej spółki nie usuwa danych
    # pozostałych instrumentów.
    matrix = returns.corr(
        min_periods=30
    )

    return matrix


def get_correlation(matrix, ticker_a, ticker_b):
    try:
        if matrix is None or matrix.empty:
            return None

        value = matrix.loc[
            ticker_a,
            ticker_b
        ]

        if pd.isna(value):
            return None

        return float(value)

    except Exception:
        return None


# ============================================================
# DYWERSYFIKACJA TOP 3
# ============================================================

def select_diversified_candidates(candidates):
    if not candidates:
        return [], [], ["Brak odpowiednich kandydatów."]

    tickers = [
        result.get("ticker")
        for result in candidates
        if result.get("ticker")
    ]

    matrix = calculate_correlation_matrix(tickers)

    selected = []
    selected_sectors = set()

    details = []
    rejection_reasons = []

    for candidate in candidates:

        if len(selected) >= MAX_POSITIONS:
            break

        ticker = candidate.get("ticker")

        if not ticker:
            rejection_reasons.append(
                "Kandydat bez symbolu."
            )
            continue

        sector = get_sector(ticker)

        if not sector:
            sector = "NIEZWERYFIKOWANY"

        # Znany sektor może być użyty tylko raz.
        # Nieznany sektor nie blokuje wyboru.
        if (
            sector != "NIEZWERYFIKOWANY"
            and sector in selected_sectors
        ):
            rejection_reasons.append(
                f"{ticker}: sektor {sector} "
                f"jest już reprezentowany."
            )
            continue

        acceptable = True
        correlations = []
        warnings = []

        for chosen in selected:
            chosen_ticker = chosen.get("ticker")

            correlation = get_correlation(
                matrix,
                ticker,
                chosen_ticker
            )

            if correlation is None:
                warnings.append(
                    f"Brak danych korelacji z {chosen_ticker}."
                )
                continue

            correlations.append(
                (chosen_ticker, correlation)
            )

            if abs(correlation) >= HIGH_CORRELATION:
                acceptable = False

                rejection_reasons.append(
                    f"{ticker}: zbyt wysoka korelacja "
                    f"z {chosen_ticker} "
                    f"({correlation:+.2f})."
                )

                break

            if abs(correlation) >= MEDIUM_CORRELATION:
                warnings.append(
                    f"Podwyższona korelacja z "
                    f"{chosen_ticker}: {correlation:+.2f}."
                )

        if not acceptable:
            continue

        selected.append(candidate)

        if sector != "NIEZWERYFIKOWANY":
            selected_sectors.add(sector)

        details.append({
            "ticker": ticker,
            "sector": sector,
            "correlations": correlations,
            "warnings": warnings,
            "correlation_data_available": bool(correlations)
        })

        if sector == "NIEZWERYFIKOWANY":
            rejection_reasons.append(
                f"{ticker}: wybrano mimo nieznanego sektora."
            )

        for warning in warnings:
            rejection_reasons.append(
                f"{ticker}: {warning}"
            )

    if not selected:
        return (
            [],
            [],
            rejection_reasons or [
                "Nie znaleziono odpowiednich kandydatów."
            ]
        )

    return selected, details, rejection_reasons


# ============================================================
# WIRTUALNA ALOKACJA
# ============================================================

def allocate_portfolio(selected):
    if not selected:
        return [], {
            "invested": 0.0,
            "remaining": VIRTUAL_CAPITAL,
            "reserve": RESERVE_AMOUNT
        }

    budget_per_position = (
        INVESTMENT_BUDGET / len(selected)
    )

    allocations = []
    invested = 0.0

    for result in selected:
        ticker = result.get("ticker")
        price = safe_float(
            result.get("price")
        )

        if not ticker or price <= 0:
            continue

        shares = math.floor(
            budget_per_position / price
        )

        if shares <= 0:
            continue

        cost = shares * price

        allocations.append({
            "ticker": ticker,
            "price": price,
            "shares": shares,
            "value": cost,
            "sector": get_sector(ticker)
        })

        invested += cost

    remaining = VIRTUAL_CAPITAL - invested

    summary = {
        "invested": invested,
        "remaining": remaining,
        "reserve": RESERVE_AMOUNT
    }

    return allocations, summary


# ============================================================
# PODSUMOWANIE PORTFELA
# ============================================================

def print_portfolio(allocations, summary):
    print("\n" + "=" * 65)
    print("WIRTUALNY PORTFEL MARKET AI")
    print("=" * 65)

    if not allocations:
        print("Brak wybranych pozycji.")

    else:
        for position in allocations:
            print(
                f"{position['ticker']} | "
                f"{position['shares']} szt. | "
                f"{position['price']:.2f} PLN | "
                f"Wartość: {money(position['value'])} | "
                f"Sektor: {position['sector']}"
            )

    print("-" * 65)

    print(
        f"Kapitał początkowy: "
        f"{money(VIRTUAL_CAPITAL)}"
    )

    print(
        f"Zainwestowano:      "
        f"{money(summary['invested'])}"
    )

    print(
        f"Pozostała gotówka:  "
        f"{money(summary['remaining'])}"
    )

    print(
        f"Rezerwa planowana:  "
        f"{money(summary['reserve'])}"
    )

    print("=" * 65)


# ============================================================
# FORMATOWANIE DYWERSYFIKACJI
# ============================================================

def format_selection_details(details, rejection_reasons):
    lines = []

    if details:
        lines.append("WYBRANI KANDYDACI:")

        for item in details:
            lines.append(
                f"{item['ticker']} | "
                f"Sektor: {item['sector']}"
            )

            if item["correlations"]:
                for other, correlation in item["correlations"]:
                    lines.append(
                        f"  Korelacja z {other}: "
                        f"{correlation:+.2f}"
                    )

            else:
                lines.append(
                    "  Brak wystarczających danych korelacji."
                )

            for warning in item.get("warnings", []):
                lines.append(
                    f"  UWAGA: {warning}"
                )

    if rejection_reasons:
        lines.append("")
        lines.append("UWAGI DOTYCZĄCE DOBORU:")

        for reason in rejection_reasons[:15]:
            lines.append(f"- {reason}")

    return "\n".join(lines) if lines else "Brak szczegółów."


# ============================================================
# RAPORT DISCORD
# ============================================================

def split_text_chunks(text, max_chars=3800, max_chunks=9):
    """Dzieli długi raport na fragmenty bez ucinania całych linii."""
    if not text:
        return []

    chunks = []
    current = ""

    # Zachowaj porównanie, opis okresu i koszty w jednym fragmencie.
    prefix, marker, tail = str(text).rpartition("**PORÓWNANIE Z ")
    if marker and len(marker + tail) <= max_chars:
        blocks = prefix.splitlines() + [marker + tail]
    else:
        blocks = str(text).splitlines()

    for line in blocks:
        remaining = line

        while len(remaining) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(remaining[:max_chars])
            remaining = remaining[max_chars:]

        if not current:
            current = remaining
        elif len(current) + 1 + len(remaining) <= max_chars:
            current += "\n" + remaining
        else:
            chunks.append(current)
            current = remaining

    if current:
        chunks.append(current)

    if len(chunks) > max_chunks:
        last = chunks[-1]
        chunks = chunks[:max_chunks]
        suffix = "\n… [raport skrócony: przekroczono limit Discorda]"
        index = -1
        if marker and max_chunks >= 2 and marker in last:
            chunks[-1] = last
            index = -2
        chunks[index] = chunks[index][:max_chars - len(suffix)] + suffix

    return chunks


def send_discord_report(
    results,
    selected,
    allocations,
    summary,
    signal_summary,
    performance_statistics,
    selection_details,
    rejection_reasons,
    portfolio_statistics,
    portfolio_status,
    backtest_report
):
    if not DISCORD_WEBHOOK:
        print(
            "Brak DISCORD_WEBHOOK. "
            "Pomijam wysyłanie raportu."
        )
        return

    top10 = sorted(
        results,
        key=ranking_key,
        reverse=True
    )[:10]

    top10_text = []

    for index, result in enumerate(top10, start=1):
        ticker = result.get("ticker", "BRAK")
        signal = result.get("signal", "BRAK")
        score = safe_float(result.get("score"))
        risk = result.get("risk", "BRAK")
        confirmation = safe_float(result.get("confirmation_days"))
        change = safe_float(result.get("change"))

        top10_text.append(
            f"**{index}. {ticker}**\n"
            f"{score:.0f}/10 | {signal} | "
            f"Ryzyko: {risk} | "
            f"Potwierdzenie: {confirmation:.0f}/3 | "
            f"{change:+.2f}%"
        )

    selected_text = []

    for position in allocations:
        selected_text.append(
            f"**{position['ticker']}**\n"
            f"{position['shares']} szt. | "
            f"{money(position['value'])} | "
            f"{position['sector']}"
        )

    correlation_text = format_selection_details(
        selection_details,
        rejection_reasons
    )

    daily_movers_text = format_daily_movers(results, limit=10)

    fields = [
        {
            "name": "TOP 10 RYNKU",
            "value": "\n\n".join(top10_text) if top10_text else "Brak danych.",
            "inline": False
        },
        {
            "name": "DAILY MOVERS | TOP 10 WZROSTÓW I SPADKÓW",
            "value": daily_movers_text,
            "inline": False
        },
        {
            "name": "WYBRANY PORTFEL TOP 3",
            "value": "\n\n".join(selected_text) if selected_text else "Brak wybranych pozycji.",
            "inline": False
        },
        {
            "name": "DYWERSYFIKACJA I KORELACJE",
            "value": correlation_text,
            "inline": False
        },
        {
            "name": "KAPITAŁ WIRTUALNY",
            "value": (
                f"Kapitał: {money(VIRTUAL_CAPITAL)}\n"
                f"Zainwestowano: {money(summary['invested'])}\n"
                f"Gotówka: {money(summary['remaining'])}\n"
                f"Rezerwa planowana: {money(summary['reserve'])}"
            ),
            "inline": True
        },
        {
            "name": "SYGNAŁY RYNKOWE",
            "value": (
                f"Pozytywne: {signal_summary['POZYTYWNY']}\n"
                f"Neutralne: {signal_summary['NEUTRALNY']}\n"
                f"Negatywne: {signal_summary['NEGATYWNY']}"
            ),
            "inline": True
        },
        {
            "name": "HISTORYCZNA SKUTECZNOŚĆ SYGNAŁÓW",
            "value": format_performance(performance_statistics),
            "inline": False
        },
        {
            "name": "PORTFEL VS EW_UNIVERSE",
            "value": (
                str(portfolio_status)
                + "\n\n"
                + format_portfolio_statistics(portfolio_statistics)
            ),
            "inline": False
        }
    ]

    # Główny embed ma własny limit; backtest wysyłamy osobno,
    # żeby nie ucinać go po pierwszych 1024 znakach.
    total_budget = 5500
    fixed_text = (
        len(f"{PROJECT_NAME} v{VERSION} | RAPORT")
        + len(f"Data analizy: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        + len(f"Przeanalizowane instrumenty: {len(results)}")
        + 150
    )
    remaining_budget = max(500, total_budget - fixed_text)
    safe_fields = []

    for field in fields[:25]:
        name = str(field.get("name", "Raport"))[:256]
        value = str(field.get("value", "Brak danych."))
        value = value[:1024]

        allowance = remaining_budget - len(name)
        if allowance <= 0:
            break

        if len(value) > allowance:
            marker = "\n… [ucięto]"
            value = value[:max(0, allowance - len(marker))] + marker

        if not value:
            value = "Brak danych."

        safe_fields.append({
            "name": name,
            "value": value,
            "inline": bool(field.get("inline", False))
        })
        remaining_budget -= len(name) + len(value)

    now = datetime.now().astimezone()
    main_embed = {
        "title": f"{PROJECT_NAME} v{VERSION} | RAPORT",
        "description": (
            f"Data analizy: {now.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Przeanalizowane instrumenty: {len(results)}"
        ),
        "color": 3447003,
        "fields": safe_fields,
        "footer": {
            "text": (
                "MARKET AI | Wirtualna symulacja SIGG | "
                "Wyniki historyczne nie gwarantują przyszłych"
            )
        },
        "timestamp": now.isoformat()
    }

    # Każdy backtest wysyłamy jako osobną wiadomość Discord.
    # Dzięki temu łączny limit 6000 znaków embedów nie ucina raportu głównego.
    messages = [
        {"username": "MARKET AI", "embeds": [main_embed]}
    ]

    if backtest_report:
        backtest_chunks = split_text_chunks(
            backtest_report,
            max_chars=3800,
            max_chunks=9
        )
        total_chunks = len(backtest_chunks)

        for index, chunk in enumerate(backtest_chunks, start=1):
            backtest_embed = {
                "title": (
                    f"{PROJECT_NAME} | BACKTEST "
                    f"({index}/{total_chunks})"
                ),
                "description": chunk,
                "color": 5793266
            }
            messages.append({
                "username": "MARKET AI",
                "embeds": [backtest_embed]
            })

    try:
        for message_index, payload in enumerate(messages, start=1):
            request = urllib.request.Request(
                DISCORD_WEBHOOK,
                data=json.dumps(
                    payload,
                    ensure_ascii=False,
                    allow_nan=False
                ).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": f"MARKET-AI/{VERSION}"
                },
                method="POST"
            )

            with urllib.request.urlopen(request, timeout=20) as response:
                print(
                    f"Discord: wiadomość {message_index}/{len(messages)} "
                    f"wysłana. HTTP {response.status}"
                )

    except urllib.error.HTTPError as error:
        print(f"Discord HTTP error: {error.code}")
        print(
            error.read().decode(
                "utf-8",
                errors="replace"
            )
        )

    except urllib.error.URLError as error:
        print(f"Discord connection error: {error.reason}")

    except Exception as error:
        print(f"Discord error: {error}")


# ============================================================
# GŁÓWNA ANALIZA
# ============================================================

def start():
    if not isinstance(INSTRUMENTS, (list, tuple)) or not INSTRUMENTS:
        print("BŁĄD: INSTRUMENTS jest puste lub ma nieprawidłowy format.")
        return

    instruments = list(dict.fromkeys(
        str(ticker).strip()
        for ticker in INSTRUMENTS
        if ticker and str(ticker).strip()
    ))

    if not instruments:
        print("BŁĄD: brak poprawnych symboli instrumentów.")
        return

    if VIRTUAL_CAPITAL <= 0 or RESERVE_AMOUNT < 0:
        print("BŁĄD: nieprawidłowa konfiguracja kapitału.")
        return

    if RESERVE_AMOUNT >= VIRTUAL_CAPITAL:
        print("BŁĄD: rezerwa musi być mniejsza od kapitału.")
        return

    print("=" * 65)
    print(f"{PROJECT_NAME} v{VERSION}")
    print(f"Data analizy: {datetime.now()}")
    print(f"Liczba instrumentów: {len(instruments)}")
    print("=" * 65)

    results = []
    failed = []

    print("\nROZPOCZYNAM ANALIZĘ RYNKU")

    for index, ticker in enumerate(
        instruments,
        start=1
    ):
        print(
            f"\n[{index}/{len(INSTRUMENTS)}] "
            f"ANALIZA: {ticker}"
        )

        try:
            result = analyze_market(ticker)

            if not isinstance(result, dict) or not result:
                failed.append(ticker)
                print("Brak poprawnego wyniku lub nieprawidłowy format.")
                continue

            result["ticker"] = ticker

            if "score" not in result:
                failed.append(ticker)
                print("Brak punktacji.")
                continue

            results.append(result)

            print(
                f"Wynik: {result.get('score')}/10 | "
                f"Sygnał: {result.get('signal')} | "
                f"Ryzyko: {result.get('risk')} | "
                f"Potwierdzenie: "
                f"{result.get('confirmation_days', 0)}/3"
            )

        except Exception as error:
            failed.append(ticker)

            print(
                f"Błąd analizy {ticker}: {error}"
            )

    print("\n" + "=" * 65)
    print("KONIEC ANALIZY RYNKU")
    print("=" * 65)

    print(
        f"Poprawnie przeanalizowane: "
        f"{len(results)}/{len(instruments)}"
    )

    print(
        f"Nieudane analizy: {len(failed)}"
    )

    if not results:
        print(
            "Brak wyników. Zatrzymuję analizę."
        )
        return

    # --------------------------------------------------------
    # RANKING
    # --------------------------------------------------------

    ranked_results = sorted(
        results,
        key=ranking_key,
        reverse=True
    )

    print("\nTOP 10 RYNKU")

    for index, result in enumerate(
        ranked_results[:10],
        start=1
    ):
        print(
            f"{index}. {result.get('ticker')} | "
            f"{result.get('signal')} | "
            f"{result.get('score')}/10 | "
            f"RYZYKO: {result.get('risk')} | "
            f"Potwierdzenie: "
            f"{result.get('confirmation_days', 0)}/3"
        )

    # --------------------------------------------------------
    # DAILY MOVERS: NAJWIĘKSZE WZROSTY I SPADKI
    # --------------------------------------------------------

    gainers, losers = get_daily_movers(results, limit=10)

    print("\nDAILY MOVERS | NAJWIĘKSZE WZROSTY")
    for item in gainers:
        print(
            f"{item['change']:+.2f}% | {item.get('ticker', 'BRAK')} | "
            f"{safe_float(item.get('score')):.0f}/10 | "
            f"{item.get('signal', 'BRAK')}"
        )

    print("\nDAILY MOVERS | NAJWIĘKSZE SPADKI")
    for item in losers:
        print(
            f"{item['change']:+.2f}% | {item.get('ticker', 'BRAK')} | "
            f"{safe_float(item.get('score')):.0f}/10 | "
            f"{item.get('signal', 'BRAK')}"
        )

    # --------------------------------------------------------
    # PODSUMOWANIE SYGNAŁÓW
    # --------------------------------------------------------

    signal_summary = get_signal_summary(results)

    print("\nPODSUMOWANIE SYGNAŁÓW")

    print(
        f"Pozytywne: "
        f"{signal_summary['POZYTYWNY']}"
    )

    print(
        f"Neutralne: "
        f"{signal_summary['NEUTRALNY']}"
    )

    print(
        f"Negatywne: "
        f"{signal_summary['NEGATYWNY']}"
    )

    # --------------------------------------------------------
    # KANDYDACI
    # --------------------------------------------------------

    candidates = get_candidates(results)

    print(
        f"\nKandydaci do portfela: "
        f"{len(candidates)}"
    )

    for candidate in candidates:
        print(
            f"- {candidate['ticker']} | "
            f"{candidate['score']}/10 | "
            f"{candidate['signal']}"
        )

    # --------------------------------------------------------
    # DYWERSYFIKACJA
    # --------------------------------------------------------

    print("\nWYBÓR TOP 3")

    (
        selected,
        selection_details,
        rejection_reasons
    ) = select_diversified_candidates(candidates)

    if selected:
        for result in selected:
            print(
                f"{result.get('ticker')} | "
                f"{result.get('score')}/10 | "
                f"Sektor: "
                f"{get_sector(result.get('ticker'))}"
            )

    else:
        print(
            "Nie znaleziono kandydatów."
        )

    print("\nSZCZEGÓŁY DYWERSYFIKACJI")

    print(
        format_selection_details(
            selection_details,
            rejection_reasons
        )
    )

    # --------------------------------------------------------
    # ALOKACJA WIRTUALNEGO KAPITAŁU
    # --------------------------------------------------------

    allocations, summary = allocate_portfolio(
        selected
    )

    print_portfolio(
        allocations,
        summary
    )

    # --------------------------------------------------------
    # HISTORIA SKUTECZNOŚCI SYGNAŁÓW
    # --------------------------------------------------------

    print(
        "\nAKTUALIZACJA HISTORII SYGNAŁÓW"
    )

    try:
        performance_statistics = update_performance(
            results
        )

    except Exception as error:
        print(
            f"Błąd historii skuteczności: {error}"
        )

        performance_statistics = {}

    # --------------------------------------------------------
    # HISTORIA PORTFELA I EW_UNIVERSE
    # --------------------------------------------------------

    print(
        "\nAKTUALIZACJA HISTORII PORTFELA"
    )

    try:
        (
            portfolio_statistics,
            portfolio_status
        ) = update_portfolio_history(
            allocations,
            summary,
            results
        )

    except Exception as error:
        print(
            f"Błąd historii portfela: {error}"
        )

        portfolio_statistics = {}

        portfolio_status = (
            "Nie udało się zaktualizować historii portfela."
        )

    print("\nSTATYSTYKI PORTFELA VS EW_UNIVERSE")

    print(portfolio_status)

    print(
        format_portfolio_statistics(
            portfolio_statistics
        )
    )

    # --------------------------------------------------------
    # BACKTEST PORTFELOWY
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("URUCHAMIANIE BACKTESTU HISTORYCZNEGO")
    print("=" * 65)
 
    try:
        backtest_results = run_backtest(
            instruments
        )

        backtest_report = format_backtest_results(
            backtest_results
        )

        print("\nPODSUMOWANIE BACKTESTU")
        print(backtest_report)

    except Exception as error:
        import traceback

        print("BŁĄD BACKTESTU:")
        traceback.print_exc()

        backtest_report = (
            f"Nie udało się wykonać backtestu.\n"
            f"Błąd: {type(error).__name__}: {error}"
        )
    # --------------------------------------------------------
    # RAPORT DISCORD
    # --------------------------------------------------------

    print("\nWYSYŁANIE RAPORTU DISCORD")

    send_discord_report(
        results,
        selected,
        allocations,
        summary,
        signal_summary,
        performance_statistics,
        selection_details,
        rejection_reasons,
        portfolio_statistics,
        portfolio_status,
        backtest_report
    )

    print("\n" + "=" * 65)
    print(
        f"{PROJECT_NAME} v{VERSION} | ZAKOŃCZONO"
    )
    print("=" * 65)


if __name__ == "__main__":
    start()

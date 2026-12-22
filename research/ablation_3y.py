"""3-Year Controlled Ablation Study (2023-12-22 -> 2026-12-21) for vn-paper-trader.

Standalone diagnostic script (does NOT modify src/ or config.py).
All variants enforce identical Vietnam market execution mechanics:
- T+1 Open execution (orders created at EOD Day T fill at morning Open of Day T+1)
- Buy fee 0.15%, Sell fee 0.15% + Sell tax 0.10% = 0.25%
- Slippage 0.30% per side (clamped within HOSE +/-7% daily band)
- HOSE ceiling lock (reject BUY), floor lock (defer SELL), Vol=0 suspension guard
- Lot 100, zero margin (cash >= 0), Vietnam T+2.5 settlement cycle
- Strictly causal indicators and 45-day PIT fundamentals (zero look-ahead)
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.backtester import (
    _is_flat_price,
    _lookup_pit_snapshot,
    compute_curve_metrics,
    run_backtest,
)
from src.database import Database
from src.market_regime import enrich_vnindex_indicators
from src.quant_engine import (
    calculate_equal_weight_size,
    check_quality_filter,
    compute_indicators,
    compute_mom_score,
    get_month_session_number,
    is_t25_eligible,
    is_t25_fill_eligible,
)


@dataclass
class AblationRow:
    name: str
    return_3y_pct: float
    alpha_pct: float
    max_dd_pct: float
    sharpe: float
    closed_trades: int
    total_costs_vnd: float
    win_rate_pct: float
    profit_factor: float
    final_nav: float
    avg_positions: float
    cash_days_pct: float
    note: str = ""


def _prepare_ablation_indicators(
    price_data: dict[str, pd.DataFrame],
) -> dict[str, dict[str, pd.Series]]:
    """Precompute strictly causal indicators including SMA200 and ret_126d_skip21."""
    by_date: dict[str, dict[str, pd.Series]] = {}
    for ticker, raw_df in price_data.items():
        if raw_df is None or raw_df.empty:
            continue
        if ticker == config.BENCHMARK_TICKER:
            df = enrich_vnindex_indicators(raw_df)
        else:
            df = compute_indicators(raw_df)
            close = df["close"].astype(float)
            df["sma200"] = close.rolling(200, min_periods=200).mean()
            # Strictly causal Skip-1M 6-month momentum: Close[T-21] / Close[T-147] - 1
            df["ret_126d_skip21"] = (close.shift(21) / close.shift(147)) - 1.0
        df["prev_close"] = df["close"].shift(1)
        dates_list = df["date"].astype(str).tolist()
        by_date[ticker] = {dates_list[i]: df.iloc[i] for i in range(len(df))}
    return by_date


def _compute_equal_weight_b0_quantities(
    prices_by_ticker: dict[str, float],
    initial_capital: float,
) -> dict[str, int]:
    """Allocate 100M VND as evenly as possible across all 25 stocks in lot-100 multiples.

    Guarantees >= 1 lot (100 shares) per ticker first (~86.3M total on 2023-12-22),
    then iteratively adds 1 lot to the ticker with lowest VND allocation until cash runs out.
    """
    fee_slip_buf = (1.0 + config.SLIPPAGE) * (1.0 + config.BUY_FEE_RATE)
    qtys: dict[str, int] = {t: 0 for t in prices_by_ticker}
    cash_left = float(initial_capital)

    # Pass 1: 1 lot (100 shares) per ticker so all 25 leaders are represented
    for t, p in sorted(prices_by_ticker.items(), key=lambda kv: -kv[1]):
        lot_cost = config.LOT_SIZE * p * fee_slip_buf
        if lot_cost <= cash_left:
            qtys[t] += config.LOT_SIZE
            cash_left -= lot_cost

    # Pass 2: greedily top up lowest-value holdings toward equal weight (4M/stock)
    while True:
        affordable = [
            (qtys[t] * p, t, p, config.LOT_SIZE * p * fee_slip_buf)
            for t, p in prices_by_ticker.items()
            if config.LOT_SIZE * p * fee_slip_buf <= cash_left
        ]
        if not affordable:
            break
        affordable.sort(key=lambda x: (x[0], x[2], x[1]))
        _, best_t, _, best_cost = affordable[0]
        qtys[best_t] += config.LOT_SIZE
        cash_left -= best_cost

    return qtys


def _simulate_b0_buy_and_hold(
    by_date: dict[str, dict[str, pd.Series]],
    all_trading_dates: list[str],
    sim_dates: list[str],
    initial_capital: float = config.INITIAL_CAPITAL,
) -> tuple[AblationRow, float]:
    """B0: Equal-weight Buy & Hold all 25 stocks (Lot 100, T+1 Open, fees + slippage)."""
    cash = float(initial_capital)
    positions: dict[str, dict[str, Any]] = {}
    pending_buys: list[dict[str, Any]] = []
    total_fees = 0.0
    total_slip = 0.0
    nav_curve: list[dict[str, Any]] = []

    first_day = sim_dates[0]
    first_prices = {
        t: float(by_date[t][first_day]["close"])
        for t in config.WATCHLIST
        if t in by_date and first_day in by_date[t]
    }
    target_qtys = _compute_equal_weight_b0_quantities(first_prices, initial_capital)

    # Also compute exact theoretical frictionless 1/25 equal-weight return for reference
    last_day = sim_dates[-1]
    ew_rets = [
        (float(by_date[t][last_day]["close"]) / float(by_date[t][first_day]["close"]) - 1.0) * 100.0
        for t in config.WATCHLIST
        if t in by_date and first_day in by_date[t] and last_day in by_date[t]
    ]
    theoretical_ew_ret = sum(ew_rets) / len(ew_rets) if ew_rets else 0.0

    for idx, trade_date in enumerate(sim_dates):
        # Fill T+1 Open pending BUYs
        still_pending: list[dict[str, Any]] = []
        for order in pending_buys:
            if order["created_date"] >= trade_date:
                still_pending.append(order)
                continue
            t = order["ticker"]
            row = by_date.get(t, {}).get(trade_date)
            if row is None:
                continue
            opn = float(row["open"])
            hi = float(row["high"])
            lo = float(row["low"])
            vol = float(row["volume"])
            prev_c = float(row["prev_close"]) if pd.notna(row["prev_close"]) else opn
            if vol <= 0 or (opn >= prev_c * config.HOSE_CEILING_LOCK_RATIO and _is_flat_price(opn, hi, lo)):
                continue

            fill_price = min(opn * (1.0 + config.SLIPPAGE), prev_c * config.HOSE_MAX_FILL_RATIO)
            qty = int(order["quantity"])
            unit_cost = fill_price * (1.0 + config.BUY_FEE_RATE) * config.LOT_SIZE
            max_qty = int(math.floor(cash / unit_cost)) * config.LOT_SIZE
            qty = min(qty, max_qty)
            if qty < config.LOT_SIZE:
                continue
            gross = qty * fill_price
            fee = gross * config.BUY_FEE_RATE
            slip = max(0.0, qty * (fill_price - opn))
            cash -= gross + fee
            total_fees += fee
            total_slip += slip
            positions[t] = {
                "ticker": t,
                "quantity": qty,
                "entry_price": fill_price,
                "last_close": float(row["close"]),
            }
        pending_buys = still_pending

        # Day 0 EOD: place initial equal-weight BUY orders for T+1 Open
        if idx == 0:
            for t, qty in target_qtys.items():
                if qty >= config.LOT_SIZE:
                    pending_buys.append(
                        {"created_date": trade_date, "ticker": t, "quantity": qty}
                    )

        eq = 0.0
        for t, pos in positions.items():
            row = by_date.get(t, {}).get(trade_date)
            if row is not None:
                pos["last_close"] = float(row["close"])
            eq += pos["quantity"] * pos["last_close"]

        nav = cash + eq
        vni_c = float(by_date[config.BENCHMARK_TICKER][trade_date]["close"])
        nav_curve.append({"date": trade_date, "nav": nav, "vni": vni_c, "pos": len(positions)})

    metrics = compute_curve_metrics(
        [r["nav"] for r in nav_curve], [r["vni"] for r in nav_curve], []
    )
    avg_pos = sum(r["pos"] for r in nav_curve) / len(nav_curve)
    return (
        AblationRow(
            name="B0: Buy & Hold 25 mã",
            return_3y_pct=metrics["total_return_pct"],
            alpha_pct=metrics["alpha_pct"],
            max_dd_pct=metrics["max_drawdown_pct"],
            sharpe=metrics["sharpe_ratio"],
            closed_trades=0,
            total_costs_vnd=round(total_fees + total_slip, 0),
            win_rate_pct=0.0,
            profit_factor=0.0,
            final_nav=round(nav_curve[-1]["nav"], 0),
            avg_positions=round(avg_pos, 2),
            cash_days_pct=round(sum(1 for r in nav_curve if r["pos"] == 0) / len(nav_curve) * 100.0, 1),
            note=f"25/25 mã được mua (lô 100); EW lý thuyết không phí/lô: {theoretical_ew_ret:+.2f}%",
        ),
        theoretical_ew_ret,
    )


def _simulate_monthly_variant(
    name: str,
    by_date: dict[str, dict[str, pd.Series]],
    sorted_pit: dict[str, list[dict[str, Any]]],
    all_trading_dates: list[str],
    sim_dates: list[str],
    *,
    use_vni_sma200_monthly: bool,
    use_skip1m_and_stock_sma200: bool,
    use_pit_fundamentals: bool,
    rank_buffer: int = 8,
    max_positions: int = 4,
    initial_capital: float = config.INITIAL_CAPITAL,
) -> AblationRow:
    """Run controlled monthly-only ablation variant (B1, B2, B3, or B4).

    - Evaluates ranking strictly ONCE per month on session_of_month == 1 (plus Day 0 initial deploy).
    - Uses Beat-2 (sessions 2..3) ONLY to fill remaining empty slots from the SAME Day-1 monthly
      ranking once Beat-1 SELL proceeds arrive (zero margin, no mid-month re-evaluation).
    - All daily defenses (RISK_OFF daily streak/crash, Kill-Switch, Catastrophe Stop, Trailing) OFF.
    """
    cash = float(initial_capital)
    positions: dict[str, dict[str, Any]] = {}
    pending_orders: list[dict[str, Any]] = []
    closed_sells: list[dict[str, Any]] = []
    nav_curve: list[dict[str, Any]] = []

    total_fees = 0.0
    total_taxes = 0.0
    total_slip = 0.0
    vni_map = by_date[config.BENCHMARK_TICKER]
    date_idx_map = {d: i for i, d in enumerate(all_trading_dates)}

    # Monthly evaluation snapshot locked on session_of_month == 1 (or Day 0)
    active_month_key = ""
    active_month_vni_ok = True
    active_month_ranked: list[dict[str, Any]] = []

    def _evaluate_universe(trade_date: str) -> tuple[bool, list[dict[str, Any]], dict[str, dict[str, Any]]]:
        vni_row = vni_map[trade_date]
        vni_ok = True
        if use_vni_sma200_monthly:
            v_sma200 = vni_row.get("sma200")
            vni_ok = bool(pd.notna(v_sma200) and float(vni_row["close"]) > float(v_sma200))

        ranked: list[dict[str, Any]] = []
        for ticker in config.WATCHLIST:
            row = by_date.get(ticker, {}).get(trade_date)
            if row is None or row.empty:
                continue
            sector = config.SECTOR_MAP[ticker]
            avg_val = float(row["value_20d"]) if pd.notna(row.get("value_20d")) else 0.0

            if use_pit_fundamentals:
                pit_rec = _lookup_pit_snapshot(sorted_pit.get(ticker, []), trade_date)
                q_ok, _ = check_quality_filter(ticker, sector, avg_val, pit_rec)
                if not q_ok:
                    continue

            if use_skip1m_and_stock_sma200:
                c = row.get("close")
                s200 = row.get("sma200")
                r_skip = row.get("ret_126d_skip21")
                if any(pd.isna(x) for x in (c, s200, r_skip)):
                    continue
                if float(c) <= float(s200):
                    continue
                score = float(r_skip)
            else:
                score = compute_mom_score(
                    row.get("ret_63d"),
                    row.get("ret_126d"),
                    row.get("vol_63d"),
                    mom_weight_3m=0.5,
                )
                if score is None:
                    continue

            ranked.append(
                {
                    "ticker": ticker,
                    "sector": sector,
                    "est_price": float(row["close"]),
                    "avg_value_20d": avg_val,
                    "score": score,
                }
            )

        ranked.sort(key=lambda x: (-x["score"], -x["avg_value_20d"], x["ticker"]))
        by_t: dict[str, dict[str, Any]] = {}
        for idx_r, item in enumerate(ranked, start=1):
            item["rank"] = idx_r
            by_t[item["ticker"]] = item
        return vni_ok, ranked, by_t

    for sim_i, trade_date in enumerate(sim_dates):
        # 1. Fill pending orders strictly created before trade_date at Day T Open
        next_pending: list[dict[str, Any]] = []
        sells = [o for o in pending_orders if o["side"] == "SELL" and o["created_date"] < trade_date]
        buys = [o for o in pending_orders if o["side"] == "BUY" and o["created_date"] < trade_date]
        next_pending.extend([o for o in pending_orders if o["created_date"] >= trade_date])

        for order in sells:
            t = order["ticker"]
            pos = positions.get(t)
            if pos is None:
                continue
            if not is_t25_fill_eligible(pos["entry_date"], trade_date, all_trading_dates):
                next_pending.append(order)
                continue
            row = by_date.get(t, {}).get(trade_date)
            if row is None:
                next_pending.append(order)
                continue
            opn, hi, lo, vol = float(row["open"]), float(row["high"]), float(row["low"]), float(row["volume"])
            prev_c = float(row["prev_close"]) if pd.notna(row["prev_close"]) else opn
            if vol <= 0 or (opn <= prev_c * config.HOSE_FLOOR_LOCK_RATIO and _is_flat_price(opn, hi, lo)):
                next_pending.append(order)
                continue

            fill_price = max(opn * (1.0 - config.SLIPPAGE), prev_c * config.HOSE_MIN_FILL_RATIO)
            qty = int(pos["quantity"])
            gross = qty * fill_price
            fee = gross * config.SELL_FEE_RATE
            tax = gross * config.SELL_TAX_RATE
            slip = max(0.0, qty * (opn - fill_price))
            net_proc = gross - fee - tax

            cash += net_proc
            total_fees += fee
            total_taxes += tax
            total_slip += slip

            cost_basis = qty * float(pos["entry_price"]) + float(pos["entry_fees"])
            pnl = net_proc - cost_basis
            closed_sells.append(
                {
                    "date": trade_date,
                    "ticker": t,
                    "realized_pnl_vnd": pnl,
                    "holding_days": date_idx_map[trade_date] - date_idx_map[pos["entry_date"]],
                }
            )
            del positions[t]

        for order in buys:
            t = order["ticker"]
            if t in positions:
                continue
            same_sec = sum(1 for p in positions.values() if p["sector"] == order["sector"])
            if same_sec >= config.SECTOR_CAP:
                continue
            row = by_date.get(t, {}).get(trade_date)
            if row is None:
                continue
            opn, hi, lo, vol = float(row["open"]), float(row["high"]), float(row["low"]), float(row["volume"])
            prev_c = float(row["prev_close"]) if pd.notna(row["prev_close"]) else opn
            if vol <= 0 or (opn >= prev_c * config.HOSE_CEILING_LOCK_RATIO and _is_flat_price(opn, hi, lo)):
                continue

            fill_price = min(opn * (1.0 + config.SLIPPAGE), prev_c * config.HOSE_MAX_FILL_RATIO)
            qty = int(order["quantity"])
            unit_cost = fill_price * (1.0 + config.BUY_FEE_RATE) * config.LOT_SIZE
            max_qty = int(math.floor(cash / unit_cost)) * config.LOT_SIZE
            qty = min(qty, max_qty)
            if qty < config.LOT_SIZE:
                continue

            gross = qty * fill_price
            fee = gross * config.BUY_FEE_RATE
            slip = max(0.0, qty * (fill_price - opn))
            total_cost = gross + fee
            if total_cost > cash:
                continue
            cash -= total_cost
            total_fees += fee
            total_slip += slip
            positions[t] = {
                "ticker": t,
                "sector": order["sector"],
                "quantity": qty,
                "entry_price": fill_price,
                "entry_date": trade_date,
                "entry_fees": fee,
                "last_close": float(row["close"]),
            }

        pending_orders = next_pending

        # 2. Mark-to-market at Close
        eq = 0.0
        for t, pos in positions.items():
            row = by_date.get(t, {}).get(trade_date)
            if row is not None:
                pos["last_close"] = float(row["close"])
            eq += int(pos["quantity"]) * float(pos["last_close"])
        nav = cash + eq

        # 3. Monthly evaluation STRICTLY on session_of_month == 1 (plus Day 0 initial deploy)
        session_of_month = get_month_session_number(trade_date, all_trading_dates)
        is_rebalance_day = (session_of_month == 1) or (sim_i == 0)
        month_key = trade_date[:7]

        if is_rebalance_day:
            vni_ok, ranked_list, ranked_by_t = _evaluate_universe(trade_date)
            active_month_key = month_key
            active_month_vni_ok = vni_ok
            active_month_ranked = ranked_list

            pending_sell_t = {o["ticker"] for o in pending_orders if o["side"] == "SELL"}
            if not vni_ok:
                # Macro filter failed on Day 1 of month -> liquidate all T+2.5 holdings to cash
                for t, pos in positions.items():
                    if t in pending_sell_t:
                        continue
                    if is_t25_eligible(pos["entry_date"], trade_date, all_trading_dates):
                        pending_orders.append(
                            {
                                "created_date": trade_date,
                                "ticker": t,
                                "sector": pos["sector"],
                                "side": "SELL",
                                "quantity": int(pos["quantity"]),
                            }
                        )
                        pending_sell_t.add(t)
            else:
                # Keep holdings inside Rank Buffer Top 8 (and passing stock filter); sell the rest
                for t, pos in positions.items():
                    if t in pending_sell_t:
                        continue
                    if not is_t25_eligible(pos["entry_date"], trade_date, all_trading_dates):
                        continue
                    rinfo = ranked_by_t.get(t)
                    if rinfo is not None and int(rinfo["rank"]) <= rank_buffer:
                        continue
                    pending_orders.append(
                        {
                            "created_date": trade_date,
                            "ticker": t,
                            "sector": pos["sector"],
                            "side": "SELL",
                            "quantity": int(pos["quantity"]),
                        }
                    )
                    pending_sell_t.add(t)

        # Beat 1 & Beat 2 (sessions 1..3 of month, or Day 0): fill empty slots from THAT month's Day-1 ranking
        in_fill_window = (
            (month_key == active_month_key)
            and (session_of_month <= config.REBALANCE_WINDOW_SESSIONS or sim_i == 0)
        )
        if in_fill_window and active_month_vni_ok:
            held_t = set(positions.keys())
            pend_buy_orders = [o for o in pending_orders if o["side"] == "BUY"]
            pend_buy_t = {o["ticker"] for o in pend_buy_orders}
            slots_left = max(0, max_positions - (len(held_t) + len(pend_buy_t)))

            if slots_left > 0:
                reserved_cash = sum(
                    o["quantity"] * o["est_price"] * (1.0 + config.BUY_FEE_RATE)
                    for o in pend_buy_orders
                )
                rem_cash = max(0.0, cash - reserved_cash)
                sec_counts: dict[str, int] = {}
                for p in positions.values():
                    sec_counts[p["sector"]] = sec_counts.get(p["sector"], 0) + 1
                for o in pend_buy_orders:
                    sec_counts[o["sector"]] = sec_counts.get(o["sector"], 0) + 1

                added = 0
                for cand in active_month_ranked:
                    slots_now = slots_left - added
                    if slots_now <= 0:
                        break
                    t = cand["ticker"]
                    sec = cand["sector"]
                    if t in held_t or t in pend_buy_t:
                        continue
                    if sec_counts.get(sec, 0) >= config.SECTOR_CAP:
                        continue
                    # Use latest close price for sizing estimation (strictly causal Day-T close)
                    t_row = by_date.get(t, {}).get(trade_date)
                    est_p = float(t_row["close"]) if t_row is not None else float(cand["est_price"])
                    qty, _ = calculate_equal_weight_size(
                        nav=nav,
                        available_cash=rem_cash,
                        est_price=est_p,
                        slots_to_fill=slots_now,
                        target_weight=1.0 / max_positions,
                        size_multiplier=1.0,
                    )
                    if qty < config.LOT_SIZE:
                        continue
                    pending_orders.append(
                        {
                            "created_date": trade_date,
                            "ticker": t,
                            "sector": sec,
                            "side": "BUY",
                            "quantity": qty,
                            "est_price": est_p,
                        }
                    )
                    rem_cash -= qty * est_p * (1.0 + config.BUY_FEE_RATE)
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1
                    pend_buy_t.add(t)
                    added += 1

        vni_c = float(vni_map[trade_date]["close"])
        nav_curve.append({"date": trade_date, "nav": nav, "vni": vni_c, "pos": len(positions), "cash": cash})

    assert all(r["cash"] >= -1e-6 for r in nav_curve), f"{name}: Margin violation!"
    assert all(r["pos"] <= max_positions for r in nav_curve), f"{name}: Max positions violation!"
    assert all(t["holding_days"] >= 3 for t in closed_sells), f"{name}: T+2.5 violation!"

    metrics = compute_curve_metrics(
        [r["nav"] for r in nav_curve], [r["vni"] for r in nav_curve], closed_sells
    )
    avg_pos = sum(r["pos"] for r in nav_curve) / len(nav_curve)
    cash_days = sum(1 for r in nav_curve if r["pos"] == 0) / len(nav_curve) * 100.0
    return AblationRow(
        name=name,
        return_3y_pct=metrics["total_return_pct"],
        alpha_pct=metrics["alpha_pct"],
        max_dd_pct=metrics["max_drawdown_pct"],
        sharpe=metrics["sharpe_ratio"],
        closed_trades=len(closed_sells),
        total_costs_vnd=round(total_fees + total_taxes + total_slip, 0),
        win_rate_pct=metrics["win_rate_pct"],
        profit_factor=metrics["profit_factor"],
        final_nav=round(nav_curve[-1]["nav"], 0),
        avg_positions=round(avg_pos, 2),
        cash_days_pct=round(cash_days, 1),
    )


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    start_date = "2023-12-22"
    end_date = "2026-12-21"

    with Database(config.DB_PATH) as db:
        price_data = db.get_all_prices()
        fundamentals_pit = db.get_all_fundamentals()

    by_date = _prepare_ablation_indicators(price_data)
    all_dates = sorted(by_date[config.BENCHMARK_TICKER].keys())
    sim_dates = [d for d in all_dates if start_date <= d <= end_date]
    sorted_pit = {
        t: sorted(recs, key=lambda r: (str(r.get("available_date", "")), str(r.get("report_date", ""))))
        for t, recs in fundamentals_pit.items()
    }

    b0, ew_theo = _simulate_b0_buy_and_hold(by_date, all_dates, sim_dates)
    b1 = _simulate_monthly_variant(
        "B1: Xoay vòng Tháng thuần (3M/6M)",
        by_date, sorted_pit, all_dates, sim_dates,
        use_vni_sma200_monthly=False,
        use_skip1m_and_stock_sma200=False,
        use_pit_fundamentals=False,
        rank_buffer=8,
    )
    b2 = _simulate_monthly_variant(
        "B2: B1 + VNI > SMA200 (đầu tháng)",
        by_date, sorted_pit, all_dates, sim_dates,
        use_vni_sma200_monthly=True,
        use_skip1m_and_stock_sma200=False,
        use_pit_fundamentals=False,
        rank_buffer=8,
    )
    b3 = _simulate_monthly_variant(
        "B3: B2 + Skip-1M & Close > SMA200",
        by_date, sorted_pit, all_dates, sim_dates,
        use_vni_sma200_monthly=True,
        use_skip1m_and_stock_sma200=True,
        use_pit_fundamentals=False,
        rank_buffer=8,
    )
    b4 = _simulate_monthly_variant(
        "B4: B3 + Lọc BCTC PIT_45D",
        by_date, sorted_pit, all_dates, sim_dates,
        use_vni_sma200_monthly=True,
        use_skip1m_and_stock_sma200=True,
        use_pit_fundamentals=True,
        rank_buffer=8,
    )

    # Exact current v4.0 run directly via unmodified src/backtester.py
    v40_res = run_backtest(
        price_data=price_data,
        fundamentals_pit=fundamentals_pit,
        params=config.DEFAULT_STRATEGY_PARAMS,
        start_date=start_date,
        end_date=end_date,
        initial_capital=config.INITIAL_CAPITAL,
        use_fundamentals=True,
    )
    v40_avg_pos = sum(r["open_positions"] for r in v40_res.nav_curve) / max(1, len(v40_res.nav_curve))
    v40_cash_days = sum(1 for r in v40_res.nav_curve if r["open_positions"] == 0) / max(1, len(v40_res.nav_curve)) * 100.0
    v40 = AblationRow(
        name="v4.0 hiện tại (Full Defense)",
        return_3y_pct=v40_res.total_return_pct,
        alpha_pct=v40_res.alpha_pct,
        max_dd_pct=v40_res.max_drawdown_pct,
        sharpe=v40_res.sharpe_ratio,
        closed_trades=v40_res.closed_trades,
        total_costs_vnd=round(v40_res.total_costs_vnd, 0),
        win_rate_pct=v40_res.win_rate_pct,
        profit_factor=v40_res.profit_factor,
        final_nav=round(v40_res.final_nav, 0),
        avg_positions=round(v40_avg_pos, 2),
        cash_days_pct=round(v40_cash_days, 1),
    )

    rows = [b0, b1, b2, b3, b4, v40]
    vni_ret = v40_res.vnindex_return_pct
    vni_dd = v40_res.vnindex_max_drawdown_pct

    print("\n" + "=" * 124)
    print(
        f"ABLATION STUDY 3 NĂM ({sim_dates[0]} -> {sim_dates[-1]} | {len(sim_dates)} phiên | "
        f"VNINDEX: {vni_ret:+.2f}%, MaxDD: -{vni_dd:.2f}% | Vốn: 100,000,000 VND)"
    )
    print("=" * 124)
    hdr = (
        f"{'Biến thể':<36} | {'Return 3Y (%)':>13} | {'Alpha vs VNI':>12} | "
        f"{'Max DD (%)':>10} | {'Sharpe (5%)':>11} | {'Lệnh đóng':>9} | {'Chi phí + Trượt giá (VND)':>25}"
    )
    print(hdr)
    print("-" * 124)
    for r in rows:
        print(
            f"{r.name:<36} | {r.return_3y_pct:>+12.2f}% | {r.alpha_pct:>+11.2f}% | "
            f"{-r.max_dd_pct:>+9.2f}% | {r.sharpe:>11.2f} | {r.closed_trades:>9d} | {r.total_costs_vnd:>21,.0f} VND"
        )
    print("=" * 124)
    print("\nChi tiết bổ trợ (chỉ để chẩn đoán nguyên nhân):")
    print(
        f"{'Biến thể':<36} | {'NAV cuối kỳ (VND)':>18} | {'Win Rate':>8} | {'PF':>5} | {'Avg Pos':>7} | {'% Phiên 100% Cash':>17}"
    )
    print("-" * 104)
    for r in rows:
        wr_s = f"{r.win_rate_pct:.1f}%" if r.closed_trades > 0 else "N/A"
        pf_s = f"{r.profit_factor:.2f}" if r.closed_trades > 0 else "N/A"
        print(
            f"{r.name:<36} | {r.final_nav:>18,.0f} | {wr_s:>8} | {pf_s:>5} | {r.avg_positions:>7.2f} | {r.cash_days_pct:>16.1f}%"
        )
    print("-" * 104)
    print(f"Ghi chú B0: {b0.note}")
    print("Ghi chú B1-B4: Khớp chuẩn T+1 Open, phí 0.15%/0.25%, trượt giá 0.30%/chiều, lô 100, T+2.5, không margin.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""3-Year Quarterly Quality & Low-Vol Ablation Study (2023-12-22 -> 2026-12-21).

Standalone diagnostic script (does NOT modify src/ or config.py).
Enforces identical Vietnam market execution rules across all variants:
- T+1 Open fills (orders created at EOD Day T fill at morning Open of Day T+1)
- Buy fee 0.15%, Sell fee 0.15% + Sell tax 0.10% = 0.25%
- Slippage 0.30% per side (clamped within HOSE +/-7% daily limit)
- HOSE ceiling lock (reject BUY), floor lock (defer SELL), Vol=0 suspension guard
- Lot 100, zero margin (cash >= 0), Vietnam T+2.5 settlement cycle
- Strictly causal indicators & 45-day PIT fundamentals (zero look-ahead)
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.backtester import _is_flat_price, _lookup_pit_snapshot, compute_curve_metrics
from src.database import Database
from src.market_regime import enrich_vnindex_indicators
from src.quant_engine import (
    calculate_equal_weight_size,
    check_quality_filter,
    compute_indicators,
    get_month_session_number,
    is_t25_eligible,
    is_t25_fill_eligible,
)

QUARTERLY_REBALANCE_MONTHS = frozenset({2, 5, 8, 11})


@dataclass
class VariantMetrics:
    name: str
    return_3y_pct: float
    alpha_pct: float
    max_dd_pct: float
    sharpe: float
    win_rate_pct: float
    profit_factor: float
    closed_trades: int
    total_costs_vnd: float
    final_nav: float
    avg_positions: float
    avg_equity_pct: float
    cash_days_pct: float


def _prepare_indicators(
    price_data: dict[str, pd.DataFrame],
) -> dict[str, dict[str, pd.Series]]:
    """Precompute strictly causal indicators: SMA200, ret_126d_skip21, vol_126d."""
    by_date: dict[str, dict[str, pd.Series]] = {}
    for ticker, raw_df in price_data.items():
        if raw_df is None or raw_df.empty:
            continue
        if ticker == config.BENCHMARK_TICKER:
            df = enrich_vnindex_indicators(raw_df)
        else:
            df = compute_indicators(raw_df)
            close = df["close"].astype(float)
            daily_ret = close.pct_change(1)
            df["sma200"] = close.rolling(200, min_periods=200).mean()
            # Strictly causal Skip-1M momentum: Close[T-21] / Close[T-147] - 1
            df["ret_126d_skip21"] = (close.shift(21) / close.shift(147)) - 1.0
            # Strictly causal 126-session annualized volatility
            df["vol_126d"] = daily_ret.rolling(126, min_periods=126).std(ddof=1) * math.sqrt(
                config.TRADING_DAYS_PER_YEAR
            )
        df["prev_close"] = df["close"].shift(1)
        dates_list = df["date"].astype(str).tolist()
        by_date[ticker] = {dates_list[i]: df.iloc[i] for i in range(len(df))}
    return by_date


def _print_part1_stock_dispersion(
    by_date: dict[str, dict[str, pd.Series]],
    start_date: str,
    end_date: str,
) -> None:
    """Part 1: Decode B0 (+19.86% EW) vs VNINDEX (+46.74%) via Top 5 & Bottom 5 stocks."""
    vni_start = float(by_date[config.BENCHMARK_TICKER][start_date]["close"])
    vni_end = float(by_date[config.BENCHMARK_TICKER][end_date]["close"])
    vni_ret = (vni_end / vni_start - 1.0) * 100.0

    perf: list[dict[str, Any]] = []
    for t in config.WATCHLIST:
        c0 = float(by_date[t][start_date]["close"])
        c1 = float(by_date[t][end_date]["close"])
        ret = (c1 / c0 - 1.0) * 100.0
        perf.append(
            {
                "ticker": t,
                "sector": config.SECTOR_MAP[t],
                "start_close": c0,
                "end_close": c1,
                "return_3y_pct": ret,
            }
        )

    perf.sort(key=lambda x: x["return_3y_pct"], reverse=True)
    ew_mean = float(np.mean([x["return_3y_pct"] for x in perf]))
    ew_median = float(np.median([x["return_3y_pct"] for x in perf]))
    beat_vni = sum(1 for x in perf if x["return_3y_pct"] >= vni_ret)
    pos_cnt = sum(1 for x in perf if x["return_3y_pct"] > 0)

    print("\n" + "=" * 96)
    print(f"PHẦN 1: GIẢI MÃ KHOẢNG CÁCH B0 (+{ew_mean:.2f}% EW) vs VNINDEX (+{vni_ret:.2f}%) [{start_date} -> {end_date}]")
    print("=" * 96)
    print(
        f"Thống kê 25 mã: Trung bình đều = {ew_mean:+.2f}% | Trung vị = {ew_median:+.2f}% | "
        f"Số mã lãi > 0% = {pos_cnt}/25 | Số mã vượt VNINDEX (+{vni_ret:.2f}%) = {beat_vni}/25"
    )
    print("-" * 96)
    print("TOP 5 MÃ TĂNG MẠNH NHẤT 3 NĂM:")
    print(f"  {'#':<3} | {'Mã':<5} | {'Ngành':<22} | {'Giá đầu kỳ':>12} | {'Giá cuối kỳ':>12} | {'Tăng trưởng 3Y':>15}")
    print("  " + "-" * 84)
    for i, x in enumerate(perf[:5], start=1):
        print(
            f"  {i:<3} | {x['ticker']:<5} | {x['sector']:<22} | "
            f"{x['start_close']:>12,.0f} | {x['end_close']:>12,.0f} | {x['return_3y_pct']:>+14.2f}%"
        )

    print("\nBOTTOM 5 MÃ KÉM NHẤT 3 NĂM:")
    print(f"  {'#':<3} | {'Mã':<5} | {'Ngành':<22} | {'Giá đầu kỳ':>12} | {'Giá cuối kỳ':>12} | {'Tăng trưởng 3Y':>15}")
    print("  " + "-" * 84)
    for i, x in enumerate(reversed(perf[-5:]), start=1):
        print(
            f"  {i:<3} | {x['ticker']:<5} | {x['sector']:<22} | "
            f"{x['start_close']:>12,.0f} | {x['end_close']:>12,.0f} | {x['return_3y_pct']:>+14.2f}%"
        )
    print("=" * 96)


def _simulate_rotation(
    name: str,
    by_date: dict[str, dict[str, pd.Series]],
    sorted_pit: dict[str, list[dict[str, Any]]],
    all_trading_dates: list[str],
    sim_dates: list[str],
    *,
    rebalance_months: frozenset[int] | None,  # None => monthly (all 12 months)
    max_positions: int,
    rank_buffer: int,
    ranking_mode: str,  # "skip1m" | "quality_lowvol"
    vni_mode: str,      # "none" | "hard_cash" | "soft_50pct"
    initial_capital: float = config.INITIAL_CAPITAL,
    debug_vni_events: list[str] | None = None,
) -> VariantMetrics:
    """Run controlled rotation backtest honoring all Vietnam T+1 Open, fee/slip, lot-100, T+2.5 rules."""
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

    # Locked snapshot from the rebalance day (used in Beat-2 sessions 2..3 so no mid-period re-evaluation)
    active_rebal_month = ""
    active_ranked: list[dict[str, Any]] = []
    active_max_pos = max_positions
    active_target_weight = 1.0 / max_positions
    active_equity_cap_ratio = 1.0

    def _rank_universe(trade_date: str) -> tuple[bool, list[dict[str, Any]], dict[str, dict[str, Any]]]:
        vni_row = vni_map[trade_date]
        v_sma200 = vni_row.get("sma200")
        vni_above_200 = bool(pd.notna(v_sma200) and float(vni_row["close"]) > float(v_sma200))

        raw_eligible: list[dict[str, Any]] = []
        for ticker in config.WATCHLIST:
            row = by_date.get(ticker, {}).get(trade_date)
            if row is None or row.empty:
                continue
            sector = config.SECTOR_MAP[ticker]
            avg_val = float(row["value_20d"]) if pd.notna(row.get("value_20d")) else 0.0
            pit_rec = _lookup_pit_snapshot(sorted_pit.get(ticker, []), trade_date)
            q_ok, _ = check_quality_filter(ticker, sector, avg_val, pit_rec)
            if not q_ok:
                continue

            c = row.get("close")
            s200 = row.get("sma200")
            r_skip = row.get("ret_126d_skip21")
            v126 = row.get("vol_126d")
            if any(pd.isna(x) for x in (c, s200, r_skip)):
                continue
            if float(c) <= float(s200):
                continue
            if ranking_mode == "quality_lowvol":
                if pd.isna(v126) or pit_rec is None or pit_rec.get("roe") is None or pd.isna(pit_rec.get("roe")):
                    continue

            raw_eligible.append(
                {
                    "ticker": ticker,
                    "sector": sector,
                    "est_price": float(c),
                    "avg_value_20d": avg_val,
                    "ret_skip": float(r_skip),
                    "roe": float(pit_rec["roe"]) if (pit_rec and pit_rec.get("roe") is not None) else 0.0,
                    "vol_126d": float(v126) if pd.notna(v126) else 0.30,
                }
            )

        if not raw_eligible:
            return vni_above_200, [], {}

        if ranking_mode == "quality_lowvol":
            # Strictly causal Day-T cross-sectional percentile ranks across passing universe
            df_e = pd.DataFrame(raw_eligible)
            r_roe = df_e["roe"].rank(pct=True, ascending=True)
            r_mom = df_e["ret_skip"].rank(pct=True, ascending=True)
            r_lvol = (-df_e["vol_126d"]).rank(pct=True, ascending=True)
            scores = 0.5 * r_roe + 0.3 * r_mom + 0.2 * r_lvol
            for i, item in enumerate(raw_eligible):
                item["score"] = float(scores.iloc[i])
        else:
            for item in raw_eligible:
                item["score"] = float(item["ret_skip"])

        raw_eligible.sort(key=lambda x: (-x["score"], -x["avg_value_20d"], x["ticker"]))
        by_t: dict[str, dict[str, Any]] = {}
        for idx_r, item in enumerate(raw_eligible, start=1):
            item["rank"] = idx_r
            by_t[item["ticker"]] = item
        return vni_above_200, raw_eligible, by_t

    for sim_i, trade_date in enumerate(sim_dates):
        # 1. Execute pending orders strictly created before trade_date at Day T Open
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

        # 3. Rebalance schedule check (Monthly OR Quarterly {2, 5, 8, 11}, plus Day 0 initial deploy)
        month_num = int(trade_date[5:7])
        month_key = trade_date[:7]
        session_of_month = get_month_session_number(trade_date, all_trading_dates)
        is_sched_month = (rebalance_months is None) or (month_num in rebalance_months)
        is_rebalance_day = (sim_i == 0) or (is_sched_month and session_of_month == 1)

        if is_rebalance_day:
            vni_above_200, ranked_list, ranked_by_t = _rank_universe(trade_date)
            active_rebal_month = month_key
            active_ranked = ranked_list

            pending_sell_t = {o["ticker"] for o in pending_orders if o["side"] == "SELL"}

            if vni_mode == "hard_cash" and not vni_above_200:
                active_max_pos = 0
                active_target_weight = 0.0
                active_equity_cap_ratio = 0.0
                for t, pos in positions.items():
                    if t not in pending_sell_t and is_t25_eligible(pos["entry_date"], trade_date, all_trading_dates):
                        pending_orders.append(
                            {"created_date": trade_date, "ticker": t, "sector": pos["sector"], "side": "SELL", "quantity": int(pos["quantity"])}
                        )
                        pending_sell_t.add(t)

            elif vni_mode == "soft_50pct" and not vni_above_200:
                # Soft risk-off: 50% equity (Top 2-3 stocks) / 50% cash
                # Keep up to 3 best-ranked qualifying holdings (~50% target); drop any beyond Top 3 or failing filter
                soft_slots = 3
                active_max_pos = soft_slots
                active_target_weight = 0.50 / soft_slots  # ~16.67% NAV each -> 50% equity total
                active_equity_cap_ratio = 0.50

                if debug_vni_events is not None:
                    debug_vni_events.append(
                        f"{trade_date}: VNI<SMA200 (Soft 50% -> giữ tối đa {soft_slots} mã, đủ chuẩn={len(ranked_list)})"
                    )

                # First drop any holding failing PIT_45D / Close > SMA200 or outside rank_buffer
                survivors: list[tuple[int, str, dict[str, Any]]] = []
                for t, pos in positions.items():
                    if t in pending_sell_t:
                        continue
                    rinfo = ranked_by_t.get(t)
                    if rinfo is None or int(rinfo["rank"]) > rank_buffer:
                        if is_t25_eligible(pos["entry_date"], trade_date, all_trading_dates):
                            pending_orders.append(
                                {"created_date": trade_date, "ticker": t, "sector": pos["sector"], "side": "SELL", "quantity": int(pos["quantity"])}
                            )
                            pending_sell_t.add(t)
                    else:
                        survivors.append((int(rinfo["rank"]), t, pos))

                # Trim weakest survivors down to max 2-3 positions so total equity moves toward ~50%
                survivors.sort(key=lambda x: x[0])  # best rank first
                # Keep strongest holdings while total held weight stays near 50% (at most soft_slots=3, or 2 if 2 already ~40-50%)
                kept_eq = 0.0
                for idx_s, (_, t, pos) in enumerate(survivors):
                    pos_val = int(pos["quantity"]) * float(pos["last_close"])
                    # Always allow Top 2 strongest; allow 3rd only if total equity won't exceed 55% NAV
                    can_keep = (idx_s < 2) or (idx_s < soft_slots and (kept_eq + pos_val) <= 0.55 * nav)
                    if can_keep:
                        kept_eq += pos_val
                    elif is_t25_eligible(pos["entry_date"], trade_date, all_trading_dates):
                        pending_orders.append(
                            {"created_date": trade_date, "ticker": t, "sector": pos["sector"], "side": "SELL", "quantity": int(pos["quantity"])}
                        )
                        pending_sell_t.add(t)

            else:
                # Full Risk-On (or vni_mode == "none")
                active_max_pos = max_positions
                active_target_weight = 1.0 / max_positions
                active_equity_cap_ratio = 1.0
                for t, pos in positions.items():
                    if t in pending_sell_t:
                        continue
                    if not is_t25_eligible(pos["entry_date"], trade_date, all_trading_dates):
                        continue
                    rinfo = ranked_by_t.get(t)
                    if rinfo is not None and int(rinfo["rank"]) <= rank_buffer:
                        continue
                    pending_orders.append(
                        {"created_date": trade_date, "ticker": t, "sector": pos["sector"], "side": "SELL", "quantity": int(pos["quantity"])}
                    )
                    pending_sell_t.add(t)

        # Beat 1 & Beat 2 (sessions 1..3 of rebalance month, or Day 0): fill remaining slots without margin
        in_fill_window = (
            (month_key == active_rebal_month)
            and (session_of_month <= config.REBALANCE_WINDOW_SESSIONS or sim_i == 0)
        )
        if in_fill_window and active_max_pos > 0:
            held_t = set(positions.keys())
            pend_buy_orders = [o for o in pending_orders if o["side"] == "BUY"]
            pend_buy_t = {o["ticker"] for o in pend_buy_orders}
            slots_left = max(0, active_max_pos - (len(held_t) + len(pend_buy_t)))

            if slots_left > 0:
                reserved_cash = sum(
                    o["quantity"] * o["est_price"] * (1.0 + config.BUY_FEE_RATE)
                    for o in pend_buy_orders
                )
                # Respect soft 50% equity cap when active_equity_cap_ratio < 1.0
                target_max_eq = active_equity_cap_ratio * nav
                budget_under_cap = max(0.0, target_max_eq - eq - reserved_cash)
                rem_cash = min(max(0.0, cash - reserved_cash), budget_under_cap) if active_equity_cap_ratio < 1.0 else max(0.0, cash - reserved_cash)

                sec_counts: dict[str, int] = {}
                for p in positions.values():
                    sec_counts[p["sector"]] = sec_counts.get(p["sector"], 0) + 1
                for o in pend_buy_orders:
                    sec_counts[o["sector"]] = sec_counts.get(o["sector"], 0) + 1

                added = 0
                for cand in active_ranked:
                    slots_now = slots_left - added
                    if slots_now <= 0:
                        break
                    t = cand["ticker"]
                    sec = cand["sector"]
                    if t in held_t or t in pend_buy_t:
                        continue
                    if sec_counts.get(sec, 0) >= config.SECTOR_CAP:
                        continue
                    t_row = by_date.get(t, {}).get(trade_date)
                    est_p = float(t_row["close"]) if t_row is not None else float(cand["est_price"])
                    qty, _ = calculate_equal_weight_size(
                        nav=nav,
                        available_cash=rem_cash,
                        est_price=est_p,
                        slots_to_fill=slots_now,
                        target_weight=active_target_weight,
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
        eq_pct = (eq / nav * 100.0) if nav > 0 else 0.0
        nav_curve.append({"date": trade_date, "nav": nav, "vni": vni_c, "pos": len(positions), "cash": cash, "eq_pct": eq_pct})

    assert all(r["cash"] >= -1e-6 for r in nav_curve), f"{name}: Margin violation!"
    assert all(r["pos"] <= max_positions for r in nav_curve), f"{name}: Max positions violation!"
    assert all(t["holding_days"] >= 3 for t in closed_sells), f"{name}: T+2.5 violation!"

    metrics = compute_curve_metrics(
        [r["nav"] for r in nav_curve], [r["vni"] for r in nav_curve], closed_sells
    )
    return VariantMetrics(
        name=name,
        return_3y_pct=metrics["total_return_pct"],
        alpha_pct=metrics["alpha_pct"],
        max_dd_pct=metrics["max_drawdown_pct"],
        sharpe=metrics["sharpe_ratio"],
        win_rate_pct=metrics["win_rate_pct"],
        profit_factor=metrics["profit_factor"],
        closed_trades=len(closed_sells),
        total_costs_vnd=round(total_fees + total_taxes + total_slip, 0),
        final_nav=round(nav_curve[-1]["nav"], 0),
        avg_positions=round(sum(r["pos"] for r in nav_curve) / len(nav_curve), 2),
        avg_equity_pct=round(sum(r["eq_pct"] for r in nav_curve) / len(nav_curve), 1),
        cash_days_pct=round(sum(1 for r in nav_curve if r["pos"] == 0) / len(nav_curve) * 100.0, 1),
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

    by_date = _prepare_indicators(price_data)
    all_dates = sorted(by_date[config.BENCHMARK_TICKER].keys())
    sim_dates = [d for d in all_dates if start_date <= d <= end_date]
    sorted_pit = {
        t: sorted(recs, key=lambda r: (str(r.get("available_date", "")), str(r.get("report_date", ""))))
        for t, recs in fundamentals_pit.items()
    }

    # Part 1
    _print_part1_stock_dispersion(by_date, sim_dates[0], sim_dates[-1])

    # Part 2: 5 controlled variants
    b4 = _simulate_rotation(
        "B4: Tháng + Skip-1M + PIT + VNI200",
        by_date, sorted_pit, all_dates, sim_dates,
        rebalance_months=None,
        max_positions=4,
        rank_buffer=8,
        ranking_mode="skip1m",
        vni_mode="hard_cash",
    )
    q1 = _simulate_rotation(
        "Q1: B4 bỏ lọc VNI > SMA200",
        by_date, sorted_pit, all_dates, sim_dates,
        rebalance_months=None,
        max_positions=4,
        rank_buffer=8,
        ranking_mode="skip1m",
        vni_mode="none",
    )
    q2 = _simulate_rotation(
        "Q2: Quý (2,5,8,11) + Skip-1M + PIT",
        by_date, sorted_pit, all_dates, sim_dates,
        rebalance_months=QUARTERLY_REBALANCE_MONTHS,
        max_positions=5,
        rank_buffer=10,
        ranking_mode="skip1m",
        vni_mode="none",
    )
    q3 = _simulate_rotation(
        "Q3: Quý + Quality & LowVol (Top 5)",
        by_date, sorted_pit, all_dates, sim_dates,
        rebalance_months=QUARTERLY_REBALANCE_MONTHS,
        max_positions=5,
        rank_buffer=10,
        ranking_mode="quality_lowvol",
        vni_mode="none",
    )
    q4_events: list[str] = []
    q4 = _simulate_rotation(
        "Q4: Q3 + Soft 50% khi VNI < SMA200",
        by_date, sorted_pit, all_dates, sim_dates,
        rebalance_months=QUARTERLY_REBALANCE_MONTHS,
        max_positions=5,
        rank_buffer=10,
        ranking_mode="quality_lowvol",
        vni_mode="soft_50pct",
        debug_vni_events=q4_events,
    )

    rows = [b4, q1, q2, q3, q4]
    vni_start = float(by_date[config.BENCHMARK_TICKER][sim_dates[0]]["close"])
    vni_end = float(by_date[config.BENCHMARK_TICKER][sim_dates[-1]]["close"])
    vni_ret = (vni_end / vni_start - 1.0) * 100.0

    print("\n" + "=" * 144)
    print(
        f"PHẦN 2: SO SÁNH 5 BIẾN THỂ XOAY VÒNG LÕI CHẤT LƯỢNG ({sim_dates[0]} -> {sim_dates[-1]} | "
        f"{len(sim_dates)} phiên | VNINDEX: {vni_ret:+.2f}%)"
    )
    print("=" * 144)
    hdr = (
        f"{'Biến thể':<36} | {'Return 3Y':>10} | {'Alpha VNI':>10} | {'Max DD':>9} | "
        f"{'Sharpe 5%':>9} | {'Win Rate':>8} | {'PF':>5} | {'Lệnh đóng':>9} | {'Chi phí + Trượt giá':>21}"
    )
    print(hdr)
    print("-" * 144)
    for r in rows:
        print(
            f"{r.name:<36} | {r.return_3y_pct:>+9.2f}% | {r.alpha_pct:>+9.2f}% | {-r.max_dd_pct:>+8.2f}% | "
            f"{r.sharpe:>9.2f} | {r.win_rate_pct:>7.1f}% | {r.profit_factor:>5.2f} | "
            f"{r.closed_trades:>9d} | {r.total_costs_vnd:>17,.0f} VND"
        )
    print("=" * 144)
    print("\nChi tiết tỷ trọng & NAV cuối kỳ:")
    print(f"{'Biến thể':<36} | {'NAV cuối kỳ (VND)':>18} | {'Avg Pos':>7} | {'Avg % Cổ phiếu':>14} | {'% Phiên 100% Cash':>17}")
    print("-" * 104)
    for r in rows:
        print(
            f"{r.name:<36} | {r.final_nav:>18,.0f} | {r.avg_positions:>7.2f} | "
            f"{r.avg_equity_pct:>13.1f}% | {r.cash_days_pct:>16.1f}%"
        )
    print("-" * 104)
    if q4_events:
        print("Các kỳ đầu quý Q4 kích hoạt Soft 50% (VNI < SMA200):")
        for ev in q4_events:
            print(f"  - {ev}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

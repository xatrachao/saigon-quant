"""v4.1 Final Q1 Core Backtester: Skip-1M Monthly Momentum, PIT_45D, T+1 Open, slippage, HOSE limits & T+2.5."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

import config
from src.market_regime import (
    classify_regime_from_row,
    compute_market_breadth,
    enrich_vnindex_indicators,
)
from src.quant_engine import (
    check_daily_protection_sell,
    compute_indicators,
    evaluate_rebalance_sells,
    get_month_session_number,
    is_t25_eligible,
    is_t25_fill_eligible,
    rank_momentum_universe,
    select_rotation_buy_candidates,
)

SURVIVORSHIP_NOTE = (
    "Lưu ý Survivorship Bias (quant-backtest-guard #11): Watchlist gồm 25 mã đầu ngành HOSE "
    "cố định hiện hành, chưa bao gồm mã hủy niêm yết lịch sử."
)


@dataclass
class BacktestResult:
    """Comprehensive performance metrics and trade/NAV logs for a v4.1 Final backtest window."""

    start_date: str
    end_date: str
    trading_days: int
    initial_capital: float
    final_nav: float
    total_return_pct: float
    vnindex_return_pct: float
    alpha_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown_pct: float
    vnindex_max_drawdown_pct: float
    profit_factor: float
    win_rate_pct: float
    payoff_ratio: float
    closed_trades: int
    total_fees_vnd: float
    total_taxes_vnd: float
    total_slippage_vnd: float
    total_costs_vnd: float
    kill_switch_triggers: int  # Informational drawdown warnings (>= 20% DD) in v4.1 Final
    pit_mode: str
    pit_note: str
    drawdown_warnings: int = 0
    drawdown_warning_dates: list[str] = field(default_factory=list)
    gap_up_rejections: int = 0
    rebalance_months: int = 0
    catastrophe_exits: int = 0
    nav_curve: list[dict[str, Any]] = field(default_factory=list)
    trades: list[dict[str, Any]] = field(default_factory=list)


def _is_flat_price(opn: float, high: float, low: float) -> bool:
    return (
        math.isclose(opn, high, rel_tol=1e-6, abs_tol=1e-3)
        and math.isclose(opn, low, rel_tol=1e-6, abs_tol=1e-3)
    )


def check_pit_fundamental_coverage(
    fundamentals_pit: dict[str, list[dict[str, Any]]] | None,
    start_date: str,
    watchlist: list[str] | None = None,
) -> tuple[bool, str]:
    """Verify historical PIT BCTC covers start_date; otherwise fall back cleanly with zero look-ahead."""
    if not fundamentals_pit:
        return (
            False,
            "Không có dữ liệu lịch sử BCTC (Point-in-Time) -> chạy chế độ Skip-1M Momentum + Thanh khoản để tránh Look-ahead Bias. "
            + SURVIVORSHIP_NOTE,
        )
    target = watchlist if watchlist is not None else config.WATCHLIST
    covered = 0
    for ticker in target:
        recs = fundamentals_pit.get(ticker) or []
        if any(str(r.get("available_date", "9999-12-31")) <= start_date for r in recs):
            covered += 1
    if covered < max(5, len(target) // 2):
        return (
            False,
            f"Dữ liệu lịch sử BCTC PIT chỉ phủ {covered}/{len(target)} mã tại {start_date} "
            "-> chạy trên Skip-1M Momentum + Thanh khoản (không Look-ahead Bias). "
            + SURVIVORSHIP_NOTE,
        )
    return (
        True,
        f"Áp dụng bộ lọc Chất lượng PIT (độ trễ {config.PIT_REPORTING_LAG_DAYS} ngày, phủ {covered}/{len(target)} mã tại {start_date}). "
        + SURVIVORSHIP_NOTE,
    )


def _lookup_pit_snapshot(
    records: list[dict[str, Any]], as_of_date: str
) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    for rec in records:
        if str(rec.get("available_date", "9999-12-31")) <= as_of_date:
            best = rec
        else:
            break
    return best


def compute_curve_metrics(
    nav_values: list[float],
    vni_values: list[float],
    closed_sell_trades: list[dict[str, Any]],
) -> dict[str, float]:
    """Compute Sharpe, Sortino, Calmar, MaxDD, Profit Factor, Win Rate, Payoff (Rf=5%/yr, 250d/yr)."""
    if len(nav_values) < 2:
        return {
            "total_return_pct": 0.0,
            "vnindex_return_pct": 0.0,
            "alpha_pct": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "calmar_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "vnindex_max_drawdown_pct": 0.0,
            "profit_factor": 0.0,
            "win_rate_pct": 0.0,
            "payoff_ratio": 0.0,
        }

    nav_arr = np.array(nav_values, dtype=float)
    vni_arr = np.array(vni_values, dtype=float)

    total_ret = (nav_arr[-1] / nav_arr[0] - 1.0) * 100.0 if nav_arr[0] > 0 else 0.0
    vni_ret = (vni_arr[-1] / vni_arr[0] - 1.0) * 100.0 if vni_arr[0] > 0 else 0.0
    alpha = total_ret - vni_ret

    nav_peaks = np.maximum.accumulate(nav_arr)
    nav_dds = np.where(nav_peaks > 0, (nav_peaks - nav_arr) / nav_peaks, 0.0)
    max_dd = float(np.max(nav_dds) * 100.0)

    vni_peaks = np.maximum.accumulate(vni_arr)
    vni_dds = np.where(vni_peaks > 0, (vni_peaks - vni_arr) / vni_peaks, 0.0)
    vni_max_dd = float(np.max(vni_dds) * 100.0)

    daily_rets = np.diff(nav_arr) / np.where(nav_arr[:-1] > 0, nav_arr[:-1], 1.0)
    rf_daily = config.RISK_FREE_RATE_ANNUAL / config.TRADING_DAYS_PER_YEAR
    excess = daily_rets - rf_daily
    std = float(np.std(daily_rets, ddof=1)) if len(daily_rets) > 1 else 0.0
    sharpe = (
        float(np.mean(excess) / std * math.sqrt(config.TRADING_DAYS_PER_YEAR))
        if std > 1e-12
        else 0.0
    )

    downside = np.minimum(excess, 0.0)
    down_dev = float(np.sqrt(np.mean(downside ** 2)))
    if std <= 1e-12:
        sortino = 0.0
    elif down_dev > 1e-12:
        sortino = float(np.mean(excess) / down_dev * math.sqrt(config.TRADING_DAYS_PER_YEAR))
    else:
        sortino = 3.0 if float(np.mean(excess)) > 0 else 0.0

    ann_ret = (
        (nav_arr[-1] / nav_arr[0]) ** (config.TRADING_DAYS_PER_YEAR / max(1, len(nav_arr) - 1)) - 1.0
    ) * 100.0
    calmar = ann_ret / max_dd if max_dd > 1e-6 else (ann_ret if ann_ret > 0 else 0.0)

    pnls = [float(t.get("realized_pnl_vnd") or 0.0) for t in closed_sell_trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))

    if gross_loss > 0:
        profit_factor = gross_win / gross_loss
    elif gross_win > 0:
        profit_factor = 9.99
    else:
        profit_factor = 0.0

    win_rate = (len(wins) / len(pnls) * 100.0) if pnls else 0.0
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = abs(float(np.mean(losses))) if losses else 0.0
    if avg_loss > 0:
        payoff = avg_win / avg_loss
    elif avg_win > 0:
        payoff = 9.99
    else:
        payoff = 0.0

    return {
        "total_return_pct": round(total_ret, 2),
        "vnindex_return_pct": round(vni_ret, 2),
        "alpha_pct": round(alpha, 2),
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "calmar_ratio": round(calmar, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "vnindex_max_drawdown_pct": round(vni_max_dd, 2),
        "profit_factor": round(profit_factor, 2),
        "win_rate_pct": round(win_rate, 2),
        "payoff_ratio": round(payoff, 2),
    }


def precompute_indicator_maps(
    price_data: dict[str, pd.DataFrame],
) -> tuple[dict[str, dict[str, pd.Series]], dict[str, tuple[np.ndarray, dict[str, int]]]]:
    """Precompute strictly causal v4.1 indicators + O(1) causal close history for dynamic skip/lookback."""
    by_date: dict[str, dict[str, pd.Series]] = {}
    close_history: dict[str, tuple[np.ndarray, dict[str, int]]] = {}

    for ticker, raw_df in price_data.items():
        if raw_df is None or raw_df.empty:
            continue
        if ticker == config.BENCHMARK_TICKER:
            enriched = enrich_vnindex_indicators(raw_df)
        else:
            enriched = compute_indicators(raw_df)
        enriched["prev_close"] = enriched["close"].shift(1)
        dates_list = enriched["date"].astype(str).tolist()
        closes_arr = enriched["close"].astype(float).to_numpy()
        by_date[ticker] = {dates_list[i]: enriched.iloc[i] for i in range(len(enriched))}
        close_history[ticker] = (closes_arr, {dates_list[i]: i for i in range(len(dates_list))})
    return by_date, close_history


def _compute_causal_skip_mom_map(
    close_history: dict[str, tuple[np.ndarray, dict[str, int]]],
    trade_date: str,
    skip_days: int,
    lookback_days: int,
) -> dict[str, float | None]:
    """Strictly causal O(1) lookup: Close[T - skip_days] / Close[T - skip_days - lookback_days] - 1."""
    out: dict[str, float | None] = {}
    req_span = skip_days + lookback_days
    for ticker in config.WATCHLIST:
        hist = close_history.get(ticker)
        if hist is None:
            continue
        arr, pos_map = hist
        idx = pos_map.get(trade_date)
        if idx is None or idx < req_span:
            out[ticker] = None
            continue
        base = float(arr[idx - req_span])
        if base <= 0.0:
            out[ticker] = None
            continue
        out[ticker] = round(float(arr[idx - skip_days]) / base - 1.0, 6)
    return out


def run_backtest(
    price_data: dict[str, pd.DataFrame],
    fundamentals_pit: dict[str, list[dict[str, Any]]] | None,
    params: dict[str, Any],
    start_date: str | None = None,
    end_date: str | None = None,
    initial_capital: float = config.INITIAL_CAPITAL,
    use_fundamentals: bool = True,
    precomputed_by_date: dict[str, dict[str, pd.Series]] | None = None,
    precomputed_close_history: dict[str, tuple[np.ndarray, dict[str, int]]] | None = None,
) -> BacktestResult:
    """Run strict T+1 Open v4.1 Final (Q1 Skip-1M Monthly Momentum) backtest with zero look-ahead."""
    validated_params = config.validate_strategy_params(params)

    if precomputed_by_date is not None and precomputed_close_history is not None:
        by_date = precomputed_by_date
        close_history = precomputed_close_history
    else:
        by_date, close_history = precompute_indicator_maps(price_data)

    vni_map = by_date.get(config.BENCHMARK_TICKER, {})
    all_trading_dates = sorted(vni_map.keys())
    if not all_trading_dates:
        return BacktestResult(
            start_date=start_date or "",
            end_date=end_date or "",
            trading_days=0,
            initial_capital=initial_capital,
            final_nav=initial_capital,
            total_return_pct=0.0,
            vnindex_return_pct=0.0,
            alpha_pct=0.0,
            sharpe_ratio=0.0,
            sortino_ratio=0.0,
            calmar_ratio=0.0,
            max_drawdown_pct=0.0,
            vnindex_max_drawdown_pct=0.0,
            profit_factor=0.0,
            win_rate_pct=0.0,
            payoff_ratio=0.0,
            closed_trades=0,
            total_fees_vnd=0.0,
            total_taxes_vnd=0.0,
            total_slippage_vnd=0.0,
            total_costs_vnd=0.0,
            kill_switch_triggers=0,
            pit_mode="NO_DATA",
            pit_note="Không có dữ liệu VNINDEX để backtest.",
        )

    sim_dates = [
        d for d in all_trading_dates
        if (start_date is None or d >= start_date) and (end_date is None or d <= end_date)
    ]
    if not sim_dates:
        sim_dates = all_trading_dates[-min(250, len(all_trading_dates)):]

    actual_start = sim_dates[0]
    actual_end = sim_dates[-1]

    sorted_pit: dict[str, list[dict[str, Any]]] | None = None
    if fundamentals_pit:
        sorted_pit = {
            t: sorted(
                recs,
                key=lambda r: (str(r.get("available_date", "")), str(r.get("report_date", ""))),
            )
            for t, recs in fundamentals_pit.items()
        }

    if use_fundamentals:
        fund_ok, pit_note = check_pit_fundamental_coverage(
            sorted_pit, actual_start, config.WATCHLIST
        )
        pit_mode = "PIT_45D" if fund_ok else "MOMENTUM_ONLY"
        effective_use_fund = fund_ok
    else:
        effective_use_fund = False
        pit_mode = "MOMENTUM_ONLY"
        pit_note = "Chế độ Skip-1M Momentum + Thanh khoản. " + SURVIVORSHIP_NOTE

    cash = float(initial_capital)
    peak_nav = float(initial_capital)
    drawdown_warning_active = False
    drawdown_warnings = 0
    drawdown_warning_dates: list[str] = []
    gap_up_rejections = 0
    rebalance_months = 0
    catastrophe_exits = 0
    initial_deployed = False

    total_fees = 0.0
    total_taxes = 0.0
    total_slippage = 0.0
    positions: dict[str, dict[str, Any]] = {}
    pending_orders: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    nav_curve: list[dict[str, Any]] = []
    vni_base = float(vni_map[actual_start]["close"])
    date_idx_map = {d: i for i, d in enumerate(all_trading_dates)}

    skip_days = int(validated_params["skip_days"])
    lookback_days = int(validated_params["lookback_days"])
    cat_stop = float(validated_params["catastrophe_stop_pct"])

    first_idx = date_idx_map[actual_start]
    prev_regime_name = (
        classify_regime_from_row(vni_map[all_trading_dates[first_idx - 1]]).regime
        if first_idx > 0
        else "UPTREND"
    )

    for trade_date in sim_dates:
        # 1. Fill pending orders strictly created before trade_date using Day T Open
        next_pending: list[dict[str, Any]] = []
        sells = [o for o in pending_orders if o["side"] == "SELL" and o["created_date"] < trade_date]
        buys = [o for o in pending_orders if o["side"] == "BUY" and o["created_date"] < trade_date]
        next_pending.extend([o for o in pending_orders if o["created_date"] >= trade_date])

        for order in sells:
            ticker = order["ticker"]
            pos = positions.get(ticker)
            if pos is None:
                continue
            if not is_t25_fill_eligible(pos["entry_date"], trade_date, all_trading_dates):
                next_pending.append(order)
                continue
            row = by_date.get(ticker, {}).get(trade_date)
            if row is None:
                next_pending.append(order)
                continue
            opn = float(row["open"])
            hi = float(row["high"])
            lo = float(row["low"])
            vol = float(row["volume"])
            prev_c = float(row["prev_close"]) if pd.notna(row["prev_close"]) else opn

            if vol <= 0:
                order["defer_count"] = int(order.get("defer_count", 0)) + 1
                next_pending.append(order)
                continue
            if opn <= prev_c * config.HOSE_FLOOR_LOCK_RATIO and _is_flat_price(opn, hi, lo):
                order["defer_count"] = int(order.get("defer_count", 0)) + 1
                next_pending.append(order)
                continue

            fill_price = max(opn * (1.0 - config.SLIPPAGE), prev_c * config.HOSE_MIN_FILL_RATIO)
            qty = int(pos["quantity"])
            gross = qty * fill_price
            fee = gross * config.SELL_FEE_RATE
            tax = gross * config.SELL_TAX_RATE
            slip = max(0.0, qty * (opn - fill_price))
            net_proceeds = gross - fee - tax

            cash += net_proceeds
            total_fees += fee
            total_taxes += tax
            total_slippage += slip

            cost_basis = qty * float(pos["entry_price"]) + float(pos.get("entry_fees", 0.0))
            realized_pnl = net_proceeds - cost_basis
            realized_pnl_pct = (realized_pnl / cost_basis * 100.0) if cost_basis > 0 else 0.0
            holding_days = max(
                0,
                date_idx_map[trade_date] - date_idx_map.get(pos["entry_date"], date_idx_map[trade_date]),
            )

            trades.append(
                {
                    "date": trade_date,
                    "entry_date": pos["entry_date"],
                    "exit_date": trade_date,
                    "ticker": ticker,
                    "sector": pos["sector"],
                    "side": "SELL",
                    "quantity": qty,
                    "order_open_price": round(opn, 2),
                    "fill_price": round(fill_price, 2),
                    "gross_value": round(gross, 2),
                    "fee_vnd": round(fee, 2),
                    "tax_vnd": round(tax, 2),
                    "slippage_vnd": round(slip, 2),
                    "net_cash_flow": round(net_proceeds, 2),
                    "entry_price": round(float(pos["entry_price"]), 2),
                    "realized_pnl_vnd": round(realized_pnl, 2),
                    "realized_pnl_pct": round(realized_pnl_pct, 2),
                    "holding_days": holding_days,
                    "reason": str(order["reason"]),
                    "regime": prev_regime_name,
                    "mom_score": pos.get("mom_score"),
                    "gap_pct_at_open": pos.get("gap_pct_at_open"),
                }
            )
            del positions[ticker]

        for order in buys:
            ticker = order["ticker"]
            if ticker in positions:
                continue
            same_sector = sum(1 for p in positions.values() if p["sector"] == order["sector"])
            if same_sector >= config.SECTOR_CAP:
                continue
            row = by_date.get(ticker, {}).get(trade_date)
            if row is None:
                continue
            opn = float(row["open"])
            hi = float(row["high"])
            lo = float(row["low"])
            vol = float(row["volume"])
            prev_c = float(row["prev_close"]) if pd.notna(row["prev_close"]) else opn

            if vol <= 0:
                continue
            if opn >= prev_c * config.HOSE_CEILING_LOCK_RATIO and _is_flat_price(opn, hi, lo):
                continue
            if prev_c > 0 and opn > prev_c * config.MAX_BUY_OPEN_GAP_RATIO:
                gap_up_rejections += 1
                continue

            fill_price = min(opn * (1.0 + config.SLIPPAGE), prev_c * config.HOSE_MAX_FILL_RATIO)
            qty = int(order["quantity"])
            unit_cost = fill_price * (1.0 + config.BUY_FEE_RATE) * config.LOT_SIZE
            max_lots_cash = int(math.floor(cash / unit_cost)) * config.LOT_SIZE
            if qty > max_lots_cash:
                qty = max_lots_cash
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
            total_slippage += slip

            gap_pct = round(((opn / prev_c) - 1.0) * 100.0, 2) if prev_c > 0 else 0.0
            positions[ticker] = {
                "ticker": ticker,
                "sector": order["sector"],
                "quantity": qty,
                "entry_price": fill_price,
                "entry_date": trade_date,
                "stop_loss_pct": float(order.get("stop_loss_pct") or cat_stop),
                "peak_price": fill_price,
                "last_known_close": float(row["close"]),
                "entry_fees": fee,
                "entry_slippage": slip,
                "mom_score": order.get("mom_score"),
                "gap_pct_at_open": gap_pct,
            }
            trades.append(
                {
                    "date": trade_date,
                    "ticker": ticker,
                    "sector": order["sector"],
                    "side": "BUY",
                    "quantity": qty,
                    "order_open_price": round(opn, 2),
                    "fill_price": round(fill_price, 2),
                    "gross_value": round(gross, 2),
                    "fee_vnd": round(fee, 2),
                    "tax_vnd": 0.0,
                    "slippage_vnd": round(slip, 2),
                    "net_cash_flow": round(-total_cost, 2),
                    "entry_price": round(fill_price, 2),
                    "realized_pnl_vnd": None,
                    "realized_pnl_pct": None,
                    "holding_days": 0,
                    "reason": str(order["reason"]),
                    "regime": prev_regime_name,
                    "mom_score": order.get("mom_score"),
                    "gap_pct_at_open": gap_pct,
                }
            )

        pending_orders = next_pending

        # 2. End-of-day Close: informational market context (VNINDEX vs SMA200 + Breadth) & MTM
        latest_ind = {
            t: by_date[t][trade_date]
            for t in config.WATCHLIST
            if t in by_date and trade_date in by_date[t]
        }
        vni_row = vni_map[trade_date]
        b_above, b_total, _ = compute_market_breadth(latest_ind)
        regime = classify_regime_from_row(vni_row, b_above, b_total)

        equity_val = 0.0
        for ticker, pos in positions.items():
            row = latest_ind.get(ticker)
            if row is not None:
                c = float(row["close"])
                pos["last_known_close"] = c
                if c > pos["peak_price"]:
                    pos["peak_price"] = c
            equity_val += int(pos["quantity"]) * float(pos["last_known_close"])

        nav = cash + equity_val
        if nav > peak_nav:
            peak_nav = nav
        dd_pct = ((peak_nav - nav) / peak_nav * 100.0) if peak_nav > 0 else 0.0

        # Informational Drawdown Warning (>= 20% DD) — does NOT lock buying
        if dd_pct >= config.DRAWDOWN_WARNING_DD * 100.0:
            if not drawdown_warning_active:
                drawdown_warning_active = True
                drawdown_warnings += 1
                drawdown_warning_dates.append(trade_date)
        elif dd_pct < config.DRAWDOWN_WARNING_RESET_DD * 100.0:
            drawdown_warning_active = False

        # 3. Mid-month Black-Swan Protection ONLY: Wide Catastrophe Stop (default 20%, T+2.5 locked)
        pending_sell_tickers = {o["ticker"] for o in pending_orders if o["side"] == "SELL"}
        for ticker, pos in positions.items():
            if ticker in pending_sell_tickers:
                continue
            if not is_t25_eligible(pos["entry_date"], trade_date, all_trading_dates):
                continue
            row = latest_ind.get(ticker)
            if row is None:
                continue
            sell_ok, sell_reason = check_daily_protection_sell(
                position=pos,
                latest_row=row,
                params=validated_params,
                ai_risk=None,
            )
            if sell_ok:
                catastrophe_exits += 1
                pending_orders.append(
                    {
                        "created_date": trade_date,
                        "ticker": ticker,
                        "sector": pos["sector"],
                        "side": "SELL",
                        "quantity": int(pos["quantity"]),
                        "est_price": float(row["close"]),
                        "reason": sell_reason,
                        "defer_count": 0,
                    }
                )
                pending_sell_tickers.add(ticker)

        # 4. Q1 Monthly 2-Beat Rotation (+ Initial Deployment on Day 0)
        session_of_month = get_month_session_number(trade_date, all_trading_dates)
        is_rebalance_day = session_of_month == 1
        in_rebalance_window = 1 <= session_of_month <= config.REBALANCE_WINDOW_SESSIONS
        do_initial_deploy = (not initial_deployed) and len(positions) == 0

        if is_rebalance_day or in_rebalance_window or do_initial_deploy:
            fund_map = {
                t: (
                    _lookup_pit_snapshot(sorted_pit.get(t, []), trade_date)
                    if (effective_use_fund and sorted_pit)
                    else None
                )
                for t in config.WATCHLIST
            }
            mom_overrides = _compute_causal_skip_mom_map(
                close_history, trade_date, skip_days, lookback_days
            )
            ranked_list, ranked_by_ticker, _ = rank_momentum_universe(
                latest_indicators=latest_ind,
                fundamentals_map=fund_map,
                params=validated_params,
                use_fundamentals=effective_use_fund,
                mom_overrides=mom_overrides,
            )
            for ticker, pos in positions.items():
                if ticker in ranked_by_ticker:
                    pos["mom_score"] = ranked_by_ticker[ticker]["mom_score"]

            # Beat 1 (Day 1 of month): Rotation SELLs honoring Rank Buffer Top 8 + Close > SMA200 + PIT_45D
            if is_rebalance_day:
                rebalance_months += 1
                rot_sells = evaluate_rebalance_sells(
                    open_positions=list(positions.values()),
                    ranked_by_ticker=ranked_by_ticker,
                    pending_sell_tickers=pending_sell_tickers,
                    trade_date=trade_date,
                    trading_dates=all_trading_dates,
                    params=validated_params,
                )
                for item in rot_sells:
                    t = item["ticker"]
                    pos = item["position"]
                    est_p = float(latest_ind[t]["close"]) if t in latest_ind else float(pos["last_known_close"])
                    pending_orders.append(
                        {
                            "created_date": trade_date,
                            "ticker": t,
                            "sector": pos["sector"],
                            "side": "SELL",
                            "quantity": int(pos["quantity"]),
                            "est_price": est_p,
                            "reason": item["reason"],
                            "defer_count": 0,
                        }
                    )
                    pending_sell_tickers.add(t)

            # Beat 1 & Beat 2 (sessions 1..3 of month) + Initial Deployment: fill empty slots (0% margin)
            pending_buys = [o for o in pending_orders if o["side"] == "BUY"]
            selected_buys, _ = select_rotation_buy_candidates(
                ranked_list=ranked_list,
                open_positions=list(positions.values()),
                pending_buy_orders=pending_buys,
                nav=nav,
                available_cash=cash,
                params=validated_params,
            )
            for cand in selected_buys:
                pending_orders.append(
                    {
                        "created_date": trade_date,
                        "ticker": cand["ticker"],
                        "sector": cand["sector"],
                        "side": "BUY",
                        "quantity": int(cand["quantity"]),
                        "est_price": float(cand["est_price"]),
                        "stop_loss_pct": float(cand["stop_loss_pct"]),
                        "reason": cand["reason"],
                        "mom_score": float(cand["mom_score"]),
                        "defer_count": 0,
                    }
                )
            if selected_buys:
                initial_deployed = True

        vni_c = float(vni_row["close"])
        bot_ret = (nav / initial_capital - 1.0) * 100.0 if initial_capital > 0 else 0.0
        vni_ret = (vni_c / vni_base - 1.0) * 100.0 if vni_base > 0 else 0.0
        nav_curve.append(
            {
                "date": trade_date,
                "nav": round(nav, 2),
                "cash": round(cash, 2),
                "equity_value": round(equity_val, 2),
                "vnindex_close": round(vni_c, 2),
                "bot_return_pct": round(bot_ret, 2),
                "vnindex_return_pct": round(vni_ret, 2),
                "alpha_pct": round(bot_ret - vni_ret, 2),
                "regime": regime.regime,
                "drawdown_pct": round(dd_pct, 2),
                "open_positions": len(positions),
            }
        )
        prev_regime_name = regime.regime

    closed_sells = [t for t in trades if t["side"] == "SELL"]
    metrics = compute_curve_metrics(
        [r["nav"] for r in nav_curve],
        [r["vnindex_close"] for r in nav_curve],
        closed_sells,
    )
    final_nav = nav_curve[-1]["nav"] if nav_curve else initial_capital

    return BacktestResult(
        start_date=actual_start,
        end_date=actual_end,
        trading_days=len(nav_curve),
        initial_capital=initial_capital,
        final_nav=final_nav,
        total_return_pct=metrics["total_return_pct"],
        vnindex_return_pct=metrics["vnindex_return_pct"],
        alpha_pct=metrics["alpha_pct"],
        sharpe_ratio=metrics["sharpe_ratio"],
        sortino_ratio=metrics["sortino_ratio"],
        calmar_ratio=metrics["calmar_ratio"],
        max_drawdown_pct=metrics["max_drawdown_pct"],
        vnindex_max_drawdown_pct=metrics["vnindex_max_drawdown_pct"],
        profit_factor=metrics["profit_factor"],
        win_rate_pct=metrics["win_rate_pct"],
        payoff_ratio=metrics["payoff_ratio"],
        closed_trades=len(closed_sells),
        total_fees_vnd=round(total_fees, 2),
        total_taxes_vnd=round(total_taxes, 2),
        total_slippage_vnd=round(total_slippage, 2),
        total_costs_vnd=round(total_fees + total_taxes + total_slippage, 2),
        kill_switch_triggers=0,
        pit_mode=pit_mode,
        pit_note=pit_note,
        drawdown_warnings=drawdown_warnings,
        drawdown_warning_dates=drawdown_warning_dates,
        gap_up_rejections=gap_up_rejections,
        rebalance_months=rebalance_months,
        catastrophe_exits=catastrophe_exits,
        nav_curve=nav_curve,
        trades=trades,
    )

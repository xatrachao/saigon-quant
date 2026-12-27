"""v4.1 Final Q1 Core Engine: Skip-1M Monthly Momentum, PIT_45D Quality, SMA200 trend, & Black-Swan protection."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

import config


def compute_indicators(
    df: pd.DataFrame,
    skip_days: int = int(config.DEFAULT_STRATEGY_PARAMS["skip_days"]),
    lookback_days: int = int(config.DEFAULT_STRATEGY_PARAMS["lookback_days"]),
) -> pd.DataFrame:
    """Compute strictly causal v4.1 indicators: SMA50, SMA200, 20D Value, and Skip-1M mom_score."""
    if df is None or df.empty:
        return pd.DataFrame(
            columns=[
                "date", "open", "high", "low", "close", "volume",
                "sma50", "sma200", "value_20d", "mom_score",
            ]
        )

    out = df.sort_values("date").reset_index(drop=True).copy()
    close = out["close"].astype(float)
    vol = out["volume"].astype(float)
    s_days = int(skip_days)
    lb_days = int(lookback_days)

    out["sma50"] = close.rolling(50, min_periods=50).mean()
    out["sma200"] = close.rolling(200, min_periods=200).mean()
    out["value_20d"] = (close * vol).rolling(20, min_periods=20).mean()
    # Strictly causal Skip-1M momentum: Close[T - skip_days] / Close[T - skip_days - lookback_days] - 1
    out["mom_score"] = (close.shift(s_days) / close.shift(s_days + lb_days)) - 1.0
    return out


def compute_skip_momentum(
    close_t_minus_skip: float | None,
    close_t_minus_skip_lookback: float | None,
) -> float | None:
    """Compute Skip-1M momentum from strictly causal historical closes."""
    if (
        close_t_minus_skip is None
        or close_t_minus_skip_lookback is None
        or pd.isna(close_t_minus_skip)
        or pd.isna(close_t_minus_skip_lookback)
    ):
        return None
    base = float(close_t_minus_skip_lookback)
    if base <= 0.0:
        return None
    return round(float(close_t_minus_skip) / base - 1.0, 6)


def check_quality_filter(
    ticker: str,
    sector: str,
    avg_value_20d: float,
    fundamentals: dict[str, Any] | None,
) -> tuple[bool, list[str]]:
    """v4.1 Minimum Quality Filter (45-day PIT; no P/E <= 20 ceiling).

    - 20D avg trading value >= 30B VND
    - ROE (TTM) >= 10% and P/E > 0
    - Non-Banking: 0 <= Debt/Equity <= 1.5
    - Banking: ROA >= 1.0%
    """
    reasons: list[str] = []

    if pd.isna(avg_value_20d) or float(avg_value_20d) < config.MIN_AVG_TRADING_VALUE_20D:
        val_b = 0.0 if pd.isna(avg_value_20d) else float(avg_value_20d) / 1e9
        reasons.append(f"GTGD 20p ({val_b:.1f} tỷ) < 30 tỷ")

    if not fundamentals:
        reasons.append(f"Thiếu dữ liệu BCTC cho {ticker}")
        return False, reasons

    roe = fundamentals.get("roe")
    pe = fundamentals.get("pe")
    if roe is None or pd.isna(roe):
        reasons.append("Thiếu chỉ số ROE")
    elif float(roe) < config.MIN_ROE:
        reasons.append(f"ROE ({float(roe)*100:.1f}%) < 10%")

    if pe is None or pd.isna(pe):
        reasons.append("Thiếu chỉ số P/E")
    elif float(pe) <= 0.0:
        reasons.append(f"P/E ({float(pe):.2f}) <= 0")

    if sector == "Banking":
        roa = fundamentals.get("roa")
        if roa is None or pd.isna(roa):
            reasons.append("Thiếu chỉ số ROA (Banking)")
        elif float(roa) < config.MIN_BANK_ROA:
            reasons.append(f"ROA ({float(roa)*100:.2f}%) < 1.0%")
    else:
        de = fundamentals.get("debt_to_equity")
        if de is None or pd.isna(de):
            reasons.append("Thiếu chỉ số Debt/Equity")
        elif float(de) < 0.0 or float(de) > config.MAX_DEBT_TO_EQUITY:
            reasons.append(f"Debt/Equity ({float(de):.2f}) > 1.5")

    return len(reasons) == 0, reasons


def check_trend_and_momentum(row: pd.Series, mom_override: float | None = None) -> tuple[bool, str]:
    """Verify v4.1 stock-level trend and momentum: Close[T] > SMA200[T] and mom_score > 0."""
    close = row.get("close")
    sma200 = row.get("sma200")
    mom = mom_override if mom_override is not None else row.get("mom_score")

    if any(pd.isna(x) for x in (close, sma200, mom)):
        return False, "Thiếu dữ liệu xu hướng/động lượng (SMA200 / Skip-1M)"
    if float(close) <= float(sma200):
        return False, f"Close ({float(close):,.0f}) <= SMA200 ({float(sma200):,.0f})"
    if float(mom) <= 0.0:
        return False, f"Skip-1M Momentum âm ({float(mom)*100:.1f}% <= 0%)"
    return True, "OK"


def rank_momentum_universe(
    latest_indicators: dict[str, pd.Series],
    fundamentals_map: dict[str, dict[str, Any] | None],
    params: dict[str, Any],
    use_fundamentals: bool = True,
    watchlist: list[str] | None = None,
    mom_overrides: dict[str, float | None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[str]]:
    """Filter watchlist by PIT_45D Quality + Close > SMA200 + Skip-1M > 0, rank by mom_score DESC."""
    target = watchlist if watchlist is not None else config.WATCHLIST
    ranked: list[dict[str, Any]] = []
    notes: list[str] = []

    for ticker in target:
        row = latest_indicators.get(ticker)
        if row is None or row.empty:
            continue
        sector = config.SECTOR_MAP[ticker]
        avg_val = float(row["value_20d"]) if pd.notna(row.get("value_20d")) else 0.0

        if use_fundamentals:
            q_ok, q_reasons = check_quality_filter(
                ticker, sector, avg_val, fundamentals_map.get(ticker)
            )
            if not q_ok:
                notes.append(f"QUAL_FAIL {ticker}: {'; '.join(q_reasons)}")
                continue
        else:
            if avg_val < config.MIN_AVG_TRADING_VALUE_20D:
                notes.append(f"LIQ_FAIL {ticker}: GTGD 20p ({avg_val/1e9:.1f} tỷ) < 30 tỷ")
                continue

        mom_val = (
            mom_overrides[ticker]
            if (mom_overrides is not None and ticker in mom_overrides)
            else row.get("mom_score")
        )
        ok, reason = check_trend_and_momentum(row, mom_override=mom_val)
        if not ok:
            notes.append(f"TREND_MOM_FAIL {ticker}: {reason}")
            continue

        score = round(float(mom_val), 6)
        ranked.append(
            {
                "ticker": ticker,
                "sector": sector,
                "est_price": float(row["close"]),
                "sma200": float(row["sma200"]),
                "avg_value_20d": avg_val,
                "mom_score": score,
            }
        )

    ranked.sort(key=lambda c: (-c["mom_score"], -c["avg_value_20d"], c["ticker"]))
    by_ticker: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(ranked, start=1):
        item["rank"] = idx
        by_ticker[item["ticker"]] = item

    return ranked, by_ticker, notes


def get_month_session_number(trade_date: str, trading_dates: list[str]) -> int:
    """Return 1-based trading session number within trade_date's calendar month (holiday-safe)."""
    month_prefix = str(trade_date)[:7]
    count = sum(1 for d in trading_dates if str(d)[:7] == month_prefix and str(d) <= str(trade_date))
    return max(1, count)


def is_t25_eligible(
    entry_date: str,
    current_date: str,
    trading_dates: list[str],
) -> bool:
    """Vietnam T+2.5 signal guard: SELL signal allowed from end of D_fill + 2 onward."""
    if current_date <= entry_date:
        return False
    elapsed = sum(1 for d in trading_dates if entry_date < d <= current_date)
    return elapsed >= config.SETTLEMENT_TRADING_DAYS


def is_t25_fill_eligible(
    entry_date: str,
    fill_date: str,
    trading_dates: list[str],
) -> bool:
    """Vietnam T+2.5 fill guard: SELL morning fill allowed from morning of D_fill + 3 onward."""
    if fill_date <= entry_date:
        return False
    elapsed = sum(1 for d in trading_dates if entry_date < d <= fill_date)
    return elapsed >= config.SETTLEMENT_TRADING_DAYS + 1


def calculate_equal_weight_size(
    nav: float,
    available_cash: float,
    est_price: float,
    slots_to_fill: int = 1,
    target_weight: float = config.TARGET_WEIGHT,
) -> tuple[int, str]:
    """Compute lot-100 equal-weight position size (25% NAV, high-priced 1-lot <= 30% NAV)."""
    if est_price <= 0 or nav <= 0 or available_cash <= 0 or target_weight <= 0:
        return 0, "SKIP_INVALID_INPUT"

    even_cash_share = available_cash / max(1, int(slots_to_fill))
    target_value = min(target_weight * nav, even_cash_share, available_cash)

    unit_cost_per_lot = est_price * (1.0 + config.BUY_FEE_RATE) * config.LOT_SIZE
    qty = int(math.floor(target_value / unit_cost_per_lot) * config.LOT_SIZE)

    if qty >= config.LOT_SIZE:
        return qty, "OK"

    # High-priced stock single-lot override: <= 30% NAV and cash sufficient
    one_lot_value = config.LOT_SIZE * est_price
    one_lot_cash_cost = one_lot_value * (1.0 + config.BUY_FEE_RATE)
    if one_lot_cash_cost <= available_cash and one_lot_value <= config.SINGLE_LOT_MAX_WEIGHT * nav:
        return config.LOT_SIZE, "SINGLE_LOT_OVERRIDE"

    return 0, "SKIP_LOT_TOO_EXPENSIVE"


def check_daily_protection_sell(
    position: dict[str, Any],
    latest_row: pd.Series,
    params: dict[str, Any],
    ai_risk: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """v4.1 Final mid-month black-swan protection (caller enforces T+2.5).

    Triggers ONLY on:
    1. Wide Catastrophe Stop: Close <= entry_price * (1 - catastrophe_stop_pct) (default 20%)
    2. Gemini Daily Portfolio Risk Scan emergency RED_FLAG with risk_score >= 8
    (NO VNINDEX forced sells, NO short-term Trailing Stop.)
    """
    close = float(latest_row["close"])
    entry_price = float(position["entry_price"])
    cat_stop = float(params["catastrophe_stop_pct"])

    if close <= entry_price * (1.0 - cat_stop):
        dd_entry = (close / entry_price - 1.0) * 100.0
        return True, f"CATASTROPHE_STOP ({dd_entry:.2f}% <= -{cat_stop*100:.1f}%)"

    if ai_risk and ai_risk.get("status") == "RED_FLAG" and int(ai_risk.get("risk_score", 0)) >= 8:
        summary = str(ai_risk.get("summary_vi", "")).strip()[:80]
        return True, f"AI_RED_FLAG (score={ai_risk['risk_score']}/10: {summary})"

    return False, ""


def evaluate_rebalance_sells(
    open_positions: list[dict[str, Any]],
    ranked_by_ticker: dict[str, dict[str, Any]],
    pending_sell_tickers: set[str],
    trade_date: str,
    trading_dates: list[str],
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    """Beat-1 monthly rotation SELL check honoring Rank Buffer (default Top 8) & T+2.5."""
    rank_buffer = int(params["rank_buffer"])
    to_sell: list[dict[str, Any]] = []

    for pos in open_positions:
        ticker = pos["ticker"]
        if ticker in pending_sell_tickers:
            continue
        if not is_t25_eligible(pos["entry_date"], trade_date, trading_dates):
            continue

        rank_info = ranked_by_ticker.get(ticker)
        if rank_info is not None and int(rank_info["rank"]) <= rank_buffer:
            # Still passes PIT_45D + Close > SMA200 + Skip-1M > 0 AND inside Top rank_buffer -> HOLD!
            continue

        if rank_info is None:
            reason = "REBALANCE_SMA200_OR_QUALITY_FAIL"
        else:
            reason = f"REBALANCE_DROP_RANK (Rank #{rank_info['rank']} > Top {rank_buffer})"

        to_sell.append({"ticker": ticker, "position": pos, "reason": reason})

    return to_sell


def select_rotation_buy_candidates(
    ranked_list: list[dict[str, Any]],
    open_positions: list[dict[str, Any]],
    pending_buy_orders: list[dict[str, Any]],
    nav: float,
    available_cash: float,
    params: dict[str, Any],
    return_all_ranked: bool = False,
    max_positions: int = config.MAX_POSITIONS,
    target_weight: float = config.TARGET_WEIGHT,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Select top-ranked Q1 Skip-1M BUY candidates honoring Sector Cap <= 2 and zero margin."""
    notes: list[str] = []
    held_tickers = {p["ticker"] for p in open_positions}
    pending_tickers = {o["ticker"] for o in pending_buy_orders}
    slots_left = max(0, max_positions - (len(held_tickers) + len(pending_tickers)))
    if slots_left <= 0:
        notes.append(f"MAX_POSITIONS_REACHED ({max_positions}/{max_positions})")
        return [], notes

    reserved_cash = sum(
        float(o.get("quantity", 0)) * float(o.get("est_price", 0.0)) * (1.0 + config.BUY_FEE_RATE)
        for o in pending_buy_orders
    )
    remaining_cash = max(0.0, float(available_cash) - reserved_cash)

    sector_counts: dict[str, int] = {}
    for p in open_positions:
        sector_counts[p["sector"]] = sector_counts.get(p["sector"], 0) + 1
    for o in pending_buy_orders:
        sector_counts[o["sector"]] = sector_counts.get(o["sector"], 0) + 1

    skip_d = int(params["skip_days"])
    lb_d = int(params["lookback_days"])
    eligible: list[dict[str, Any]] = []
    for item in ranked_list:
        t = item["ticker"]
        if t in held_tickers or t in pending_tickers:
            continue
        sec = item["sector"]
        if sector_counts.get(sec, 0) >= config.SECTOR_CAP:
            notes.append(f"SKIP {t}: Chạm trần ngành {sec} ({config.SECTOR_CAP})")
            continue
        cand = dict(item)
        cand["reason"] = (
            f"Q1_TOP#{item['rank']} "
            f"(Skip{skip_d}d/{lb_d}d={item['mom_score']*100:+.1f}%)"
        )
        eligible.append(cand)

    if return_all_ranked:
        return eligible, notes

    selected: list[dict[str, Any]] = []
    cat_stop = float(params["catastrophe_stop_pct"])

    for cand in eligible:
        slots_remaining_now = slots_left - len(selected)
        if slots_remaining_now <= 0:
            break
        sec = cand["sector"]
        if sector_counts.get(sec, 0) >= config.SECTOR_CAP:
            notes.append(f"SKIP {cand['ticker']}: Chạm trần ngành {sec} ({config.SECTOR_CAP})")
            continue

        qty, size_status = calculate_equal_weight_size(
            nav=nav,
            available_cash=remaining_cash,
            est_price=cand["est_price"],
            slots_to_fill=slots_remaining_now,
            target_weight=target_weight,
        )
        if qty <= 0:
            notes.append(
                f"{size_status} {cand['ticker']}: giá {cand['est_price']:,.0f}, cash {remaining_cash:,.0f}"
            )
            continue

        remaining_cash -= qty * cand["est_price"] * (1.0 + config.BUY_FEE_RATE)
        sector_counts[sec] = sector_counts.get(sec, 0) + 1
        cand["quantity"] = qty
        cand["stop_loss_pct"] = cat_stop
        cand["size_status"] = size_status
        selected.append(cand)

    return selected, notes


def _format_radar_fund_summary(sector: str, fundamentals: dict[str, Any] | None) -> str:
    """Format concise PIT_45D fundamental metrics string for dashboard Radar table."""
    if not fundamentals:
        return "Thiếu BCTC"
    parts: list[str] = []
    roe = fundamentals.get("roe")
    pe = fundamentals.get("pe")
    if roe is not None and not pd.isna(roe):
        parts.append(f"ROE {float(roe)*100:.1f}%")
    if pe is not None and not pd.isna(pe):
        parts.append(f"P/E {float(pe):.1f}")
    if sector == "Banking":
        roa = fundamentals.get("roa")
        if roa is not None and not pd.isna(roa):
            parts.append(f"ROA {float(roa)*100:.2f}%")
    else:
        de = fundamentals.get("debt_to_equity")
        if de is not None and not pd.isna(de):
            parts.append(f"D/E {float(de):.2f}")
    return " · ".join(parts) if parts else "Thiếu chỉ số"


def build_watchlist_radar(
    price_data: dict[str, pd.DataFrame],
    fundamentals_map: dict[str, dict[str, Any] | None],
    params: dict[str, Any] | None = None,
    held_tickers: set[str] | None = None,
    as_of_date: str | None = None,
    watchlist: list[str] | None = None,
    use_fundamentals: bool = True,
) -> dict[str, Any]:
    """Build strictly causal read-only 25-stock Quant Radar snapshot (no side effects)."""
    target = watchlist if watchlist is not None else config.WATCHLIST
    held = held_tickers or set()
    cfg = params if params is not None else config.DEFAULT_STRATEGY_PARAMS
    skip_days = int(cfg.get("skip_days", config.DEFAULT_STRATEGY_PARAMS["skip_days"]))
    lookback_days = int(cfg.get("lookback_days", config.DEFAULT_STRATEGY_PARAMS["lookback_days"]))
    rank_buffer = int(cfg.get("rank_buffer", config.DEFAULT_STRATEGY_PARAMS["rank_buffer"]))

    raw_rows: list[dict[str, Any]] = []
    qualified_pool: list[dict[str, Any]] = []
    pit_pass_count = 0
    above_sma200_count = 0

    for ticker in target:
        sector = config.SECTOR_MAP.get(ticker, "Other")
        df = price_data.get(ticker)
        fund = fundamentals_map.get(ticker)
        fund_summary = _format_radar_fund_summary(sector, fund)

        if df is None or df.empty:
            raw_rows.append(
                {
                    "ticker": ticker,
                    "sector": sector,
                    "rank": None,
                    "close": None,
                    "sma50": None,
                    "sma200": None,
                    "dist_sma200_pct": None,
                    "value_20d": 0.0,
                    "mom_score": None,
                    "pit_ok": False,
                    "trend_ok": False,
                    "qualified": False,
                    "is_held": ticker in held,
                    "fund_summary": fund_summary,
                    "status_label": "ĐANG GIỮ (CHỜ XOAY)" if ticker in held else "THIẾU DỮ LIỆU",
                    "status_cls": "pill-warn" if ticker in held else "pill-fail",
                    "reason": "Thiếu dữ liệu giá",
                }
            )
            continue

        if as_of_date:
            df_cut = df[df["date"] <= as_of_date]
        else:
            df_cut = df
        if df_cut.empty:
            raw_rows.append(
                {
                    "ticker": ticker,
                    "sector": sector,
                    "rank": None,
                    "close": None,
                    "sma50": None,
                    "sma200": None,
                    "dist_sma200_pct": None,
                    "value_20d": 0.0,
                    "mom_score": None,
                    "pit_ok": False,
                    "trend_ok": False,
                    "qualified": False,
                    "is_held": ticker in held,
                    "fund_summary": fund_summary,
                    "status_label": "ĐANG GIỮ (CHỜ XOAY)" if ticker in held else "THIẾU DỮ LIỆU",
                    "status_cls": "pill-warn" if ticker in held else "pill-fail",
                    "reason": f"Không có dữ liệu <= {as_of_date}",
                }
            )
            continue

        ind = compute_indicators(df_cut, skip_days=skip_days, lookback_days=lookback_days)
        row = ind.iloc[-1]
        close = float(row["close"]) if pd.notna(row.get("close")) else None
        sma50 = float(row["sma50"]) if pd.notna(row.get("sma50")) else None
        sma200 = float(row["sma200"]) if pd.notna(row.get("sma200")) else None
        avg_val = float(row["value_20d"]) if pd.notna(row.get("value_20d")) else 0.0
        mom = float(row["mom_score"]) if pd.notna(row.get("mom_score")) else None
        dist_sma200 = (
            ((close / sma200) - 1.0) * 100.0
            if (close is not None and sma200 is not None and sma200 > 0)
            else None
        )
        if dist_sma200 is not None and dist_sma200 > 0.0:
            above_sma200_count += 1

        if use_fundamentals:
            pit_ok, pit_reasons = check_quality_filter(ticker, sector, avg_val, fund)
        else:
            pit_ok = avg_val >= config.MIN_AVG_TRADING_VALUE_20D
            pit_reasons = [] if pit_ok else [f"GTGD 20p ({avg_val/1e9:.1f} tỷ) < 30 tỷ"]
        if pit_ok:
            pit_pass_count += 1

        trend_ok, trend_reason = check_trend_and_momentum(row)
        qualified = bool(pit_ok and trend_ok and mom is not None)

        entry = {
            "ticker": ticker,
            "sector": sector,
            "rank": None,
            "close": close,
            "sma50": sma50,
            "sma200": sma200,
            "dist_sma200_pct": round(dist_sma200, 2) if dist_sma200 is not None else None,
            "value_20d": avg_val,
            "mom_score": round(mom, 6) if mom is not None else None,
            "pit_ok": pit_ok,
            "trend_ok": trend_ok,
            "qualified": qualified,
            "is_held": ticker in held,
            "fund_summary": fund_summary,
            "pit_reasons": pit_reasons,
            "trend_reason": trend_reason,
            "status_label": "",
            "status_cls": "pill-info",
            "reason": "",
        }
        raw_rows.append(entry)
        if qualified:
            qualified_pool.append(entry)

    # Assign 1-indexed ranks to qualified tickers sorted by mom_score DESC
    qualified_pool.sort(key=lambda x: float(x["mom_score"] or -999.0), reverse=True)
    for idx, entry in enumerate(qualified_pool, start=1):
        entry["rank"] = idx

    # Classify status label and concise reason for every row
    for entry in raw_rows:
        r = entry["rank"]
        is_held = entry["is_held"]
        if entry["qualified"] and r is not None:
            if is_held:
                if r <= rank_buffer:
                    entry["status_label"] = f"ĐANG GIỮ (#{r})"
                    entry["status_cls"] = "pill-excel"
                    entry["reason"] = f"Giữ trong Top {rank_buffer}"
                else:
                    entry["status_label"] = "ĐANG GIỮ (CHỜ XOAY)"
                    entry["status_cls"] = "pill-warn"
                    entry["reason"] = f"Rơi khỏi Top {rank_buffer} (#{r})"
            elif r <= config.MAX_POSITIONS:
                entry["status_label"] = f"ĐẠT TOP {config.MAX_POSITIONS}"
                entry["status_cls"] = "pill-excel"
                entry["reason"] = "Đủ chuẩn mua kỳ xoay vòng"
            elif r <= rank_buffer:
                entry["status_label"] = f"TOP {rank_buffer} BUFFER"
                entry["status_cls"] = "pill-pass"
                entry["reason"] = "Dự bị sát Top 4"
            else:
                entry["status_label"] = "ĐẠT CHUẨN"
                entry["status_cls"] = "pill-info"
                entry["reason"] = f"Xếp hạng #{r}"
        else:
            if not entry["pit_ok"]:
                label = "LOẠI BCTC"
                reason = "; ".join(entry.get("pit_reasons") or ["Không đạt BCTC"])
                cls = "pill-fail"
            elif (
                entry["close"] is not None
                and entry["sma200"] is not None
                and entry["close"] <= entry["sma200"]
            ):
                label = "GÃY SMA200"
                reason = entry.get("trend_reason") or "Dưới SMA200"
                cls = "pill-warn"
            else:
                label = "MOM ÂM"
                reason = entry.get("trend_reason") or "Skip-1M <= 0"
                cls = "pill-warn"
            if is_held:
                entry["status_label"] = "ĐANG GIỮ (CHỜ XOAY)"
                entry["status_cls"] = "pill-warn"
            else:
                entry["status_label"] = label
                entry["status_cls"] = cls
            entry["reason"] = reason

    # Sort: qualified by rank ASC, then PIT-pass unqualified, then PIT-fail; within group by dist_sma200_pct DESC
    def _sort_key(item: dict[str, Any]) -> tuple[int, float]:
        if item["qualified"] and item["rank"] is not None:
            return (0, float(item["rank"]))
        dist = item["dist_sma200_pct"]
        dist_key = -float(dist) if dist is not None else 1e9
        if item["pit_ok"]:
            return (1, dist_key)
        return (2, dist_key)

    sorted_rows = sorted(raw_rows, key=_sort_key)

    # Top 3 leaders for concise Telegram radar summary
    if qualified_pool:
        top_leaders = [
            {
                "ticker": x["ticker"],
                "rank": x["rank"],
                "mom_score": x["mom_score"],
                "dist_sma200_pct": x["dist_sma200_pct"],
                "qualified": True,
            }
            for x in qualified_pool[:3]
        ]
    else:
        near_pool = [
            x for x in sorted_rows
            if x["dist_sma200_pct"] is not None
        ]
        near_pool.sort(
            key=lambda x: (0 if x["pit_ok"] else 1, -float(x["dist_sma200_pct"]))
        )
        top_leaders = [
            {
                "ticker": x["ticker"],
                "rank": None,
                "mom_score": x["mom_score"],
                "dist_sma200_pct": x["dist_sma200_pct"],
                "qualified": False,
            }
            for x in near_pool[:3]
        ]

    return {
        "as_of_date": as_of_date or "",
        "qualified_count": len(qualified_pool),
        "pit_pass_count": pit_pass_count,
        "above_sma200_count": above_sma200_count,
        "total_count": len(target),
        "rank_buffer": rank_buffer,
        "skip_days": skip_days,
        "lookback_days": lookback_days,
        "rows": sorted_rows,
        "top_leaders": top_leaders,
    }

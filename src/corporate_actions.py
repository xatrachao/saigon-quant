"""Detect and adjust open positions & active pending orders for dividends and splits."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

import config
from src.database import Database

logger = logging.getLogger(__name__)


def detect_and_adjust_corporate_actions(
    db: Database,
    fetcher: Any | None,
    fetched_frames: dict[str, pd.DataFrame],
    trade_date: str,
) -> list[dict[str, Any]]:
    """Compare API prev_close with position last_known_close; auto-adjust on >1.5% mismatch.

    Prevents false stop-loss triggers, adjusts active pending order est_price, refreshes
    fetched_frames[ticker] with reloaded history, and keeps total economic NAV smooth.
    """
    events: list[dict[str, Any]] = []
    positions = db.get_positions()
    if not positions:
        return events

    for pos in positions:
        ticker = pos["ticker"]
        df = fetched_frames.get(ticker)
        if df is None or df.empty:
            continue

        prior_bars = df[df["date"] < trade_date].sort_values("date")
        if prior_bars.empty:
            continue

        prev_close_api = float(prior_bars["close"].iloc[-1])
        last_known_close = float(pos["last_known_close"])
        if last_known_close <= 0 or prev_close_api <= 0:
            continue

        ratio = prev_close_api / last_known_close
        if abs(ratio - 1.0) <= config.CORPORATE_ACTION_DIFF_THRESHOLD:
            continue

        old_entry = float(pos["entry_price"])
        old_peak = float(pos["peak_price"])
        qty = int(pos["quantity"])

        new_entry = round(old_entry * ratio, 2)
        new_peak = round(old_peak * ratio, 2)

        # Reload full adjusted price history and refresh fetched_frames
        if fetcher is not None:
            try:
                reloaded = fetcher.reload_full_history(db, ticker)
                if reloaded is not None and not reloaded.empty:
                    fetched_frames[ticker] = reloaded
            except Exception as exc:
                logger.warning("Failed reloading adjusted history for %s: %s", ticker, exc)

        # Adjust est_price of any active pending orders for this ticker
        adjusted_orders = 0
        for order in db.get_active_pending_orders():
            if order["ticker"] == ticker:
                new_est = round(float(order["est_price"]) * ratio, 2)
                db.update_pending_order(order["id"], status=order["status"], est_price=new_est)
                adjusted_orders += 1

        # Keep economic NAV smooth without violating LOT_SIZE = 100
        cash_compensation = 0.0
        if ratio < 1.0:
            cash_compensation = round(qty * (last_known_close - prev_close_api), 2)
            db.set_cash(db.get_cash() + cash_compensation)

        updated_pos = dict(pos)
        updated_pos["entry_price"] = new_entry
        updated_pos["peak_price"] = new_peak
        updated_pos["last_known_close"] = prev_close_api
        db.upsert_position(updated_pos)

        msg = (
            f"Phát hiện điều chỉnh giá cổ tức/chia tách {ticker}: "
            f"ratio={ratio:.4f} (prev_close={last_known_close:,.0f} -> {prev_close_api:,.0f}), "
            f"entry={old_entry:,.0f} -> {new_entry:,.0f}, "
            f"peak={old_peak:,.0f} -> {new_peak:,.0f}"
        )
        if cash_compensation > 0:
            msg += f", điều chỉnh tiền mặt giữ NAV mượt: +{cash_compensation:,.0f} VND"
        if adjusted_orders > 0:
            msg += f", cập nhật est_price cho {adjusted_orders} lệnh chờ"

        details = {
            "ticker": ticker,
            "ratio": round(ratio, 6),
            "old_last_known_close": last_known_close,
            "new_prev_close_api": prev_close_api,
            "old_entry_price": old_entry,
            "new_entry_price": new_entry,
            "old_peak_price": old_peak,
            "new_peak_price": new_peak,
            "cash_compensation": cash_compensation,
            "adjusted_pending_orders": adjusted_orders,
        }
        db.log_event(
            event_type="CORPORATE_ACTION",
            message=msg,
            trade_date=trade_date,
            severity="WARNING",
            ticker=ticker,
            details=details,
        )
        logger.warning(msg)
        events.append(details)

    return events

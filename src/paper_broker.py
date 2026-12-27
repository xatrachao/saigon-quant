"""Paper trading broker implementing v4.1 Final Q1 Core (Skip-1M Monthly Momentum + Black-Swan AI/CatStop)."""

from __future__ import annotations

from datetime import date
import logging
import math
from typing import Any

import pandas as pd

import config
from src.ai_brake import GeminiAIBrake, select_relevant_lessons
from src.corporate_actions import detect_and_adjust_corporate_actions
from src.data_fetcher import MarketDataFetcher
from src.database import Database
from src.market_regime import (
    MarketRegimeResult,
    classify_market_regime,
    compute_market_breadth,
)
from src.post_mortem import analyze_closed_trade
from src.quant_engine import (
    build_watchlist_radar,
    calculate_equal_weight_size,
    check_daily_protection_sell,
    compute_indicators,
    evaluate_rebalance_sells,
    get_month_session_number,
    is_t25_eligible,
    is_t25_fill_eligible,
    rank_momentum_universe,
    select_rotation_buy_candidates,
)
from src.self_optimizer import check_auto_rollback

logger = logging.getLogger(__name__)


class PaperBroker:
    """Executes daily paper trading strictly honoring all 6 Vietnam quant invariants."""

    def __init__(
        self,
        db: Database,
        fetcher: MarketDataFetcher | None = None,
        ai_brake: GeminiAIBrake | None = None,
    ) -> None:
        self.db = db
        self.fetcher = fetcher
        self.ai_brake = ai_brake or GeminiAIBrake()

    def _compute_fill_buy(self, opn: float, prev_close: float) -> float:
        return min(opn * (1.0 + config.SLIPPAGE), prev_close * config.HOSE_MAX_FILL_RATIO)

    def _compute_fill_sell(self, opn: float, prev_close: float) -> float:
        return max(opn * (1.0 - config.SLIPPAGE), prev_close * config.HOSE_MIN_FILL_RATIO)

    def _is_flat_price(self, opn: float, high: float, low: float) -> bool:
        return (
            math.isclose(opn, high, rel_tol=1e-6, abs_tol=1e-3)
            and math.isclose(opn, low, rel_tol=1e-6, abs_tol=1e-3)
        )

    def _is_ceiling_locked(self, opn: float, high: float, low: float, prev_close: float) -> bool:
        return opn >= prev_close * config.HOSE_CEILING_LOCK_RATIO and self._is_flat_price(opn, high, low)

    def _is_floor_locked(self, opn: float, high: float, low: float, prev_close: float) -> bool:
        return opn <= prev_close * config.HOSE_FLOOR_LOCK_RATIO and self._is_flat_price(opn, high, low)

    def _execute_pending_orders(
        self,
        trade_date: str,
        regime: MarketRegimeResult | str,
        param_version: str,
        trading_dates: list[str],
        dry_run: bool,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
        """Execute prior-day pending_orders against Day T Open/High/Low/Volume/prev_close."""
        filled_trades: list[dict[str, Any]] = []
        closed_sell_trades: list[dict[str, Any]] = []
        alerts: list[str] = []
        regime_label = regime.regime if isinstance(regime, MarketRegimeResult) else str(regime)

        cash = self.db.get_cash()
        cum_fees = self.db.get_state_float("cumulative_fees_vnd", 0.0)
        cum_taxes = self.db.get_state_float("cumulative_taxes_vnd", 0.0)
        cum_slip = self.db.get_state_float("cumulative_slippage_vnd", 0.0)

        # SELLs first to release cash cleanly (only orders created strictly before trade_date)
        sell_orders = [
            o for o in self.db.get_active_pending_orders(side="SELL")
            if str(o["created_date"]) < trade_date
        ]
        for order in sell_orders:
            ticker = order["ticker"]
            pos = self.db.get_position(ticker)
            if pos is None:
                self.db.update_pending_order(order["id"], "CANCELLED_NO_POSITION", resolved_date=trade_date)
                continue

            if not is_t25_fill_eligible(pos["entry_date"], trade_date, trading_dates):
                self.db.log_event(
                    "INTEGRITY_T25_VIOLATION",
                    f"Chặn khớp SELL {ticker} vi phạm chu kỳ T+2.5 (entry={pos['entry_date']}, fill={trade_date})",
                    trade_date=trade_date,
                    severity="CRITICAL",
                    ticker=ticker,
                )
                self.db.update_pending_order(order["id"], "CANCELLED_T25", resolved_date=trade_date)
                continue

            df = self.db.get_prices(ticker, end_date=trade_date)
            bar_rows = df[df["date"] == trade_date]
            if bar_rows.empty:
                continue
            bar = bar_rows.iloc[-1]
            prior_rows = df[df["date"] < trade_date]
            prev_close = float(prior_rows["close"].iloc[-1]) if not prior_rows.empty else float(bar["open"])
            opn = float(bar["open"])
            hi = float(bar["high"])
            lo = float(bar["low"])
            vol = float(bar["volume"])

            if vol <= 0:
                new_defer = int(order.get("defer_count", 0)) + 1
                self.db.update_pending_order(order["id"], "DEFERRED_SUSPENDED", defer_count=new_defer)
                msg = f"TẠM NGỪNG GIAO DỊCH (Vol=0): Hoãn lệnh SELL {ticker} sang phiên kế tiếp (lần {new_defer})"
                alerts.append(msg)
                self.db.log_event("DEFERRED_SUSPENDED", msg, trade_date=trade_date, severity="WARNING", ticker=ticker)
                continue

            if self._is_floor_locked(opn, hi, lo, prev_close):
                new_defer = int(order.get("defer_count", 0)) + 1
                self.db.update_pending_order(order["id"], "DEFERRED_FLOOR", defer_count=new_defer)
                msg = f"SÀN TRẮNG BÊN MUA: Hoãn lệnh SELL {ticker} ({order['quantity']} cp) sang phiên kế tiếp (lần {new_defer})"
                alerts.append(msg)
                self.db.log_event("DEFERRED_FLOOR", msg, trade_date=trade_date, severity="WARNING", ticker=ticker)
                continue

            fill_price = self._compute_fill_sell(opn, prev_close)
            qty = int(pos["quantity"])
            gross = qty * fill_price
            fee = gross * config.SELL_FEE_RATE
            tax = gross * config.SELL_TAX_RATE
            slip = max(0.0, qty * (opn - fill_price))
            net_proceeds = gross - fee - tax

            cash += net_proceeds
            cum_fees += fee
            cum_taxes += tax
            cum_slip += slip

            cost_basis = qty * float(pos["entry_price"]) + float(pos.get("entry_fees", 0.0))
            realized_pnl = net_proceeds - cost_basis
            realized_pnl_pct = (realized_pnl / cost_basis * 100.0) if cost_basis > 0 else 0.0
            holding_days = sum(1 for d in trading_dates if pos["entry_date"] < d <= trade_date)

            trade_rec = {
                "date": trade_date,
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
                "reason": order["reason"],
                "regime": regime_label,
                "param_version": param_version,
            }
            trade_id = self.db.record_trade(trade_rec)
            trade_rec["id"] = trade_id
            self.db.delete_position(ticker)
            self.db.update_pending_order(
                order["id"], "FILLED", resolved_date=trade_date, fill_price=round(fill_price, 2)
            )
            filled_trades.append(trade_rec)
            closed_sell_trades.append(trade_rec)

            # Tier-1 Post-Mortem analysis immediately on closed trade
            vni_df = self.db.get_prices(config.BENCHMARK_TICKER, start_date=pos["entry_date"], end_date=trade_date)
            vni_period_ret = 0.0
            if len(vni_df) >= 2:
                vni_period_ret = (float(vni_df["close"].iloc[-1]) / float(vni_df["close"].iloc[0]) - 1.0) * 100.0
            analyze_closed_trade(
                db=self.db,
                trade=trade_rec,
                regime_info={"regime": regime_label, "vnindex_period_return_pct": vni_period_ret},
                ai_brake=self.ai_brake,
                dry_run=dry_run,
            )

        # BUYs second (only orders created strictly before trade_date)
        buy_orders = [
            o for o in self.db.get_active_pending_orders(side="BUY")
            if str(o["created_date"]) < trade_date
        ]
        for order in buy_orders:
            ticker = order["ticker"]
            sector = order["sector"]
            if self.db.get_position(ticker) is not None:
                self.db.update_pending_order(order["id"], "CANCELLED_ALREADY_HELD", resolved_date=trade_date)
                continue

            same_sector_open = sum(1 for p in self.db.get_positions() if p["sector"] == sector)
            if same_sector_open >= config.SECTOR_CAP:
                msg = f"Chặn khớp BUY {ticker}: vượt trần ngành {sector} ({same_sector_open}/{config.SECTOR_CAP})"
                alerts.append(msg)
                self.db.log_event(
                    "INTEGRITY_SECTOR_CAP_VIOLATION",
                    msg,
                    trade_date=trade_date,
                    severity="CRITICAL",
                    ticker=ticker,
                )
                self.db.update_pending_order(order["id"], "CANCELLED_SECTOR_CAP", resolved_date=trade_date)
                continue

            df = self.db.get_prices(ticker, end_date=trade_date)
            bar_rows = df[df["date"] == trade_date]
            if bar_rows.empty:
                continue
            bar = bar_rows.iloc[-1]
            prior_rows = df[df["date"] < trade_date]
            prev_close = float(prior_rows["close"].iloc[-1]) if not prior_rows.empty else float(bar["open"])
            opn = float(bar["open"])
            hi = float(bar["high"])
            lo = float(bar["low"])
            vol = float(bar["volume"])

            if vol <= 0:
                msg = f"TẠM NGỪNG GIAO DỊCH (Vol=0): Hủy lệnh BUY {ticker} - REJECTED_SUSPENDED"
                alerts.append(msg)
                self.db.update_pending_order(order["id"], "REJECTED_SUSPENDED", resolved_date=trade_date)
                self.db.log_event("REJECTED_SUSPENDED", msg, trade_date=trade_date, severity="WARNING", ticker=ticker)
                continue

            if self._is_ceiling_locked(opn, hi, lo, prev_close):
                msg = f"TRẦN TRẮNG BÊN BÁN: Hủy lệnh BUY {ticker} ({order['quantity']} cp) - REJECTED_CEILING"
                alerts.append(msg)
                self.db.update_pending_order(order["id"], "REJECTED_CEILING", resolved_date=trade_date)
                self.db.log_event("REJECTED_CEILING", msg, trade_date=trade_date, severity="WARNING", ticker=ticker)
                continue

            if prev_close > 0 and opn > prev_close * config.MAX_BUY_OPEN_GAP_RATIO:
                gap_pct = (opn / prev_close - 1.0) * 100.0
                msg = (
                    f"GAP UP QUÁ LỚN (+{gap_pct:.2f}% > +3.5%): Hủy lệnh BUY {ticker} "
                    f"(Open={opn:,.0f}, PrevClose={prev_close:,.0f}) - REJECTED_GAP_UP"
                )
                alerts.append(msg)
                self.db.update_pending_order(order["id"], "REJECTED_GAP_UP", resolved_date=trade_date)
                self.db.log_event(
                    "REJECTED_GAP_UP",
                    msg,
                    trade_date=trade_date,
                    severity="WARNING",
                    ticker=ticker,
                    details={"open": opn, "prev_close": prev_close, "gap_pct": round(gap_pct, 2)},
                )
                continue

            fill_price = self._compute_fill_buy(opn, prev_close)
            qty = int(order["quantity"])
            unit_cost = fill_price * (1.0 + config.BUY_FEE_RATE) * config.LOT_SIZE
            max_cash_qty = int(math.floor(cash / unit_cost)) * config.LOT_SIZE
            if qty > max_cash_qty:
                qty = max_cash_qty
            if qty < config.LOT_SIZE:
                self.db.update_pending_order(order["id"], "CANCELLED_INSUFFICIENT_CASH", resolved_date=trade_date)
                continue

            gross = qty * fill_price
            fee = gross * config.BUY_FEE_RATE
            slip = max(0.0, qty * (fill_price - opn))
            total_cost = gross + fee
            cash -= total_cost
            cum_fees += fee
            cum_slip += slip

            stop_loss_pct = float(order.get("stop_loss_pct") or config.DEFAULT_STRATEGY_PARAMS["catastrophe_stop_pct"])
            self.db.upsert_position(
                {
                    "ticker": ticker,
                    "sector": sector,
                    "quantity": qty,
                    "entry_price": round(fill_price, 2),
                    "entry_date": trade_date,
                    "stop_loss_pct": stop_loss_pct,
                    "peak_price": round(fill_price, 2),
                    "last_known_close": float(bar["close"]),
                    "below_sma50_streak": 0,
                    "entry_fees": round(fee, 2),
                    "entry_slippage": round(slip, 2),
                    "mom_score": order.get("mom_score"),
                }
            )
            trade_rec = {
                "date": trade_date,
                "ticker": ticker,
                "sector": sector,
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
                "reason": order["reason"],
                "regime": regime_label,
                "param_version": param_version,
            }
            self.db.record_trade(trade_rec)
            self.db.update_pending_order(
                order["id"], "FILLED", resolved_date=trade_date, fill_price=round(fill_price, 2), quantity=qty
            )
            filled_trades.append(trade_rec)

        self.db.set_cash(cash)
        self.db.set_state("cumulative_fees_vnd", round(cum_fees, 2))
        self.db.set_state("cumulative_taxes_vnd", round(cum_taxes, 2))
        self.db.set_state("cumulative_slippage_vnd", round(cum_slip, 2))
        return filled_trades, closed_sell_trades, alerts

    def run_daily_session(
        self,
        trade_date: str | None = None,
        dry_run: bool = False,
        sync_market: bool = True,
        use_fundamentals: bool = True,
        params_path: Any = config.STRATEGY_PARAMS_PATH,
    ) -> dict[str, Any]:
        """Execute full 6-step v4.1 Final (Q1 Core) paper trading session."""
        alerts: list[str] = []
        fetched_frames: dict[str, pd.DataFrame] = {}

        # Step 1: Sync prices & check holiday idempotency
        if sync_market and self.fetcher is not None:
            latest_vni_date = self.fetcher.get_latest_vnindex_date()
            last_processed = self.db.get_state("last_processed_date", "")
            if not dry_run and last_processed and latest_vni_date <= last_processed:
                msg = f"Nghỉ lễ hoặc đã xử lý phiên này ({latest_vni_date} <= {last_processed})"
                logger.info(msg)
                return {
                    "status": "SKIPPED_HOLIDAY",
                    "trade_date": latest_vni_date,
                    "message": msg,
                }
            fetched_frames = self.fetcher.sync_prices(self.db)
            if not trade_date:
                trade_date = latest_vni_date
        else:
            if not trade_date:
                trade_date = self.db.get_latest_cached_date(config.BENCHMARK_TICKER)
            last_processed = self.db.get_state("last_processed_date", "")
            if not dry_run and last_processed and trade_date and trade_date <= last_processed:
                msg = f"Nghỉ lễ hoặc đã xử lý phiên này ({trade_date} <= {last_processed})"
                logger.info(msg)
                return {
                    "status": "SKIPPED_HOLIDAY",
                    "trade_date": trade_date,
                    "message": msg,
                }
            for t in [*config.WATCHLIST, config.BENCHMARK_TICKER]:
                fetched_frames[t] = self.db.get_prices(t, end_date=trade_date)

        if not trade_date:
            raise RuntimeError("Không xác định được ngày giao dịch (price_cache trống).")

        # Corporate action detection & adjustment BEFORE order fills & mark-to-market
        ca_events = detect_and_adjust_corporate_actions(
            self.db, self.fetcher, fetched_frames, trade_date
        )
        for ev in ca_events:
            alerts.append(
                f"Cổ tức/Chia tách {ev['ticker']}: ratio={ev['ratio']:.4f}, entry mới {ev['new_entry_price']:,.0f}"
            )

        vni_df = self.db.get_prices(config.BENCHMARK_TICKER, end_date=trade_date)
        trading_dates = self.db.get_trading_dates(config.BENCHMARK_TICKER, end_date=trade_date)
        strategy_cfg = config.load_strategy_params(params_path)
        param_version = str(strategy_cfg["version"])
        active_params = {k: strategy_cfg[k] for k in config.PARAM_BOUNDS}

        prior_regime_name = self.db.get_state("latest_regime", "UPTREND")

        # Step 2: Execute pending orders from T-1 using Day T Open
        filled_trades, _, exec_alerts = self._execute_pending_orders(
            trade_date=trade_date,
            regime=prior_regime_name,
            param_version=param_version,
            trading_dates=trading_dates,
            dry_run=dry_run,
        )
        alerts.extend(exec_alerts)

        # Step 3: Compute indicators (SMA50, SMA200, Skip-1M), informational Market Context, NAV, Rollback, DD Warning
        skip_days = int(active_params["skip_days"])
        lookback_days = int(active_params["lookback_days"])
        latest_indicators: dict[str, pd.Series] = {}
        for ticker in config.WATCHLIST:
            df_t = self.db.get_prices(ticker, end_date=trade_date)
            if not df_t.empty:
                ind_df = compute_indicators(df_t, skip_days=skip_days, lookback_days=lookback_days)
                latest_indicators[ticker] = ind_df.iloc[-1]

        breadth_above, breadth_total, breadth_pct = compute_market_breadth(latest_indicators)
        regime = classify_market_regime(
            vni_df,
            as_of_date=trade_date,
            latest_indicators=latest_indicators,
        )

        fundamentals_map = {
            t: self.db.get_latest_fundamental_pit(t, trade_date) for t in config.WATCHLIST
        }
        ranked_list, ranked_by_ticker, rank_notes = rank_momentum_universe(
            latest_indicators=latest_indicators,
            fundamentals_map=fundamentals_map,
            params=active_params,
            use_fundamentals=use_fundamentals,
        )

        equity_value = 0.0
        for pos in self.db.get_positions():
            ticker = pos["ticker"]
            row = latest_indicators.get(ticker)
            if row is not None:
                c = float(row["close"])
                pos["last_known_close"] = c
                if c > float(pos["peak_price"]):
                    pos["peak_price"] = c
            if ticker in ranked_by_ticker:
                pos["mom_score"] = ranked_by_ticker[ticker]["mom_score"]
            self.db.upsert_position(pos)
            equity_value += int(pos["quantity"]) * float(pos["last_known_close"])

        cash = self.db.get_cash()
        nav = cash + equity_value
        initial_capital = self.db.get_state_float("initial_capital", config.INITIAL_CAPITAL)
        peak_nav = max(self.db.get_state_float("peak_nav", initial_capital), nav)
        self.db.set_state("peak_nav", round(peak_nav, 2))
        dd_pct = ((peak_nav - nav) / peak_nav * 100.0) if peak_nav > 0 else 0.0

        vni_close = float(regime.close)
        init_vni_raw = self.db.get_state("initial_vnindex_close", "")
        if not init_vni_raw and vni_close > 0:
            self.db.set_state("initial_vnindex_close", round(vni_close, 2))
            init_vni = vni_close
        else:
            init_vni = float(init_vni_raw) if init_vni_raw else vni_close

        # Auto-Rollback check
        rollback_info = check_auto_rollback(
            self.db, nav, vni_close, trade_date, params_path=params_path
        )
        if rollback_info:
            alerts.append(rollback_info["reason"])
            strategy_cfg = config.load_strategy_params(params_path)
            param_version = str(strategy_cfg["version"])
            active_params = {k: strategy_cfg[k] for k in config.PARAM_BOUNDS}

        # Informational Drawdown Warning (>= 20% DD) -> Telegram alert only, NEVER locks buys!
        dd_warning_active = self.db.get_state_int("drawdown_warning_active", 0) == 1
        drawdown_warning_triggered = False
        if dd_pct >= config.DRAWDOWN_WARNING_DD * 100.0:
            if not dd_warning_active:
                dd_warning_active = True
                drawdown_warning_triggered = True
                self.db.set_state("drawdown_warning_active", "1")
                warn_cnt = self.db.get_state_int("drawdown_warnings", 0) + 1
                self.db.set_state("drawdown_warnings", str(warn_cnt))
                warn_msg = (
                    f"DRAWDOWN_WARNING: Drawdown chạm -{dd_pct:.2f}% >= 20% từ đỉnh "
                    f"(NAV={nav:,.0f} VND, Peak={peak_nav:,.0f} VND). "
                    "Hệ thống v4.1 vẫn duy trì xoay vòng kỷ luật (không khóa mua)."
                )
                alerts.append(warn_msg)
                self.db.log_event(
                    "DRAWDOWN_WARNING",
                    warn_msg,
                    trade_date=trade_date,
                    severity="WARNING",
                    details={"dd_pct": round(dd_pct, 2), "nav": round(nav, 2), "peak_nav": round(peak_nav, 2)},
                )
        elif dd_pct < config.DRAWDOWN_WARNING_RESET_DD * 100.0 and dd_warning_active:
            dd_warning_active = False
            self.db.set_state("drawdown_warning_active", "0")

        # Step 4: Batch Gemini Portfolio Risk Scan + Black-Swan Mid-Month Protection (CatStop 20% & AI RED_FLAG >= 8)
        open_positions = self.db.get_positions()
        ai_risk_map: dict[str, dict[str, Any]] = {}
        if open_positions:
            pos_tickers = [p["ticker"] for p in open_positions]
            pos_sectors = [p["sector"] for p in open_positions]
            lessons = select_relevant_lessons(self.db, pos_tickers, pos_sectors)
            pos_payload = [
                {
                    "ticker": p["ticker"],
                    "sector": p["sector"],
                    "entry_price": p["entry_price"],
                    "last_close": p["last_known_close"],
                    "unrealized_pct": round((p["last_known_close"] / p["entry_price"] - 1.0) * 100.0, 2),
                }
                for p in open_positions
            ]
            assessments, scan_warn = self.ai_brake.scan_portfolio_batch(
                pos_payload, lessons=lessons, dry_run=dry_run
            )
            if scan_warn:
                alerts.append(scan_warn)
                self.db.log_event("AI_BRAKE_ERROR", scan_warn, trade_date=trade_date, severity="WARNING")
            ai_risk_map = {k: v.model_dump() for k, v in assessments.items()}

        pending_sell_tickers = {o["ticker"] for o in self.db.get_active_pending_orders(side="SELL")}
        new_sell_orders: list[dict[str, Any]] = []
        for pos in open_positions:
            ticker = pos["ticker"]
            if ticker in pending_sell_tickers:
                continue
            if not is_t25_eligible(pos["entry_date"], trade_date, trading_dates):
                continue
            row = latest_indicators.get(ticker)
            if row is None:
                continue
            ai_risk = ai_risk_map.get(ticker)
            sell_ok, sell_reason = check_daily_protection_sell(
                position=pos,
                latest_row=row,
                params=active_params,
                ai_risk=ai_risk,
            )
            if sell_ok:
                oid = self.db.add_pending_order(
                    {
                        "created_date": trade_date,
                        "ticker": ticker,
                        "sector": pos["sector"],
                        "side": "SELL",
                        "quantity": int(pos["quantity"]),
                        "est_price": float(row["close"]),
                        "stop_loss_pct": float(pos["stop_loss_pct"]),
                        "reason": sell_reason,
                        "mom_score": pos.get("mom_score"),
                        "ai_risk_score": ai_risk.get("risk_score") if ai_risk else None,
                        "ai_summary": ai_risk.get("summary_vi") if ai_risk else None,
                    }
                )
                new_sell_orders.append({"id": oid, "ticker": ticker, "reason": sell_reason})
                pending_sell_tickers.add(ticker)

        # Step 5: Q1 Monthly 2-Beat Rotation (+ Initial Deployment) -> AI Brake by Mom Score DESC
        session_of_month = get_month_session_number(trade_date, trading_dates)
        is_rebalance_day = session_of_month == 1
        in_rebalance_window = 1 <= session_of_month <= config.REBALANCE_WINDOW_SESSIONS
        initial_deployed = self.db.get_state_int("initial_deployed", 0) == 1
        do_initial_deploy = (
            not initial_deployed
            and len(open_positions) == 0
            and len(self.db.get_trades(limit=1)) == 0
        )

        # Beat 1 (Day 1 of month): Rotation SELLs honoring Rank Buffer Top 8
        if is_rebalance_day:
            self.db.set_state("last_rebalance_date", trade_date)
            self.db.set_state("last_rebalance_month", trade_date[:7])
            rot_sells = evaluate_rebalance_sells(
                open_positions=open_positions,
                ranked_by_ticker=ranked_by_ticker,
                pending_sell_tickers=pending_sell_tickers,
                trade_date=trade_date,
                trading_dates=trading_dates,
                params=active_params,
            )
            for item in rot_sells:
                t = item["ticker"]
                pos = item["position"]
                est_p = float(latest_indicators[t]["close"]) if t in latest_indicators else float(pos["last_known_close"])
                oid = self.db.add_pending_order(
                    {
                        "created_date": trade_date,
                        "ticker": t,
                        "sector": pos["sector"],
                        "side": "SELL",
                        "quantity": int(pos["quantity"]),
                        "est_price": est_p,
                        "stop_loss_pct": float(pos["stop_loss_pct"]),
                        "reason": item["reason"],
                        "mom_score": pos.get("mom_score"),
                    }
                )
                new_sell_orders.append({"id": oid, "ticker": t, "reason": item["reason"]})
                pending_sell_tickers.add(t)

        # Beat 1 & Beat 2 (sessions 1..3 of month) + Initial Deployment: fill open slots via AI Brake
        new_buy_orders: list[dict[str, Any]] = []
        screen_notes = list(rank_notes)
        if in_rebalance_window or do_initial_deploy:
            pending_buys = self.db.get_active_pending_orders(side="BUY")
            ranked_candidates, buy_notes = select_rotation_buy_candidates(
                ranked_list=ranked_list,
                open_positions=open_positions,
                pending_buy_orders=pending_buys,
                nav=nav,
                available_cash=cash,
                params=active_params,
                return_all_ranked=True,
            )
            screen_notes.extend(buy_notes)

            held_tickers = {p["ticker"] for p in open_positions}
            pending_tickers = {o["ticker"] for o in pending_buys}
            slots_left = max(0, config.MAX_POSITIONS - (len(held_tickers) + len(pending_tickers)))
            reserved_cash = sum(
                float(o.get("quantity", 0)) * float(o.get("est_price", 0.0)) * (1.0 + config.BUY_FEE_RATE)
                for o in pending_buys
            )
            remaining_cash = max(0.0, float(cash) - reserved_cash)
            sector_counts: dict[str, int] = {}
            for p in open_positions:
                sector_counts[p["sector"]] = sector_counts.get(p["sector"], 0) + 1
            for o in pending_buys:
                sector_counts[o["sector"]] = sector_counts.get(o["sector"], 0) + 1

            cat_stop = float(active_params["catastrophe_stop_pct"])

            for cand in ranked_candidates:
                slots_remaining_now = slots_left - len(new_buy_orders)
                if slots_remaining_now <= 0:
                    break
                sector = cand["sector"]
                if sector_counts.get(sector, 0) >= config.SECTOR_CAP:
                    screen_notes.append(f"SKIP {cand['ticker']}: Chạm trần ngành {sector} ({config.SECTOR_CAP})")
                    continue

                qty, size_status = calculate_equal_weight_size(
                    nav=nav,
                    available_cash=remaining_cash,
                    est_price=cand["est_price"],
                    slots_to_fill=slots_remaining_now,
                    target_weight=config.TARGET_WEIGHT,
                )
                if qty <= 0:
                    screen_notes.append(
                        f"{size_status} {cand['ticker']}: giá {cand['est_price']:,.0f}, cash {remaining_cash:,.0f}"
                    )
                    continue

                lessons = select_relevant_lessons(self.db, [cand["ticker"]], [sector])
                assessment = self.ai_brake.evaluate_buy_candidate(
                    ticker=cand["ticker"],
                    sector=sector,
                    context={
                        "date": trade_date,
                        "price": cand["est_price"],
                        "mom_score_pct": round(cand["mom_score"] * 100.0, 2),
                        "sma200": round(cand["sma200"], 0),
                        "signal": cand["reason"],
                    },
                    lessons=lessons,
                    dry_run=dry_run,
                )
                if assessment.status != "SAFE":
                    msg = (
                        f"AI BRAKE CHẶN MUA {cand['ticker']} (Skip-1M={cand['mom_score']*100:+.1f}%, "
                        f"score={assessment.risk_score}/10): {assessment.summary_vi}"
                    )
                    alerts.append(msg)
                    self.db.log_event(
                        "AI_BUY_BLOCKED",
                        msg,
                        trade_date=trade_date,
                        severity="WARNING",
                        ticker=cand["ticker"],
                    )
                    continue

                oid = self.db.add_pending_order(
                    {
                        "created_date": trade_date,
                        "ticker": cand["ticker"],
                        "sector": sector,
                        "side": "BUY",
                        "quantity": int(qty),
                        "est_price": float(cand["est_price"]),
                        "stop_loss_pct": cat_stop,
                        "reason": cand["reason"],
                        "mom_score": float(cand["mom_score"]),
                        "ai_risk_score": assessment.risk_score,
                        "ai_summary": assessment.summary_vi,
                    }
                )
                remaining_cash -= qty * cand["est_price"] * (1.0 + config.BUY_FEE_RATE)
                sector_counts[sector] = sector_counts.get(sector, 0) + 1
                new_buy_orders.append(
                    {
                        "id": oid,
                        **cand,
                        "quantity": qty,
                        "stop_loss_pct": cat_stop,
                        "size_status": size_status,
                        "ai_risk_score": assessment.risk_score,
                        "ai_summary": assessment.summary_vi,
                    }
                )

            if new_buy_orders:
                self.db.set_state("initial_deployed", "1")
                if not self.db.get_state("last_rebalance_date", ""):
                    self.db.set_state("last_rebalance_date", trade_date)

        # Data freshness check (live sync only — warn if market feed stalls >= STALE_DATA_ALERT_DAYS)
        if sync_market and not dry_run:
            try:
                lag_days = (config.now_vn().date() - date.fromisoformat(trade_date[:10])).days
                if lag_days >= config.STALE_DATA_ALERT_DAYS:
                    stale_msg = (
                        f"Dữ liệu thị trường trễ {lag_days} ngày "
                        f"(phiên mới nhất: {trade_date})"
                    )
                    alerts.append(stale_msg)
                    self.db.log_event(
                        "STALE_MARKET_DATA",
                        stale_msg,
                        trade_date=trade_date,
                        severity="WARNING",
                    )
            except ValueError:
                pass

        # Read-only Radar summary for Telegram daily report
        held_after_set = {p["ticker"] for p in open_positions}
        radar_full = build_watchlist_radar(
            price_data=fetched_frames,
            fundamentals_map=fundamentals_map,
            params=active_params,
            held_tickers=held_after_set,
            as_of_date=trade_date,
            watchlist=config.WATCHLIST,
            use_fundamentals=use_fundamentals,
        )
        radar_summary = {
            "qualified_count": radar_full["qualified_count"],
            "total_count": radar_full["total_count"],
            "top_leaders": radar_full["top_leaders"],
        }

        # Step 6: Record nav_history and update system_state
        cum_costs = (
            self.db.get_state_float("cumulative_fees_vnd", 0.0)
            + self.db.get_state_float("cumulative_taxes_vnd", 0.0)
            + self.db.get_state_float("cumulative_slippage_vnd", 0.0)
        )
        bot_ret_pct = (nav / initial_capital - 1.0) * 100.0 if initial_capital > 0 else 0.0
        vni_ret_pct = (vni_close / init_vni - 1.0) * 100.0 if init_vni > 0 else 0.0
        alpha_pct = bot_ret_pct - vni_ret_pct

        self.db.upsert_nav_history(
            {
                "date": trade_date,
                "nav": round(nav, 2),
                "cash": round(cash, 2),
                "equity_value": round(equity_value, 2),
                "vnindex_close": round(vni_close, 2),
                "bot_return_pct": round(bot_ret_pct, 2),
                "vnindex_return_pct": round(vni_ret_pct, 2),
                "alpha_pct": round(alpha_pct, 2),
                "regime": regime.regime,
                "drawdown_pct": round(dd_pct, 2),
                "open_positions": len(open_positions),
                "cumulative_costs_vnd": round(cum_costs, 2),
                "param_version": param_version,
                "breadth_pct": round(breadth_pct * 100.0, 2) if breadth_pct is not None else None,
                "breadth_above_sma50": breadth_above,
                "breadth_total": breadth_total,
            }
        )
        self.db.set_state("latest_regime", regime.regime)
        self.db.set_state("latest_breadth_above", str(breadth_above))
        self.db.set_state("latest_breadth_total", str(breadth_total))
        self.db.set_state(
            "latest_breadth_pct",
            f"{breadth_pct * 100.0:.2f}" if breadth_pct is not None else "",
        )
        if not dry_run:
            self.db.set_state("last_processed_date", trade_date)

        return {
            "status": "DRY_RUN_OK" if dry_run else "OK",
            "trade_date": trade_date,
            "regime": regime.regime,
            "vni_above_sma200": regime.vni_above_sma200,
            "is_rebalance_day": is_rebalance_day,
            "session_of_month": session_of_month,
            "last_rebalance_date": self.db.get_state("last_rebalance_date", ""),
            "breadth_above_sma50": breadth_above,
            "breadth_total": breadth_total,
            "breadth_pct": round(breadth_pct * 100.0, 2) if breadth_pct is not None else None,
            "regime_reason": regime.reason,
            "param_version": param_version,
            "nav": round(nav, 2),
            "cash": round(cash, 2),
            "equity_value": round(equity_value, 2),
            "bot_return_pct": round(bot_ret_pct, 2),
            "vnindex_return_pct": round(vni_ret_pct, 2),
            "alpha_pct": round(alpha_pct, 2),
            "drawdown_pct": round(dd_pct, 2),
            "drawdown_warning_active": dd_warning_active,
            "drawdown_warning_triggered": drawdown_warning_triggered,
            "filled_trades": filled_trades,
            "new_sell_orders": new_sell_orders,
            "new_buy_orders": new_buy_orders,
            "screen_notes": screen_notes,
            "corporate_actions": ca_events,
            "rollback": rollback_info,
            "alerts": alerts,
            "radar_summary": radar_summary,
        }

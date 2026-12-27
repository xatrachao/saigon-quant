"""Comprehensive offline unit tests for vn-paper-trader v4.1 Final (Q1 Skip-1M Monthly Momentum).

Covers all 6 Vietnam quant invariants, Split/Source Mismatch Guard, Q1 Skip-1M + SMA200 + PIT_45D,
Rank Buffer Top 8, 2-beat monthly rotation without margin, Black-Swan protection (20% Catastrophe
Stop + Gemini AI RED_FLAG >= 8), informational VNINDEX context + 20% Drawdown Warning (non-locking),
AI Fail-Safe, Tier-1/2 self-improvement, vnstock failover, Crash Alert, and all 5 evaluator states.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest

import config
import main as cli_main
from src.ai_brake import GeminiAIBrake, TickerRiskAssessment, extract_json_from_text
from src.backtester import BacktestResult, compute_curve_metrics, run_backtest
from src.corporate_actions import detect_and_adjust_corporate_actions
from src.data_fetcher import (
    MarketDataFetcher,
    audit_price_cache,
    check_source_scale_mismatch,
    detect_price_anomalies,
    normalize_ohlcv_units,
    validate_ohlcv_bars,
)
from src.database import Database
from src.evaluator import evaluate_readiness
from src.market_regime import (
    MarketRegimeResult,
    apply_breadth_filter,
    classify_market_regime,
    compute_market_breadth,
)
from src.paper_broker import PaperBroker
from src.post_mortem import analyze_closed_trade, compress_lessons
from src.quant_engine import (
    build_watchlist_radar,
    calculate_equal_weight_size,
    check_daily_protection_sell,
    check_quality_filter,
    check_trend_and_momentum,
    compute_indicators,
    compute_skip_momentum,
    evaluate_rebalance_sells,
    get_month_session_number,
    is_t25_eligible,
    is_t25_fill_eligible,
    rank_momentum_universe,
    select_rotation_buy_candidates,
)
from src.reporter import (
    compute_system_health,
    format_crash_alert,
    format_optimize_telegram,
    format_review_telegram,
    format_telegram_summary,
    render_dashboard_html,
)
from src.self_optimizer import (
    _aggregate_oos,
    check_auto_rollback,
    check_promotion_gate,
    generate_param_grid,
)


def _make_business_dates(count: int, start: str = "2025-01-02") -> list[str]:
    dates: list[str] = []
    cur = date.fromisoformat(start)
    while len(dates) < count:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur += timedelta(days=1)
    return dates


def _make_ohlcv(
    dates: list[str],
    closes: list[float],
    opens: list[float] | None = None,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    volumes: list[float] | None = None,
) -> pd.DataFrame:
    op = opens if opens is not None else closes
    hi = highs if highs is not None else [max(o, c) * 1.01 for o, c in zip(op, closes)]
    lo = lows if lows is not None else [min(o, c) * 0.99 for o, c in zip(op, closes)]
    vol = volumes if volumes is not None else [2_000_000.0] * len(dates)
    return pd.DataFrame(
        {"date": dates, "open": op, "high": hi, "low": lo, "close": closes, "volume": vol}
    )


def _make_regime(name: str = "UPTREND", breadth_above: int = 18, breadth_total: int = 25) -> MarketRegimeResult:
    b_pct = (breadth_above / breadth_total) if breadth_total > 0 else None
    return MarketRegimeResult(
        regime=name,
        date="2026-06-01",
        close=1300.0 if name == "UPTREND" else 1100.0,
        sma50=1250.0,
        sma200=1200.0,
        daily_return=0.005,
        volume=550_000_000.0,
        vol_sma20=500_000_000.0,
        max_positions=config.MAX_POSITIONS,
        max_weight=config.TARGET_WEIGHT,
        reason=f"Test {name}",
        vni_above_sma200=(name == "UPTREND"),
        breadth_above_sma50=breadth_above,
        breadth_total=breadth_total,
        breadth_pct=b_pct,
    )


def _make_quality_fundamentals(sector: str, roe: float = 0.18, pe: float = 28.0) -> dict[str, Any]:
    return {
        "report_date": "2025-06-30",
        "available_date": "2025-08-14",
        "roe": roe,
        "pe": pe,
        "pb": 2.0,
        "roa": 0.016 if sector == "Banking" else 0.10,
        "debt_to_equity": 8.0 if sector == "Banking" else 0.6,
        "cfo_ttm": 2_000_000_000_000.0,
    }


def _make_q1_row(
    close: float = 40_000.0,
    sma50: float | None = None,
    sma200: float | None = None,
    mom_score: float = 0.20,
    value_20d: float = 100e9,
) -> pd.Series:
    return pd.Series(
        {
            "open": close * 0.99,
            "high": close * 1.01,
            "low": close * 0.985,
            "close": close,
            "volume": value_20d / max(close, 1.0),
            "sma50": close * 0.95 if sma50 is None else sma50,
            "sma200": close * 0.88 if sma200 is None else sma200,
            "value_20d": value_20d,
            "mom_score": mom_score,
        }
    )


# -------------------------------------------------------------------------
# 1. Watchlist (25 HOSE leaders) & v4.1 Final PARAM_BOUNDS validation
# -------------------------------------------------------------------------
def test_v41_watchlist_25_tickers_and_param_bounds() -> None:
    assert len(config.WATCHLIST) == 25
    assert len(set(config.WATCHLIST)) == 25
    assert set(config.PARAM_BOUNDS.keys()) == {
        "rank_buffer",
        "skip_days",
        "lookback_days",
        "catastrophe_stop_pct",
    }

    grid = generate_param_grid()
    assert 30 <= len(grid) <= 40
    for p in grid:
        validated = config.validate_strategy_params(p)
        assert isinstance(validated["rank_buffer"], int)
        assert isinstance(validated["skip_days"], int)
        assert isinstance(validated["lookback_days"], int)

    with pytest.raises(ValueError):
        config.validate_strategy_params({**config.DEFAULT_STRATEGY_PARAMS, "catastrophe_stop_pct": 0.10})
    with pytest.raises(ValueError):
        config.validate_strategy_params({**config.DEFAULT_STRATEGY_PARAMS, "skip_days": 20.5})
    with pytest.raises(ValueError):
        config.validate_strategy_params({**config.DEFAULT_STRATEGY_PARAMS, "lookback_days": 90})


# -------------------------------------------------------------------------
# 2. Execution Invariants: T+1 Open + Slippage 0.3%, Ceiling/Floor, Gap-Up +3.5%, Lot 100, T+2.5
# -------------------------------------------------------------------------
def test_t1_open_slippage_and_fees_execution(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    dates = _make_business_dates(5, "2026-01-05")
    df = _make_ohlcv(
        dates,
        closes=[25_000, 25_000, 25_800, 26_000, 26_100],
        opens=[25_000, 25_000, 25_500, 25_900, 26_000],
        highs=[25_200, 25_200, 26_000, 26_200, 26_200],
        lows=[24_800, 24_800, 25_300, 25_800, 25_900],
    )
    db.upsert_prices("HPG", df)
    db.upsert_prices(config.BENCHMARK_TICKER, _make_ohlcv(dates, [1300, 1300, 1310, 1312, 1315]))
    db.add_pending_order(
        {
            "created_date": dates[1],
            "ticker": "HPG",
            "sector": "Steel",
            "side": "BUY",
            "quantity": 500,
            "est_price": 25_000,
            "stop_loss_pct": 0.20,
            "reason": "Q1_TOP#1",
            "mom_score": 0.35,
        }
    )

    broker = PaperBroker(db=db, ai_brake=GeminiAIBrake(api_key=""))
    filled, _, _ = broker._execute_pending_orders(
        trade_date=dates[2],
        regime=_make_regime("UPTREND"),
        param_version="v1",
        trading_dates=dates,
        dry_run=True,
    )
    assert len(filled) == 1
    tr = filled[0]
    expected_fill = 25_500 * (1.0 + config.SLIPPAGE)
    assert tr["fill_price"] == pytest.approx(expected_fill, abs=0.05)
    assert tr["fee_vnd"] == pytest.approx(500 * expected_fill * 0.0015, abs=0.5)
    assert tr["tax_vnd"] == 0.0
    assert db.get_cash() == pytest.approx(100_000_000.0 - 500 * expected_fill * 1.0015, abs=1.0)
    pos = db.get_position("HPG")
    assert pos is not None and pos["mom_score"] == pytest.approx(0.35)
    db.close()


def test_hose_ceiling_reject_and_floor_defer(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    dates = _make_business_dates(6, "2026-01-05")
    db.upsert_prices(
        "VCB",
        _make_ohlcv(
            dates,
            closes=[50_000, 50_000, 53_500, 53_500, 53_500, 53_500],
            opens=[50_000, 50_000, 53_500, 53_500, 53_500, 53_500],
            highs=[50_100, 50_100, 53_500, 53_600, 53_600, 53_600],
            lows=[49_900, 49_900, 53_500, 53_400, 53_400, 53_400],
        ),
    )
    db.upsert_prices(
        "HPG",
        _make_ohlcv(
            dates,
            closes=[30_000, 30_000, 30_000, 30_000, 27_900, 27_500],
            opens=[30_000, 30_000, 30_000, 30_000, 27_900, 27_600],
            highs=[30_100, 30_100, 30_100, 30_100, 27_900, 27_800],
            lows=[29_900, 29_900, 29_900, 29_900, 27_900, 27_200],
        ),
    )
    buy_oid = db.add_pending_order(
        {
            "created_date": dates[1], "ticker": "VCB", "sector": "Banking", "side": "BUY",
            "quantity": 200, "est_price": 50_000, "stop_loss_pct": 0.20, "reason": "Q1_TOP#1",
        }
    )
    db.upsert_position(
        {
            "ticker": "HPG", "sector": "Steel", "quantity": 300,
            "entry_price": 30_000, "entry_date": dates[0],
            "stop_loss_pct": 0.20, "peak_price": 30_000, "last_known_close": 30_000,
        }
    )
    sell_oid = db.add_pending_order(
        {
            "created_date": dates[3], "ticker": "HPG", "sector": "Steel", "side": "SELL",
            "quantity": 300, "est_price": 30_000, "reason": "CATASTROPHE_STOP",
        }
    )

    broker = PaperBroker(db=db, ai_brake=GeminiAIBrake(api_key=""))
    broker._execute_pending_orders(dates[2], _make_regime("UPTREND"), "v1", dates, dry_run=True)
    assert db.conn.execute("SELECT status FROM pending_orders WHERE id=?", (buy_oid,)).fetchone()["status"] == "REJECTED_CEILING"
    assert db.get_position("VCB") is None

    broker._execute_pending_orders(dates[4], _make_regime("UPTREND"), "v1", dates, dry_run=True)
    row_sell = db.conn.execute("SELECT status, defer_count FROM pending_orders WHERE id=?", (sell_oid,)).fetchone()
    assert row_sell["status"] == "DEFERRED_FLOOR" and row_sell["defer_count"] == 1
    assert db.get_position("HPG") is not None

    filled, _, _ = broker._execute_pending_orders(dates[5], _make_regime("UPTREND"), "v1", dates, dry_run=True)
    assert len(filled) == 1
    expected_sell = 27_600 * (1.0 - config.SLIPPAGE)
    assert filled[0]["fill_price"] == pytest.approx(expected_sell, abs=0.05)
    assert filled[0]["fee_vnd"] == pytest.approx(300 * expected_sell * 0.0015, abs=0.5)
    assert filled[0]["tax_vnd"] == pytest.approx(300 * expected_sell * 0.0010, abs=0.5)
    assert db.get_position("HPG") is None
    db.close()


def test_v41_gap_up_threshold_3_5pct(tmp_path: Path) -> None:
    db = Database(tmp_path / "gap.db")
    dates = _make_business_dates(5, "2026-01-05")
    # FPT: +3.0% open (<= +3.5%) -> fills
    db.upsert_prices(
        "FPT",
        _make_ohlcv(
            dates,
            closes=[40_000, 40_000, 41_500, 41_800, 42_000],
            opens=[40_000, 40_000, 41_200, 41_600, 41_900],
            highs=[40_200, 40_200, 41_800, 42_000, 42_200],
            lows=[39_800, 39_800, 41_000, 41_400, 41_700],
        ),
    )
    # MWG: +4.0% open (> +3.5%) -> REJECTED_GAP_UP
    db.upsert_prices(
        "MWG",
        _make_ohlcv(
            dates,
            closes=[50_000, 50_000, 52_500, 52_800, 53_000],
            opens=[50_000, 50_000, 52_000, 52_600, 52_900],
            highs=[50_200, 50_200, 52_800, 53_000, 53_200],
            lows=[49_800, 49_800, 51_800, 52_400, 52_700],
        ),
    )
    oid_ok = db.add_pending_order(
        {
            "created_date": dates[1], "ticker": "FPT", "sector": "Tech", "side": "BUY",
            "quantity": 200, "est_price": 40_000, "stop_loss_pct": 0.20, "reason": "Q1_TOP#1",
        }
    )
    oid_bad = db.add_pending_order(
        {
            "created_date": dates[1], "ticker": "MWG", "sector": "Retail", "side": "BUY",
            "quantity": 200, "est_price": 50_000, "stop_loss_pct": 0.20, "reason": "Q1_TOP#2",
        }
    )
    broker = PaperBroker(db=db, ai_brake=GeminiAIBrake(api_key=""))
    filled, _, alerts = broker._execute_pending_orders(dates[2], _make_regime("UPTREND"), "v1", dates, dry_run=True)
    assert len(filled) == 1 and filled[0]["ticker"] == "FPT"
    assert db.conn.execute("SELECT status FROM pending_orders WHERE id=?", (oid_ok,)).fetchone()["status"] == "FILLED"
    assert db.conn.execute("SELECT status FROM pending_orders WHERE id=?", (oid_bad,)).fetchone()["status"] == "REJECTED_GAP_UP"
    assert any("REJECTED_GAP_UP" in a for a in alerts)
    db.close()


def test_lot_100_equal_weight_and_30pct_single_lot_rule() -> None:
    qty, status = calculate_equal_weight_size(100_000_000, 100_000_000, 25_000, slots_to_fill=4)
    assert qty == 900 and qty % 100 == 0 and status == "OK"

    qty_hi, status_hi = calculate_equal_weight_size(100_000_000, 50_000_000, 270_000, slots_to_fill=2)
    assert qty_hi == 100 and status_hi == "SINGLE_LOT_OVERRIDE"

    qty_skip, status_skip = calculate_equal_weight_size(100_000_000, 100_000_000, 320_000, slots_to_fill=4)
    assert qty_skip == 0 and status_skip == "SKIP_LOT_TOO_EXPENSIVE"


def test_t25_settlement_cycle_and_fill_guard(tmp_path: Path) -> None:
    dates = _make_business_dates(6, "2026-01-05")
    d_fill = dates[0]
    assert not is_t25_eligible(d_fill, dates[0], dates)
    assert not is_t25_eligible(d_fill, dates[1], dates)
    assert is_t25_eligible(d_fill, dates[2], dates)
    assert not is_t25_fill_eligible(d_fill, dates[2], dates)
    assert is_t25_fill_eligible(d_fill, dates[3], dates)

    db = Database(tmp_path / "t25.db")
    db.upsert_prices("HPG", _make_ohlcv(dates, [25_000.0] * 6))
    db.upsert_position(
        {
            "ticker": "HPG", "sector": "Steel", "quantity": 500,
            "entry_price": 25_000.0, "entry_date": dates[0],
            "stop_loss_pct": 0.20, "peak_price": 25_000.0, "last_known_close": 25_000.0,
        }
    )
    oid = db.add_pending_order(
        {
            "created_date": dates[1], "ticker": "HPG", "sector": "Steel", "side": "SELL",
            "quantity": 500, "est_price": 25_000.0, "reason": "EARLY_SELL",
        }
    )
    broker = PaperBroker(db=db, ai_brake=GeminiAIBrake(api_key=""))
    filled, _, _ = broker._execute_pending_orders(dates[2], _make_regime("UPTREND"), "v1", dates, dry_run=True)
    assert filled == []
    assert db.get_position("HPG") is not None
    assert db.count_integrity_errors() == 1
    assert db.conn.execute("SELECT status FROM pending_orders WHERE id=?", (oid,)).fetchone()["status"] == "CANCELLED_T25"
    db.close()


def test_zero_volume_suspension_blocks_buy_and_defers_sell(tmp_path: Path) -> None:
    db = Database(tmp_path / "susp.db")
    dates = _make_business_dates(6, "2026-01-05")
    db.upsert_prices("VCB", _make_ohlcv(dates, [50_000.0] * 6, volumes=[1e6, 1e6, 0.0, 1e6, 1e6, 1e6]))
    db.upsert_prices("HPG", _make_ohlcv(dates, [25_000.0] * 6, volumes=[1e6, 1e6, 1e6, 1e6, 0.0, 1e6]))
    buy_oid = db.add_pending_order(
        {
            "created_date": dates[1], "ticker": "VCB", "sector": "Banking", "side": "BUY",
            "quantity": 200, "est_price": 50_000.0, "stop_loss_pct": 0.20, "reason": "Q1_TOP#1",
        }
    )
    db.upsert_position(
        {
            "ticker": "HPG", "sector": "Steel", "quantity": 300,
            "entry_price": 25_000.0, "entry_date": dates[0],
            "stop_loss_pct": 0.20, "peak_price": 25_000.0, "last_known_close": 25_000.0,
        }
    )
    sell_oid = db.add_pending_order(
        {
            "created_date": dates[3], "ticker": "HPG", "sector": "Steel", "side": "SELL",
            "quantity": 300, "est_price": 25_000.0, "reason": "CATASTROPHE_STOP",
        }
    )
    broker = PaperBroker(db=db, ai_brake=GeminiAIBrake(api_key=""))
    broker._execute_pending_orders(dates[2], _make_regime("UPTREND"), "v1", dates, dry_run=True)
    assert db.conn.execute("SELECT status FROM pending_orders WHERE id=?", (buy_oid,)).fetchone()["status"] == "REJECTED_SUSPENDED"
    broker._execute_pending_orders(dates[4], _make_regime("UPTREND"), "v1", dates, dry_run=True)
    assert db.conn.execute("SELECT status FROM pending_orders WHERE id=?", (sell_oid,)).fetchone()["status"] == "DEFERRED_SUSPENDED"
    db.close()


# -------------------------------------------------------------------------
# 3. Corporate Actions, Split/Source Mismatch Guard, Data Sanity Guard
# -------------------------------------------------------------------------
def test_corporate_action_20pct_dividend_prevents_false_catastrophe_stop(tmp_path: Path) -> None:
    db = Database(tmp_path / "ca.db")
    dates = _make_business_dates(5, "2026-02-02")
    db.set_cash(50_000_000.0)
    db.upsert_position(
        {
            "ticker": "FPT", "sector": "Tech", "quantity": 500,
            "entry_price": 100_000.0, "entry_date": dates[0],
            "stop_loss_pct": 0.20, "peak_price": 105_000.0, "last_known_close": 100_000.0,
        }
    )
    oid = db.add_pending_order(
        {
            "created_date": dates[1], "ticker": "FPT", "sector": "Tech", "side": "SELL",
            "quantity": 500, "est_price": 100_000.0, "reason": "TEST",
        }
    )

    fetcher = MagicMock()
    fetcher.reload_full_history.return_value = _make_ohlcv(dates, [80_000] * 5)
    events = detect_and_adjust_corporate_actions(
        db, fetcher, {"FPT": _make_ohlcv(dates, [80_000] * 5)}, trade_date=dates[2]
    )
    assert len(events) == 1
    pos = db.get_position("FPT")
    assert pos["entry_price"] == pytest.approx(80_000.0)
    assert pos["peak_price"] == pytest.approx(84_000.0)
    assert db.conn.execute("SELECT est_price FROM pending_orders WHERE id=?", (oid,)).fetchone()["est_price"] == pytest.approx(80_000.0)

    # Without adjustment 80,000 vs 100,000 (-20%) would falsely trigger -20% Catastrophe Stop!
    sell_ok, _ = check_daily_protection_sell(pos, pd.Series({"close": 80_000.0}), config.DEFAULT_STRATEGY_PARAMS)
    assert not sell_ok
    db.close()


def test_split_and_source_mismatch_guard(tmp_path: Path) -> None:
    db = Database(tmp_path / "split_guard.db")
    dates = _make_business_dates(10, "2026-01-05")
    clean_df = _make_ohlcv(dates, [50_000 + i * 200 for i in range(10)])
    # Unadjusted split jump (-40% in 1 bar)
    split_df = _make_ohlcv(dates, [50_000, 50_200, 50_400, 50_600, 30_000, 30_200, 30_400, 30_600, 30_800, 31_000])

    anomalies = detect_price_anomalies(split_df, "PNJ", threshold=0.10)
    assert len(anomalies) == 1 and anomalies[0]["date"] == dates[4] and anomalies[0]["return_pct"] < -40.0

    # fetch_ohlcv rejects split_df even in bootstrap (is_corporate_action=True) and fails over to clean DNSE!
    fetcher = MarketDataFetcher(request_delay=0.0, max_retries=1, retry_base_delay=0.0, sources=["VCI", "DNSE"])
    fetcher._vnstock_available = False
    fetcher._fetch_ohlcv_vci = MagicMock(return_value=split_df)
    fetcher._fetch_ohlcv_dnse = MagicMock(return_value=clean_df)
    df_out, src_out = fetcher.fetch_ohlcv("PNJ", dates[0], dates[-1], db=db, is_corporate_action=True)
    assert src_out == "dnse" and len(detect_price_anomalies(df_out, "PNJ")) == 0

    # Cross-source scale mismatch during incremental sync MUST NOT overwrite price_cache!
    full_dates = _make_business_dates(270, "2025-01-02")
    vci_full = _make_ohlcv(full_dates, [60_000.0] * 270)
    db.upsert_prices("PNJ", vci_full)
    db.set_state("price_source:PNJ", "vci")

    mismatched_dnse = _make_ohlcv(full_dates[-10:], [48_000.0] * 10)  # -20% different scale from DNSE!
    mismatch, ratio, msg = check_source_scale_mismatch(
        vci_full, mismatched_dnse, "PNJ", existing_source="vci", incoming_source="dnse"
    )
    assert mismatch is True and ratio == pytest.approx(0.80) and "SPLIT/SOURCE MISMATCH" in msg

    fetcher2 = MarketDataFetcher(request_delay=0.0, max_retries=1, retry_base_delay=0.0)
    fetcher2.fetch_ohlcv = MagicMock(return_value=(mismatched_dnse, "dnse"))
    fetcher2.sync_prices(db, tickers=["PNJ"])
    # DB price MUST remain untouched at 60,000 (not corrupted by 48,000 from different source)
    cached_after = db.get_prices("PNJ")
    assert float(cached_after["close"].iloc[-1]) == pytest.approx(60_000.0)
    assert any(e["event_type"] == "SPLIT_SOURCE_MISMATCH" for e in db.get_system_events(limit=5))
    assert audit_price_cache(db, tickers=["PNJ"]) == {}
    db.close()


def test_sync_prices_same_source_corporate_action_preserved(tmp_path: Path) -> None:
    db = Database(tmp_path / "rebase.db")
    dates = _make_business_dates(270, "2025-01-02")
    db.upsert_prices("FPT", _make_ohlcv(dates, [100_000.0] * len(dates)))
    db.set_state("price_source:FPT", "vci")
    db.upsert_position(
        {
            "ticker": "FPT", "sector": "Tech", "quantity": 500,
            "entry_price": 100_000.0, "entry_date": dates[250],
            "stop_loss_pct": 0.20, "peak_price": 100_000.0, "last_known_close": 100_000.0,
        }
    )
    fetcher = MarketDataFetcher(request_delay=0.0)
    fetcher.fetch_ohlcv = MagicMock(return_value=(_make_ohlcv(dates[-10:], [80_000.0] * 10), "vci"))
    frames = fetcher.sync_prices(db, tickers=["FPT"])
    assert "FPT" in frames and float(frames["FPT"]["close"].iloc[-1]) == pytest.approx(80_000.0)
    db.close()


def test_data_sanity_guard_and_unit_normalization() -> None:
    raw = pd.DataFrame(
        {
            "date": ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09"],
            "open": [50.0, 50.5, -1.0, 50.0, 51.0],
            "high": [51.0, 51.0, 10.0, 60.0, 50.0],
            "low": [49.5, 50.0, 1.0, 50.0, 49.0],
            "close": [50.0, 50.8, 5.0, 60.0, 50.5],
            "volume": [1000, 1200, 1000, 1000, 1000],
        }
    )
    norm = normalize_ohlcv_units(raw, "VCB")
    assert norm["close"].iloc[0] == pytest.approx(50_000.0)
    clean, warnings = validate_ohlcv_bars(norm, "VCB")
    assert len(clean) == 2 and len(warnings) == 3


# -------------------------------------------------------------------------
# 4. v4.1 Final Q1 Core: Quality, Skip-1M + SMA200, Rank Buffer Top 8, Informational Regime, Black-Swan
# -------------------------------------------------------------------------
def test_v41_quality_filter_no_pe_cap_and_sector_rules() -> None:
    assert check_quality_filter("FRT", "Retail", 60e9, {"roe": 0.14, "pe": 35.0, "debt_to_equity": 1.3})[0]
    bad, reasons = check_quality_filter("HPG", "Steel", 60e9, {"roe": 0.08, "pe": -5.0, "debt_to_equity": 1.8})
    assert not bad and len(reasons) == 3
    assert check_quality_filter("BID", "Banking", 80e9, {"roe": 0.16, "pe": 14.0, "roa": 0.011, "debt_to_equity": 14.0})[0]
    assert not check_quality_filter("VPB", "Banking", 80e9, {"roe": 0.12, "pe": 11.0, "roa": 0.008, "debt_to_equity": 8.0})[0]
    assert not check_quality_filter("FPT", "Tech", 80e9, None)[0]


def test_v41_sector_cap_blocks_third_banking_stock() -> None:
    ranked_list = [
        {"ticker": "CTG", "sector": "Banking", "est_price": 35_000.0, "sma200": 30_000.0, "avg_value_20d": 200e9, "mom_score": 0.45, "rank": 1},
        {"ticker": "FPT", "sector": "Tech", "est_price": 100_000.0, "sma200": 90_000.0, "avg_value_20d": 200e9, "mom_score": 0.35, "rank": 2},
    ]
    selected, notes = select_rotation_buy_candidates(
        ranked_list=ranked_list,
        open_positions=[{"ticker": "VCB", "sector": "Banking"}],
        pending_buy_orders=[{"ticker": "BID", "sector": "Banking", "quantity": 400, "est_price": 45_000.0}],
        nav=100_000_000.0,
        available_cash=60_000_000.0,
        params=config.DEFAULT_STRATEGY_PARAMS,
    )
    tickers = [c["ticker"] for c in selected]
    assert "CTG" not in tickers and "FPT" in tickers
    assert any("Chạm trần ngành Banking" in n for n in notes)


def test_v41_skip1m_momentum_sma200_and_rank_buffer_top8() -> None:
    # Causal formula check: Close[T-21] / Close[T-147] - 1
    assert compute_skip_momentum(130_000.0, 100_000.0) == pytest.approx(0.30)

    dates = _make_business_dates(210, "2025-01-02")
    closes = [10_000.0] * 210
    closes[209 - 21 - 126] = 20_000.0  # T - 147
    closes[209 - 21] = 26_000.0        # T - 21 -> +30%
    ind = compute_indicators(_make_ohlcv(dates, closes), skip_days=21, lookback_days=126)
    assert float(ind["mom_score"].iloc[-1]) == pytest.approx(0.30)

    # Trend + Momentum gate: requires Close > SMA200 AND mom_score > 0
    assert check_trend_and_momentum(_make_q1_row(close=50_000, sma200=45_000, mom_score=0.10))[0]
    assert not check_trend_and_momentum(_make_q1_row(close=44_000, sma200=45_000, mom_score=0.20))[0]
    assert not check_trend_and_momentum(_make_q1_row(close=50_000, sma200=45_000, mom_score=-0.05))[0]

    # Rank Buffer Top 8: Rank #8 KEPT; Rank #9 SOLD; Close <= SMA200 SOLD
    tickers_10 = config.WATCHLIST[:10]
    ind_map = {t: _make_q1_row(close=40_000.0, mom_score=0.50 - i * 0.04) for i, t in enumerate(tickers_10)}
    below200_t = config.WATCHLIST[10]
    ind_map[below200_t] = _make_q1_row(close=35_000.0, sma200=40_000.0, mom_score=0.25)

    ranked_list, ranked_by_ticker, _ = rank_momentum_universe(
        latest_indicators=ind_map, fundamentals_map={}, params=config.DEFAULT_STRATEGY_PARAMS, use_fundamentals=False
    )
    assert len(ranked_list) == 10
    assert ranked_by_ticker[tickers_10[7]]["rank"] == 8
    assert ranked_by_ticker[tickers_10[8]]["rank"] == 9
    assert below200_t not in ranked_by_ticker

    d10 = _make_business_dates(10, "2026-01-05")
    open_positions = [
        {"ticker": tickers_10[7], "sector": config.SECTOR_MAP[tickers_10[7]], "entry_date": d10[0], "quantity": 500, "last_known_close": 40_000.0},
        {"ticker": tickers_10[8], "sector": config.SECTOR_MAP[tickers_10[8]], "entry_date": d10[0], "quantity": 500, "last_known_close": 40_000.0},
        {"ticker": below200_t, "sector": config.SECTOR_MAP[below200_t], "entry_date": d10[0], "quantity": 500, "last_known_close": 35_000.0},
    ]
    to_sell = evaluate_rebalance_sells(open_positions, ranked_by_ticker, set(), d10[5], d10, config.DEFAULT_STRATEGY_PARAMS)
    sold = {x["ticker"]: x["reason"] for x in to_sell}
    assert tickers_10[7] not in sold  # Rank #8 KEPT by Top-8 buffer!
    assert tickers_10[8] in sold and "REBALANCE_DROP_RANK" in sold[tickers_10[8]]
    assert below200_t in sold and "REBALANCE_SMA200" in sold[below200_t]


def test_v41_informational_regime_never_locks_buys_or_forces_sells() -> None:
    dates = _make_business_dates(220, "2025-01-02")
    # Falling VNINDEX (< SMA200) + weak breadth (3/25 = 12%)
    vni_down = _make_ohlcv(dates, list(np.linspace(1400, 1100, 220)))
    ind_weak = {t: pd.Series({"close": 110.0 if i < 3 else 90.0, "sma50": 100.0}) for i, t in enumerate(config.WATCHLIST)}
    reg = classify_market_regime(vni_down, latest_indicators=ind_weak)
    assert reg.regime == "DOWNTREND" and reg.vni_above_sma200 is False
    assert reg.breadth_above_sma50 == 3 and reg.breadth_total == 25
    # Informational only: NEVER locks max_positions to 0!
    assert reg.max_positions == 4 and reg.max_weight == pytest.approx(0.25)

    reg2 = apply_breadth_filter(reg, 2, 25)
    assert reg2.max_positions == 4

    # Qualifying stock above SMA200 is STILL selected despite VNINDEX < SMA200
    selected, _ = select_rotation_buy_candidates(
        ranked_list=[{"ticker": "STB", "sector": "Banking", "est_price": 35_000.0, "sma200": 30_000.0, "avg_value_20d": 150e9, "mom_score": 0.42, "rank": 1}],
        open_positions=[],
        pending_buy_orders=[],
        nav=100_000_000.0,
        available_cash=100_000_000.0,
        params=config.DEFAULT_STRATEGY_PARAMS,
    )
    assert len(selected) == 1 and selected[0]["ticker"] == "STB"


def test_v41_black_swan_catastrophe_20pct_ai_red_flag_and_no_trailing_stop() -> None:
    params = config.DEFAULT_STRATEGY_PARAMS  # catastrophe_stop_pct = 0.20

    # 1) Catastrophe Stop: -18% holds; -20.5% triggers CATASTROPHE_STOP
    pos_loss = {"ticker": "PNJ", "entry_price": 100_000.0, "stop_loss_pct": 0.20, "peak_price": 102_000.0}
    assert not check_daily_protection_sell(pos_loss, pd.Series({"close": 82_000.0}), params)[0]
    ok_cat, r_cat = check_daily_protection_sell(pos_loss, pd.Series({"close": 79_500.0}), params)
    assert ok_cat and "CATASTROPHE_STOP" in r_cat

    # 2) NO short-term Trailing Stop in v4.1: peak +40% pulling back -15% stays held until monthly rebalance
    pos_win = {"ticker": "STB", "entry_price": 100_000.0, "stop_loss_pct": 0.20, "peak_price": 140_000.0}
    assert not check_daily_protection_sell(pos_win, pd.Series({"close": 119_000.0}), params)[0]

    # 3) Gemini AI RED_FLAG: risk_score 7 holds; risk_score 8 triggers AI_RED_FLAG
    assert not check_daily_protection_sell(pos_win, pd.Series({"close": 119_000.0}), params, ai_risk={"status": "RED_FLAG", "risk_score": 7, "summary_vi": "Warn"})[0]
    ok_ai, r_ai = check_daily_protection_sell(pos_win, pd.Series({"close": 119_000.0}), params, ai_risk={"status": "RED_FLAG", "risk_score": 8, "summary_vi": "Khởi tố"})
    assert ok_ai and "AI_RED_FLAG" in r_ai


def test_v41_drawdown_warning_20pct_is_informational_and_never_locks_buying(tmp_path: Path) -> None:
    db = Database(tmp_path / "dd_warn.db")
    dates = _make_business_dates(220, "2025-01-02")
    db.upsert_prices(config.BENCHMARK_TICKER, _make_ohlcv(dates, list(np.linspace(1300, 1150, 220))))
    for t in config.WATCHLIST[:5]:
        db.upsert_prices(t, _make_ohlcv(dates, list(np.linspace(25_000, 38_000, 220)), volumes=[3_000_000.0] * 220))
        db.upsert_fundamentals(t, [_make_quality_fundamentals(config.SECTOR_MAP[t])])

    # NAV = 79M vs Peak 100M (-21% DD >= 20%)
    db.set_cash(79_000_000.0)
    oid_keep = db.add_pending_order(
        {
            "created_date": dates[-1], "ticker": "HPG", "sector": "Steel", "side": "BUY",
            "quantity": 200, "est_price": 30_000.0, "stop_loss_pct": 0.20, "reason": "Q1_TOP#1",
        }
    )

    broker = PaperBroker(db=db, ai_brake=GeminiAIBrake(api_key=""))
    res = broker.run_daily_session(trade_date=dates[-1], dry_run=True, sync_market=False, use_fundamentals=True)
    assert res["drawdown_warning_active"] is True
    assert res["drawdown_warning_triggered"] is True
    assert any("DRAWDOWN_WARNING" in a for a in res["alerts"])
    assert any(e["event_type"] == "DRAWDOWN_WARNING" for e in db.get_system_events(limit=10))
    # Pending BUY MUST NOT be cancelled, and new BUYs are STILL allowed!
    assert db.conn.execute("SELECT status FROM pending_orders WHERE id=?", (oid_keep,)).fetchone()["status"] == "PENDING"
    assert len(res["new_buy_orders"]) >= 1
    db.close()


# -------------------------------------------------------------------------
# 5. End-to-End Two-Beat Monthly Rotation Without Margin (PaperBroker + Backtester)
# -------------------------------------------------------------------------
def test_v41_two_beat_monthly_rotation_no_margin_and_ai_priority(tmp_path: Path) -> None:
    db = Database(tmp_path / "rot41.db")
    dates = _make_business_dates(240, "2025-01-02")
    rebal_idx = next(i for i in range(200, 232) if dates[i][:7] != dates[i - 1][:7])
    assert get_month_session_number(dates[rebal_idx], dates) == 1
    assert get_month_session_number(dates[rebal_idx + 1], dates) == 2

    # Even if VNINDEX is falling (< SMA200), Q1 STILL rotates cleanly into Close > SMA200 leaders!
    db.upsert_prices(config.BENCHMARK_TICKER, _make_ohlcv(dates, list(np.linspace(1400, 1200, len(dates)))))

    slopes = {
        "VCB": 1.60, "FPT": 1.55, "MWG": 1.50, "HPG": 1.45, "GAS": 1.40,
        "SSI": 1.35, "DGC": 1.30, "GMD": 1.25, "PNJ": 1.20, "MBB": 1.15,
    }
    for t in config.WATCHLIST:
        if t in slopes:
            cls = list(np.linspace(30_000.0, 30_000.0 * slopes[t], len(dates)))
        elif t == "REE":
            # REE falls below SMA200 by rebalance date -> dropped on Day 1
            cls = list(np.linspace(40_000.0, 48_000.0, 140)) + list(np.linspace(48_000.0, 36_000.0, len(dates) - 140))
        else:
            cls = list(np.linspace(35_000.0, 28_000.0, len(dates)))
        db.upsert_prices(t, _make_ohlcv(dates, cls, volumes=[3_000_000.0] * len(dates)))
        db.upsert_fundamentals(t, [_make_quality_fundamentals(config.SECTOR_MAP[t])])

    db.set_cash(2_000_000.0)
    db.set_state("initial_deployed", "1")
    for t in ["VCB", "FPT", "MWG", "REE"]:
        p_entry = float(db.get_prices(t).iloc[rebal_idx - 20]["close"])
        qty = int((24_500_000.0 // (p_entry * 100)) * 100)
        db.upsert_position(
            {
                "ticker": t, "sector": config.SECTOR_MAP[t], "quantity": qty,
                "entry_price": p_entry, "entry_date": dates[rebal_idx - 20],
                "stop_loss_pct": 0.20, "peak_price": p_entry, "last_known_close": p_entry,
            }
        )

    ai_calls: list[str] = []
    mock_brake = GeminiAIBrake(api_key="fake")
    mock_brake.scan_portfolio_batch = MagicMock(return_value=({}, None))

    def _eval_buy(ticker: str, sector: str, context: dict[str, Any], lessons: Any = None, dry_run: bool = False) -> TickerRiskAssessment:
        ai_calls.append(ticker)
        if ticker == "HPG":
            return TickerRiskAssessment(ticker=ticker, status="RED_FLAG", risk_score=9, red_flags_detected=["Block"], summary_vi="Chặn")
        return TickerRiskAssessment(ticker=ticker, status="SAFE", risk_score=2, red_flags_detected=[], summary_vi="OK")

    mock_brake.evaluate_buy_candidate = MagicMock(side_effect=_eval_buy)
    broker = PaperBroker(db=db, ai_brake=mock_brake)

    # Beat 1 (Day 1): REE fails Close > SMA200 -> SELL emitted; 4 positions still open -> ZERO BUYs (no margin)
    r1 = broker.run_daily_session(trade_date=dates[rebal_idx], dry_run=True, sync_market=False, use_fundamentals=True)
    assert r1["is_rebalance_day"] is True
    assert [s["ticker"] for s in r1["new_sell_orders"]] == ["REE"]
    assert r1["new_buy_orders"] == []
    assert db.get_cash() >= 0.0

    # Beat 2 (Day 2): Morning REE SELL fills -> cash returns -> AI Brake evaluates HPG then GAS in Skip-1M DESC order
    r2 = broker.run_daily_session(trade_date=dates[rebal_idx + 1], dry_run=True, sync_market=False, use_fundamentals=True)
    assert any(tr["side"] == "SELL" and tr["ticker"] == "REE" for tr in r2["filled_trades"])
    assert db.get_cash() > 15_000_000.0
    assert ai_calls == ["HPG", "GAS"]
    assert [b["ticker"] for b in r2["new_buy_orders"]] == ["GAS"]

    # Day 3 morning: GAS BUY fills cleanly with 0% margin
    r3 = broker.run_daily_session(trade_date=dates[rebal_idx + 2], dry_run=True, sync_market=False, use_fundamentals=True)
    assert any(tr["side"] == "BUY" and tr["ticker"] == "GAS" for tr in r3["filled_trades"])
    assert db.get_cash() >= 0.0 and len(db.get_positions()) == 4
    assert db.get_position("GAS") is not None and db.get_position("REE") is None

    # Confirm backtester runs with dynamic (skip_days, lookback_days) inside PARAM_BOUNDS with 0% margin
    bt = run_backtest(
        price_data=db.get_all_prices(),
        fundamentals_pit=db.get_all_fundamentals(),
        params={"rank_buffer": 8, "skip_days": 15, "lookback_days": 105, "catastrophe_stop_pct": 0.20},
        start_date=dates[200],
        end_date=dates[-1],
        use_fundamentals=True,
    )
    assert bt.trading_days > 0 and bt.rebalance_months >= 1
    assert all(row["cash"] >= -1e-6 for row in bt.nav_curve)
    db.close()


# -------------------------------------------------------------------------
# 6. Idempotency, Missing BCTC Guard, AI Fail-Safe, Post-Mortem 15-Lesson Cap
# -------------------------------------------------------------------------
def test_holiday_idempotency(tmp_path: Path) -> None:
    db = Database(tmp_path / "hol.db")
    db.set_state("last_processed_date", "2026-12-18")
    db.set_cash(88_888_888.0)

    fetcher = MagicMock()
    fetcher.get_latest_vnindex_date.return_value = "2026-12-18"
    broker = PaperBroker(db=db, fetcher=fetcher, ai_brake=GeminiAIBrake(api_key=""))
    res = broker.run_daily_session(dry_run=False, sync_market=True)
    assert res["status"] == "SKIPPED_HOLIDAY"
    fetcher.sync_prices.assert_not_called()
    assert db.get_cash() == pytest.approx(88_888_888.0)
    db.close()


def test_live_paper_broker_does_not_bypass_missing_fundamentals(tmp_path: Path) -> None:
    db = Database(tmp_path / "nofund.db")
    dates = _make_business_dates(220, "2025-01-02")
    db.upsert_prices(config.BENCHMARK_TICKER, _make_ohlcv(dates, list(np.linspace(1200, 1450, 220))))
    for t in config.WATCHLIST[:12]:
        db.upsert_prices(t, _make_ohlcv(dates, list(np.linspace(24_000, 36_000, 220)), volumes=[3_000_000.0] * 220))
    broker = PaperBroker(db=db, ai_brake=GeminiAIBrake(api_key=""))
    res = broker.run_daily_session(trade_date=dates[-1], dry_run=True, sync_market=False, use_fundamentals=True)
    assert res["new_buy_orders"] == []
    assert any("QUAL_FAIL" in n or "Thiếu dữ liệu BCTC" in n for n in res["screen_notes"])
    db.close()


def test_ai_brake_fail_safe_and_high_risk_override() -> None:
    brake_no_key = GeminiAIBrake(api_key="")
    res_buy = brake_no_key.evaluate_buy_candidate("HPG", "Steel", {"price": 26_000}, dry_run=False)
    assert res_buy.status == "RED_FLAG" and res_buy.risk_score == 10

    res_mock = brake_no_key.evaluate_buy_candidate("HPG", "Steel", {"price": 26_000}, dry_run=True)
    assert res_mock.status == "SAFE" and "[MOCK]" in res_mock.summary_vi

    brake_err = GeminiAIBrake(api_key="fake-key")
    brake_err._call_gemini = MagicMock(side_effect=RuntimeError("429 quota exceeded"))
    assert brake_err.evaluate_buy_candidate("FPT", "Tech", {"price": 120_000}, dry_run=False).status == "RED_FLAG"
    assessments, warn = brake_err.scan_portfolio_batch([{"ticker": "FPT"}], dry_run=False)
    assert assessments == {} and warn is not None

    brake_hi = GeminiAIBrake(api_key="fake-key")
    brake_hi._call_gemini = MagicMock(
        return_value='{"ticker":"VCB","status":"SAFE","risk_score":9,"red_flags_detected":["Audit warning"],"summary_vi":"Risky"}'
    )
    assert brake_hi.evaluate_buy_candidate("VCB", "Banking", {"price": 50_000}, dry_run=False).status == "RED_FLAG"

    parsed = extract_json_from_text(
        'Note {ignore me}: ```json\n{"ticker":"VCB","status":"SAFE","risk_score":2,"red_flags_detected":[],"summary_vi":"OK"}\n```'
    )
    assert TickerRiskAssessment.model_validate(parsed).status == "SAFE"


def test_post_mortem_crash_skip_and_15_lesson_cap(tmp_path: Path) -> None:
    db = Database(tmp_path / "pm.db")
    skipped = analyze_closed_trade(
        db=db,
        trade={"ticker": "HPG", "sector": "Steel", "realized_pnl_pct": -7.5, "holding_days": 5, "date": "2026-05-01"},
        regime_info={"regime": "DOWNTREND", "vnindex_period_return_pct": -8.2},
        ai_brake=GeminiAIBrake(api_key="fake"),
    )
    assert skipped is not None and skipped["has_lesson"] is False

    for i in range(22):
        db.add_lesson("HPG", "Steel", f"Bài học số {i} về quản trị rủi ro momentum", weight=(i % 5) + 1)
    rep = compress_lessons(db, ai_brake=GeminiAIBrake(api_key=""), max_lessons=15, dry_run=False)
    assert rep["before"] == 22 and rep["after"] == 15 and len(db.get_active_lessons()) == 15
    db.close()


# -------------------------------------------------------------------------
# 7. Walk-Forward Gate, Stitched OOS MaxDD, Auto-Rollback, & Legacy DB Migration
# -------------------------------------------------------------------------
def test_walk_forward_promotion_gate_and_stitched_mdd() -> None:
    champ = {"return_pct": 5.0, "max_dd_pct": 5.0, "profit_factor": 1.35, "closed_trades": 8, "return_over_mdd": 1.0}
    good_chall = {"return_pct": 8.0, "max_dd_pct": 6.0, "profit_factor": 1.55, "closed_trades": 9, "return_over_mdd": 1.33}
    assert check_promotion_gate(good_chall, champ) == (True, [])

    weak_chall = {"return_pct": 4.0, "max_dd_pct": 14.0, "profit_factor": 1.15, "closed_trades": 4, "return_over_mdd": 0.28}
    ok2, fails2 = check_promotion_gate(weak_chall, champ)
    assert not ok2 and len(fails2) >= 4

    def _dummy_res(ret_pct: float, curve: list[float]) -> BacktestResult:
        return BacktestResult(
            start_date="2026-01-01", end_date="2026-03-31", trading_days=len(curve),
            initial_capital=100.0, final_nav=curve[-1], total_return_pct=ret_pct,
            vnindex_return_pct=0.0, alpha_pct=ret_pct, sharpe_ratio=0.0, sortino_ratio=0.0,
            calmar_ratio=0.0, max_drawdown_pct=abs(ret_pct), vnindex_max_drawdown_pct=0.0,
            profit_factor=0.5, win_rate_pct=0.0, payoff_ratio=0.0, closed_trades=2,
            total_fees_vnd=0.0, total_taxes_vnd=0.0, total_slippage_vnd=0.0, total_costs_vnd=0.0,
            kill_switch_triggers=0, pit_mode="PIT_45D", pit_note="",
            nav_curve=[{"date": f"2026-01-{i+1:02d}", "nav": v} for i, v in enumerate(curve)],
            trades=[{"side": "SELL", "realized_pnl_vnd": ret_pct}],
        )

    agg = _aggregate_oos([
        _dummy_res(-10.0, [100.0, 95.0, 90.0]),
        _dummy_res(-5.0, [100.0, 97.0, 95.0]),
        _dummy_res(-3.0, [100.0, 98.0, 97.0]),
    ])
    assert agg["return_pct"] < -17.0 and agg["max_dd_pct"] >= abs(agg["return_pct"]) - 0.05


def test_auto_rollback_triggers_only_when_bot_underperforms(tmp_path: Path) -> None:
    db = Database(tmp_path / "rb.db")
    pfile = tmp_path / "strategy_params.json"
    v2_params = {**config.DEFAULT_STRATEGY_PARAMS, "rank_buffer": 9}
    config.save_strategy_params({"version": "v2", **v2_params}, path=pfile)
    db.register_param_version(
        version="v2", params=v2_params, promotion_notes="Test v2",
        baseline_nav=100_000_000.0, baseline_vnindex=1300.0,
    )
    assert check_auto_rollback(db, 91_000_000.0, 1222.0, "2026-07-01", params_path=pfile) is None
    rb = check_auto_rollback(db, 91_000_000.0, 1274.0, "2026-07-02", params_path=pfile)
    assert rb is not None and rb["from_version"] == "v2" and rb["to_version"] == "v1"
    assert config.load_strategy_params(pfile)["version"] == "v1"
    db.close()


def test_sqlite_migration_legacy_v40_db(tmp_path: Path) -> None:
    legacy_path = tmp_path / "legacy_v40.db"
    conn = sqlite3.connect(str(legacy_path))
    conn.executescript(
        """
        CREATE TABLE pending_orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_date TEXT NOT NULL, ticker TEXT NOT NULL, sector TEXT NOT NULL,
            side TEXT NOT NULL, quantity INTEGER NOT NULL, est_price REAL NOT NULL,
            stop_loss_pct REAL, reason TEXT NOT NULL, ai_risk_score INTEGER,
            ai_summary TEXT, status TEXT NOT NULL DEFAULT 'PENDING',
            defer_count INTEGER NOT NULL DEFAULT 0, resolved_date TEXT,
            fill_price REAL, updated_at TEXT NOT NULL
        );
        CREATE TABLE param_versions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            version TEXT UNIQUE NOT NULL, created_at TEXT NOT NULL,
            params_json TEXT NOT NULL, is_active INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL, promotion_notes TEXT,
            baseline_nav REAL, baseline_vnindex REAL,
            oos_return_pct REAL, oos_max_dd_pct REAL, oos_profit_factor REAL
        );
        """
    )
    conn.execute(
        "INSERT INTO param_versions (version, created_at, params_json, is_active, status) "
        "VALUES ('v1', '2026-01-01', ?, 1, 'ACTIVE')",
        (json.dumps({"mom_weight_3m": 0.5, "rank_buffer": 7, "catastrophe_stop_pct": 0.15, "breadth_threshold": 0.35}),),
    )
    conn.commit()
    conn.close()

    migrated = Database(legacy_path)
    po_cols = {r["name"] for r in migrated.conn.execute("PRAGMA table_info(pending_orders)").fetchall()}
    pos_cols = {r["name"] for r in migrated.conn.execute("PRAGMA table_info(positions)").fetchall()}
    assert "mom_score" in po_cols and "mom_score" in pos_cols
    v1 = migrated.get_active_param_version()
    assert v1 is not None
    config.validate_strategy_params(json.loads(v1["params_json"]))
    migrated.close()


# -------------------------------------------------------------------------
# 8. All 5 Evaluator States, vnstock Failover, Telegram Crash Alert, Dashboard
# -------------------------------------------------------------------------
def _build_nav_rows(n: int, bot_daily_rets: list[float], vni_daily_rets: list[float], regime: str = "UPTREND") -> list[dict[str, Any]]:
    dates = _make_business_dates(n, "2026-01-02")
    nav = 100_000_000.0
    vni = 1300.0
    rows: list[dict[str, Any]] = []
    for i, d in enumerate(dates):
        if i > 0:
            nav *= 1.0 + bot_daily_rets[(i - 1) % len(bot_daily_rets)]
            vni *= 1.0 + vni_daily_rets[(i - 1) % len(vni_daily_rets)]
        rows.append({"date": d, "nav": nav, "vnindex_close": vni, "regime": regime})
    return rows


def test_evaluator_all_5_states() -> None:
    res_col = evaluate_readiness(
        nav_rows=_build_nav_rows(25, [0.002], [0.001]),
        closed_trades=[], kill_switch_triggers=0, integrity_errors=0, backtest_return_pct=5.0,
    )
    assert res_col.status == "COLLECTING" and res_col.color == "blue" and "25/60" in res_col.badge_text

    green_trades = [
        {"realized_pnl_vnd": 2_200_000.0}, {"realized_pnl_vnd": 2_100_000.0},
        {"realized_pnl_vnd": 2_000_000.0}, {"realized_pnl_vnd": 2_300_000.0},
        {"realized_pnl_vnd": 2_000_000.0}, {"realized_pnl_vnd": -1_000_000.0},
        {"realized_pnl_vnd": -1_000_000.0}, {"realized_pnl_vnd": -900_000.0},
    ]
    green_nav = _build_nav_rows(60, [0.003, 0.002, 0.004, -0.001, 0.002], [0.001, 0.0005, 0.001, -0.001, 0.0005])
    green_ret = (green_nav[-1]["nav"] / green_nav[0]["nav"] - 1.0) * 100.0
    res_green = evaluate_readiness(
        nav_rows=green_nav, closed_trades=green_trades, kill_switch_triggers=0,
        integrity_errors=0, latest_regime="UPTREND", backtest_return_pct=green_ret - 0.5,
    )
    assert res_green.status == "GREEN" and res_green.color == "green"

    bear_nav = _build_nav_rows(60, [-0.0002, 0.0001], [-0.0022, -0.0018], regime="DOWNTREND")
    res_bear_def = evaluate_readiness(
        nav_rows=bear_nav, closed_trades=[{"realized_pnl_vnd": -200_000.0}],
        kill_switch_triggers=0, integrity_errors=0, latest_regime="DOWNTREND", backtest_return_pct=-2.0,
    )
    assert res_bear_def.status == "YELLOW_BEAR_DEFENSIVE" and res_bear_def.color == "yellow"

    yellow_trades = [
        {"realized_pnl_vnd": 1_200_000.0}, {"realized_pnl_vnd": 1_200_000.0},
        {"realized_pnl_vnd": 1_200_000.0}, {"realized_pnl_vnd": 1_200_000.0},
        {"realized_pnl_vnd": -900_000.0}, {"realized_pnl_vnd": -900_000.0},
        {"realized_pnl_vnd": -900_000.0}, {"realized_pnl_vnd": -900_000.0},
    ]
    yellow_nav = _build_nav_rows(60, [0.001, -0.0008, 0.001, -0.0006], [0.0002, -0.0001], regime="UPTREND")
    res_yellow = evaluate_readiness(
        nav_rows=yellow_nav, closed_trades=yellow_trades, kill_switch_triggers=0,
        integrity_errors=0, latest_regime="UPTREND", backtest_return_pct=15.0,
    )
    assert res_yellow.status == "YELLOW" and res_yellow.color == "yellow"

    res_red = evaluate_readiness(
        nav_rows=_build_nav_rows(60, [-0.001, 0.0005], [0.0015, 0.0005], regime="UPTREND"),
        closed_trades=[{"realized_pnl_vnd": -1_000_000.0}] * 3,
        drawdown_warnings=1, integrity_errors=0, latest_regime="UPTREND", backtest_return_pct=8.0,
    )
    assert res_red.status == "RED" and res_red.color == "red"

    # Low-turnover v4.1 monthly rotation: 60 sessions spanning 3 months, only 1 closed trade, strong curve -> YELLOW (NOT false RED!)
    res_low_turn = evaluate_readiness(
        nav_rows=green_nav,
        closed_trades=[{"realized_pnl_vnd": 3_000_000.0}],
        drawdown_warnings=0, integrity_errors=0, latest_regime="UPTREND", backtest_return_pct=green_ret - 0.5,
    )
    assert res_low_turn.status == "YELLOW" and res_low_turn.color == "yellow"
    assert all(g.passed for g in res_low_turn.gates)

    # Monthly v4.1 with just 2 strong closed trades and MaxDD < 15% can reach GREEN!
    res_green_2 = evaluate_readiness(
        nav_rows=green_nav,
        closed_trades=[{"realized_pnl_vnd": 5_000_000.0}, {"realized_pnl_vnd": 4_000_000.0}],
        drawdown_warnings=0, integrity_errors=0, latest_regime="UPTREND", backtest_return_pct=green_ret - 0.5,
    )
    assert res_green_2.status == "GREEN" and res_green_2.color == "green"


def test_data_fetcher_failover_on_error_429_and_sanity_failure(tmp_path: Path) -> None:
    db = Database(tmp_path / "failover.db")
    dates = _make_business_dates(5, "2026-01-05")
    good_df = _make_ohlcv(dates, [50_000, 50_500, 51_000, 51_200, 51_500])
    corrupt_df = _make_ohlcv(dates, [50_000, 50_500, 51_000, 51_200, 72_000])

    fetcher = MarketDataFetcher(request_delay=0.0, max_retries=2, retry_base_delay=0.0, sources=["VCI", "DNSE"])
    fetcher._vnstock_available = False
    fetcher._fetch_ohlcv_vci = MagicMock(side_effect=RuntimeError("HTTP 429 Too Many Requests"))
    fetcher._fetch_ohlcv_dnse = MagicMock(return_value=good_df)
    df_a, src_a = fetcher.fetch_ohlcv("VCB", dates[0], dates[-1], db=db)
    assert src_a == "dnse" and len(df_a) == 5
    assert any(e["event_type"] == "DATA_SOURCE_FAILOVER" for e in db.get_system_events(limit=10))

    fetcher2 = MarketDataFetcher(request_delay=0.0, max_retries=1, retry_base_delay=0.0, sources=["VCI", "SSI"])
    fetcher2._vnstock_available = False
    fetcher2._fetch_ohlcv_vci = MagicMock(return_value=corrupt_df)
    fetcher2._fetch_ohlcv_ssi = MagicMock(return_value=good_df)
    df_b, src_b = fetcher2.fetch_ohlcv("VCB", dates[0], dates[-1], db=db)
    assert src_b == "ssi" and float(df_b["close"].iloc[-1]) == pytest.approx(51_500.0)
    db.close()


def test_crash_alert_sent_and_exception_reraised_for_monitored_modes() -> None:
    tb_sample = "\n".join([f"  File 'x.py', line {i}, in fn_{i}" for i in range(1, 10)] + ["RuntimeError: Boom"])
    msg = format_crash_alert("paper", RuntimeError("Boom"), tb_sample)
    assert "[CRASH ALERT]" in msg and "Mode: paper" in msg and "+07:00" in msg
    assert "line 9" in msg and "line 1" not in msg

    for mode in ("paper", "review", "optimize"):
        sent: list[str] = []

        def _fake_send(mode: str, exc: BaseException, tb_str: str | None = None, dry_run: bool = False) -> tuple[str, bool]:
            formatted = format_crash_alert(mode, exc, tb_str or "")
            sent.append(formatted)
            return formatted, True

        args = argparse.Namespace(mode=mode, days=365, dry_run=False)
        with patch.object(cli_main, "_dispatch_mode", side_effect=RuntimeError(f"Crash in {mode}")), \
             patch.object(cli_main, "send_crash_alert", side_effect=_fake_send):
            with pytest.raises(RuntimeError, match=f"Crash in {mode}"):
                cli_main.run_cli_mode(args)
        assert len(sent) == 1 and "[CRASH ALERT]" in sent[0]


def test_dashboard_renders_v41_fields(tmp_path: Path) -> None:
    db = Database(tmp_path / "dash.db")
    db.set_state("latest_regime", "DOWNTREND")
    db.set_state("last_rebalance_date", "2026-08-03")
    db.set_state("latest_breadth_above", "14")
    db.set_state("latest_breadth_total", "25")
    db.set_state("latest_breadth_pct", "56.0")
    db.set_state("drawdown_warning_active", "1")
    db.upsert_position(
        {
            "ticker": "STB", "sector": "Banking", "quantity": 500,
            "entry_price": 40_000.0, "entry_date": "2026-08-04",
            "stop_loss_pct": 0.20, "peak_price": 45_000.0,
            "last_known_close": 44_000.0, "mom_score": 0.38,
        }
    )
    ev = evaluate_readiness(db=db)
    out_html = tmp_path / "index.html"
    render_dashboard_html(db=db, evaluation=ev, output_path=out_html)
    text = out_html.read_text(encoding="utf-8")
    assert "v4.1 Final" in text and "DOWNTREND" in text and "14/25" in text
    assert "2026-08-03" in text and "DRAWDOWN WARNING" in text and "+38.0%" in text
    db.close()


def test_split_db_migration_bctc_30d_refresh_and_self_improve_telegram(tmp_path: Path) -> None:
    # 1) Legacy single-file DB containing price_cache & fundamental_cache auto-migrates to sibling cache DB
    legacy_db = tmp_path / "portfolio.db"
    cache_db = tmp_path / "market_cache.db"
    conn = sqlite3.connect(str(legacy_db))
    conn.executescript(
        """
        CREATE TABLE price_cache (
            ticker TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, updated_at TEXT,
            PRIMARY KEY (ticker, date)
        );
        CREATE TABLE fundamental_cache (
            ticker TEXT, report_date TEXT, available_date TEXT, period_type TEXT,
            roe REAL, pe REAL, pb REAL, roa REAL, debt_to_equity REAL, cfo_ttm REAL, raw_json TEXT, updated_at TEXT,
            PRIMARY KEY (ticker, report_date)
        );
        """
    )
    conn.execute(
        "INSERT INTO price_cache VALUES ('VCB','2026-01-05',50000,51000,49000,50500,1000000,'2026-01-05')"
    )
    conn.execute(
        "INSERT INTO fundamental_cache VALUES ('VCB','2025-09-30','2025-11-14','QUARTER',0.18,12.0,2.0,0.015,8.0,1e12,'{}','2026-01-05')"
    )
    conn.commit()
    conn.close()

    db = Database(legacy_db, cache_db_path=cache_db)
    assert cache_db.exists()
    assert db.get_price_count("VCB") == 1
    assert db.get_latest_fundamental_pit("VCB", "2026-01-05") is not None
    # Verify price_cache & fundamental_cache were dropped from portfolio.db
    port_tables = {
        r["name"] for r in db.conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    assert "price_cache" not in port_tables and "fundamental_cache" not in port_tables

    # 2) 30-day BCTC auto-refresh check
    for t in config.WATCHLIST:
        db.upsert_fundamentals(
            t,
            [
                {
                    "report_date": f"2025-0{q*3}-28", "available_date": f"2025-0{q*3}-28",
                    "roe": 0.16, "pe": 12.0, "roa": 0.015, "debt_to_equity": 0.6,
                }
                for q in (1, 2, 3)
            ] + [
                {"report_date": "2025-12-31", "available_date": "2026-02-14", "roe": 0.16, "pe": 12.0, "roa": 0.015, "debt_to_equity": 0.6}
            ],
        )
    fetcher = MagicMock()
    recent_date = (config.now_vn().date() - timedelta(days=5)).isoformat()
    db.set_cache_meta("last_fundamentals_sync_date", recent_date)
    refreshed_recent = cli_main._sync_fundamentals_if_due(db, fetcher)
    assert refreshed_recent == []
    fetcher.sync_fundamentals.assert_not_called()

    stale_date = (config.now_vn().date() - timedelta(days=31)).isoformat()
    db.set_cache_meta("last_fundamentals_sync_date", stale_date)
    refreshed_stale = cli_main._sync_fundamentals_if_due(db, fetcher)
    assert len(refreshed_stale) == len(config.WATCHLIST)
    fetcher.sync_fundamentals.assert_called_once_with(db, tickers=config.WATCHLIST)
    db.close()

    # 3) Review & Optimize Telegram message formatting
    rev_msg = format_review_telegram({"before": 18, "after": 15, "method": "GEMINI_MERGE"})
    assert "18 → 15" in rev_msg and "GEMINI_MERGE" in rev_msg

    opt_msg = format_optimize_telegram(
        {
            "decision": "KEEP CHAMPION",
            "folds": [{"fold": 1}],
            "grid_size": 36,
            "pit_mode": "PIT_45D",
            "champion_oos": {"return_pct": 4.2, "max_dd_pct": 5.1, "profit_factor": 1.45},
            "challenger_oos": {"return_pct": 3.8, "max_dd_pct": 6.0, "profit_factor": 1.32},
            "reason": "Champion vẫn vượt trội",
        }
    )
    assert "KEEP CHAMPION" in opt_msg and "Champion OOS" in opt_msg and "Challenger OOS" in opt_msg


def test_fundamentals_simplize_parsing_and_multi_source_failover(tmp_path: Path) -> None:
    db = Database(tmp_path / "fund_fo.db")

    # 1) Simplize parser maps op17/op18/op34/op1/op2 and derives P/E = P/B / ROE when op1 is null
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "status": 200,
        "data": {
            "items": [
                {
                    "periodDateName": "Q3/2026",
                    "op1": None,
                    "op2": 1.60,
                    "op17": 20.0,
                    "op18": 2.0,
                    "op34": 800.0,
                },
                {
                    "periodDateName": "Q2/2026",
                    "op1": 9.5,
                    "op2": 1.50,
                    "op17": 18.0,
                    "op18": 1.8,
                    "op34": 820.0,
                },
            ]
        },
    }
    fetcher = MarketDataFetcher(request_delay=0.0, max_retries=1, retry_base_delay=0.0)
    fetcher.session.get = MagicMock(return_value=mock_resp)
    recs = fetcher.fetch_fundamentals_simplize("ACB", size=4)
    assert len(recs) == 2
    assert recs[0]["report_date"] == "2026-09-30"
    assert recs[0]["available_date"] == "2026-11-14"
    assert recs[0]["roe"] == pytest.approx(0.20)
    assert recs[0]["roa"] == pytest.approx(0.02)
    assert recs[0]["debt_to_equity"] == pytest.approx(8.0)
    assert recs[0]["pe"] == pytest.approx(8.0)  # 1.60 / 0.20 fallback!
    assert recs[1]["pe"] == pytest.approx(9.5)

    # 2) Multi-source failover: Simplize fails -> falls over cleanly to VCI and logs event
    fetcher2 = MarketDataFetcher(request_delay=0.0, max_retries=1, retry_base_delay=0.0)
    fetcher2.fetch_fundamentals_simplize = MagicMock(side_effect=RuntimeError("503 Simplize down"))
    fetcher2.fetch_fundamentals_vci = MagicMock(return_value=recs)
    out_recs, src = fetcher2.fetch_fundamentals("ACB", db=db)
    assert src == "vci" and len(out_recs) == 2
    assert any(e["event_type"] == "FUNDAMENTAL_SOURCE_FAILOVER" for e in db.get_system_events(limit=5))
    db.close()


def test_flat_cash_sortino_and_sharpe_are_zero() -> None:
    metrics = compute_curve_metrics(
        [100_000_000.0] * 5,
        [1600.0, 1590.0, 1580.0, 1570.0, 1575.0],
        [],
    )
    assert metrics["sharpe_ratio"] == 0.0
    assert metrics["sortino_ratio"] == 0.0


def test_ai_brake_model_404_and_search_429_rss_fallback_preserves_fail_safe() -> None:
    calls: list[dict[str, Any]] = []

    def _fake_generate(model: str, contents: str, config: Any) -> Any:
        has_tools = bool(getattr(config, "tools", None))
        calls.append({"model": model, "has_tools": has_tools, "contents": contents})
        if model == "gemini-2.5-flash":
            raise RuntimeError("404 NOT_FOUND: model no longer available")
        if model == "gemini-3.1-flash-lite" and has_tools:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded for search grounding")
        resp = MagicMock()
        resp.text = (
            '{"ticker":"FPT","status":"SAFE","risk_score":2,'
            '"red_flags_detected":[],"summary_vi":"Không có tin xấu nghiêm trọng."}'
        )
        return resp

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = _fake_generate

    brake = GeminiAIBrake(api_key="fake-key", model="gemini-2.5-flash", request_delay=0.0)
    brake._client = fake_client

    sample_rss = [
        "[Fri, 25 Dec 2026] FPT tăng trưởng doanh thu phần mềm nước ngoài",
        "[Thu, 24 Dec 2026] Khối ngoại mua ròng cổ phiếu FPT trên HOSE",
    ]
    with patch("src.ai_brake.fetch_vn_stock_news_rss", return_value=sample_rss) as mock_rss:
        res = brake.evaluate_buy_candidate("FPT", "Tech", {"price": 47_050}, dry_run=False)

    assert res.status == "SAFE" and res.risk_score == 2
    mock_rss.assert_called_once_with("FPT", max_items=6)
    assert calls[0]["model"] == "gemini-2.5-flash" and calls[0]["has_tools"] is True
    assert calls[1]["model"] == "gemini-3.1-flash-lite" and calls[1]["has_tools"] is True
    assert calls[2]["model"] == "gemini-3.1-flash-lite" and calls[2]["has_tools"] is False
    assert "Tin tức mới nhất từ Google News RSS:" in calls[2]["contents"]
    assert sample_rss[0] in calls[2]["contents"]

    # Fail-safe still blocks BUY with RED_FLAG (risk_score=10) if plain fallback ALSO fails
    fake_client_err = MagicMock()
    fake_client_err.models.generate_content.side_effect = RuntimeError("503 UNAVAILABLE")
    brake_err = GeminiAIBrake(api_key="fake-key", model="gemini-3.1-flash-lite", request_delay=0.0)
    brake_err._client = fake_client_err
    with patch("src.ai_brake.fetch_vn_stock_news_rss", return_value=[]):
        res_fail = brake_err.evaluate_buy_candidate("FPT", "Tech", {"price": 47_050}, dry_run=False)
    assert res_fail.status == "RED_FLAG" and res_fail.risk_score == 10


def test_watchlist_radar_classification_and_ordering() -> None:
    dates = _make_business_dates(220, "2025-11-03")
    last_date = dates[-1]
    price_data: dict[str, pd.DataFrame] = {}
    fund_map: dict[str, dict[str, Any] | None] = {}

    # Helper to build strong uptrend with configurable recent slope
    def _uptrend(start: float, mid_mult: float, end_mult: float, vol: float = 2_000_000.0) -> pd.DataFrame:
        closes = np.concatenate([
            np.linspace(start, start * mid_mult, 199),
            np.linspace(start * mid_mult, start * end_mult, 21),
        ])
        return _make_ohlcv(dates, list(closes), volumes=[vol] * len(dates))

    # 5 qualified tickers with distinct Skip-1M momentum so rank 5 falls into TOP 8 BUFFER
    specs = {
        "FPT": _uptrend(40_000, 1.50, 1.55),  # highest Skip-1M
        "VCB": _uptrend(40_000, 1.40, 1.44),
        "MBB": _uptrend(40_000, 1.32, 1.36),
        "HPG": _uptrend(40_000, 1.24, 1.27),
        "MWG": _uptrend(40_000, 1.15, 1.18),  # rank 5 -> TOP 8 BUFFER
    }
    good_fund = {"roe": 0.20, "pe": 12.0, "roa": 0.018, "debt_to_equity": 0.6}
    for t, df in specs.items():
        price_data[t] = df
        fund_map[t] = good_fund

    # Below SMA200 (PIT pass)
    down_closes = np.linspace(60_000, 42_000, len(dates))
    price_data["SSI"] = _make_ohlcv(dates, list(down_closes), volumes=[2_000_000.0] * len(dates))
    fund_map["SSI"] = good_fund

    # Above SMA200 but negative Skip-1M momentum (PIT pass)
    mom_neg = np.concatenate([
        np.full(70, 50_000.0),
        np.linspace(50_000, 35_000, 129),
        np.linspace(35_000, 48_000, 21),
    ])
    price_data["REE"] = _make_ohlcv(dates, list(mom_neg), volumes=[2_000_000.0] * len(dates))
    fund_map["REE"] = good_fund

    # PIT fail (ROE < 10%)
    price_data["HSG"] = _uptrend(40_000, 1.60, 1.62)
    fund_map["HSG"] = {"roe": 0.04, "pe": 18.0, "debt_to_equity": 0.9}

    wl = ["HSG", "REE", "SSI", "MWG", "HPG", "MBB", "VCB", "FPT"]
    radar = build_watchlist_radar(
        price_data=price_data,
        fundamentals_map=fund_map,
        params={"rank_buffer": 8, "skip_days": 21, "lookback_days": 126, "catastrophe_stop_pct": 0.20},
        held_tickers={"VCB"},
        as_of_date=last_date,
        watchlist=wl,
        use_fundamentals=True,
    )

    assert radar["qualified_count"] == 5
    assert radar["pit_pass_count"] == 7
    assert radar["total_count"] == 8
    by_t = {r["ticker"]: r for r in radar["rows"]}
    assert by_t["FPT"]["rank"] == 1 and by_t["FPT"]["status_label"] == "ĐẠT TOP 4"
    assert by_t["VCB"]["rank"] == 2 and by_t["VCB"]["status_label"] == "ĐANG GIỮ (#2)"
    assert by_t["MWG"]["rank"] == 5 and by_t["MWG"]["status_label"] == "TOP 8 BUFFER"
    assert by_t["SSI"]["status_label"] == "GÃY SMA200"
    assert by_t["REE"]["status_label"] == "MOM ÂM"
    assert by_t["HSG"]["status_label"] == "LOẠI BCTC"
    # Qualified tickers must appear first sorted by rank ASC
    assert [r["ticker"] for r in radar["rows"][:5]] == ["FPT", "VCB", "MBB", "HPG", "MWG"]


def test_dashboard_html_has_radar_drawdown_health_and_event_filters(tmp_path: Path) -> None:
    db = Database(tmp_path / "dash_radar.db")
    dates = _make_business_dates(5, "2026-12-21")
    for idx, d in enumerate(dates):
        db.upsert_nav_history(
            {
                "date": d,
                "nav": 100_000_000.0 - idx * 500_000.0,
                "cash": 100_000_000.0 - idx * 500_000.0,
                "equity_value": 0.0,
                "vnindex_close": 1600.0 - idx * 10.0,
                "bot_return_pct": -0.5 * idx,
                "vnindex_return_pct": -0.6 * idx,
                "alpha_pct": 0.1 * idx,
                "regime": "DOWNTREND",
                "drawdown_pct": 0.5 * idx,
                "open_positions": 0,
                "cumulative_costs_vnd": 0.0,
                "param_version": "v1",
                "breadth_pct": 0.0,
                "breadth_above_sma50": 0,
                "breadth_total": 25,
            }
        )
    db.log_event("DATA_SOURCE_FAILOVER", "Failover cũ", trade_date="2026-12-22", severity="WARNING", ticker="VCB")
    db.log_event("AI_BUY_BLOCKED", "Chặn mua test", trade_date="2026-12-25", severity="WARNING", ticker="FPT")

    ev = evaluate_readiness(db=db)
    out_html = tmp_path / "index.html"
    render_dashboard_html(db=db, evaluation=ev, output_path=out_html)
    text = out_html.read_text(encoding="utf-8")

    assert "Radar Động Lượng 25 Mã HOSE" in text
    assert 'id="ddChart"' in text
    assert "Dữ liệu Giá (OHLCV)" in text
    assert "Dữ liệu BCTC (PIT 45d)" in text
    assert "Xoay vòng tiếp:" in text
    assert "Quan trọng &amp; Gần đây" in text
    assert 'data-event-filter="all"' in text
    assert 'data-important="0"' in text
    assert 'data-important="1"' in text
    db.close()


def test_telegram_summary_includes_radar_gap_ceiling_and_dashboard_link() -> None:
    ev = evaluate_readiness(
        nav_rows=_build_nav_rows(5, [0.0], [-0.005], regime="DOWNTREND"),
        closed_trades=[],
        drawdown_warnings=0,
        integrity_errors=0,
    )
    session_with_buy = {
        "trade_date": "2027-01-04",
        "regime": "UPTREND",
        "vni_above_sma200": True,
        "param_version": "v1",
        "breadth_above_sma50": 15,
        "breadth_total": 25,
        "breadth_pct": 60.0,
        "last_rebalance_date": "2027-01-04",
        "nav": 100_000_000.0,
        "bot_return_pct": 0.0,
        "alpha_pct": 2.0,
        "drawdown_pct": 0.0,
        "filled_trades": [],
        "new_sell_orders": [],
        "new_buy_orders": [
            {
                "ticker": "FPT",
                "quantity": 500,
                "est_price": 50_000.0,
                "mom_score": 0.25,
                "ai_risk_score": 2,
            }
        ],
        "radar_summary": {
            "qualified_count": 4,
            "total_count": 25,
            "top_leaders": [
                {"ticker": "FPT", "mom_score": 0.25, "dist_sma200_pct": 12.0, "qualified": True},
                {"ticker": "MBB", "mom_score": 0.18, "dist_sma200_pct": 9.5, "qualified": True},
            ],
        },
        "alerts": [],
    }
    msg_buy = format_telegram_summary(session_with_buy, ev)
    assert "🎯 Radar: 4/25 đạt chuẩn | Top: FPT (+25.0%), MBB (+18.0%)" in msg_buy
    assert "Max Gap +3.5%: 51,750" in msg_buy
    assert "AI: SAFE 2/10" in msg_buy
    assert "🔗 Dashboard: https://xatrachao.github.io/saigon-quant/" in msg_buy

    session_cash = dict(session_with_buy)
    session_cash["new_buy_orders"] = []
    session_cash["radar_summary"] = {
        "qualified_count": 0,
        "total_count": 25,
        "top_leaders": [
            {"ticker": "STB", "mom_score": -0.02, "dist_sma200_pct": -1.5, "qualified": False},
        ],
    }
    msg_cash = format_telegram_summary(session_cash, ev)
    assert "🎯 Radar: 0/25 đạt chuẩn | Sát SMA200: STB (-1.5%, M:-2.0%)" in msg_cash


def test_system_health_detects_stale_prices(tmp_path: Path) -> None:
    db = Database(tmp_path / "health.db")
    db.set_cache_meta("price_source:VNINDEX", "dnse")
    db.set_cache_meta("last_fundamentals_sync_date", "2026-12-20")

    fresh = compute_system_health(db, as_of_date="2026-12-25", reference_date=date(2026, 12, 27))
    assert fresh["price_stale"] is False
    assert fresh["price_lag_days"] == 2
    assert fresh["primary_source"] == "DNSE"

    stale = compute_system_health(db, as_of_date="2026-12-20", reference_date=date(2026, 12, 27))
    assert stale["price_stale"] is True
    assert stale["price_lag_days"] == 7
    db.close()

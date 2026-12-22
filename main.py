"""CLI entry point for vn-paper-trader v4.1 Final (--mode paper | dry-run | backtest | review | optimize)."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import tempfile
import traceback
from datetime import date, timedelta
from pathlib import Path

import config
from src.backtester import BacktestResult, run_backtest
from src.data_fetcher import MarketDataFetcher
from src.database import Database
from src.evaluator import evaluate_readiness
from src.paper_broker import PaperBroker
from src.post_mortem import compress_lessons
from src.reporter import (
    format_optimize_telegram,
    format_review_telegram,
    format_telegram_summary,
    render_dashboard_html,
    send_crash_alert,
    send_telegram_message,
)
from src.self_optimizer import run_walk_forward_optimization

MONITORED_CRASH_MODES = frozenset({"paper", "review", "optimize"})


def _configure_stdio_and_logging() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _sync_fundamentals_if_due(db: Database, fetcher: MarketDataFetcher) -> list[str]:
    """Refresh PIT fundamentals when missing (<4 quarters) OR >= 30 days since last sync."""
    today = config.now_vn().date()
    last_sync_raw = db.get_cache_meta("last_fundamentals_sync_date", "")
    stale = True
    if last_sync_raw:
        try:
            stale = (today - date.fromisoformat(last_sync_raw[:10])).days >= config.FUNDAMENTALS_REFRESH_DAYS
        except ValueError:
            stale = True

    fund_all = db.get_all_fundamentals()
    missing_fund = [t for t in config.WATCHLIST if len(fund_all.get(t, [])) < 4]

    if stale:
        print(
            f"Refreshing quarterly fundamentals for all {len(config.WATCHLIST)} tickers "
            f"(last sync: {last_sync_raw or 'never'}, cadence={config.FUNDAMENTALS_REFRESH_DAYS}d)..."
        )
        fetcher.sync_fundamentals(db, tickers=config.WATCHLIST)
        return list(config.WATCHLIST)
    if missing_fund:
        print(f"Syncing historical quarterly fundamentals for {len(missing_fund)} tickers (45-day PIT)...")
        fetcher.sync_fundamentals(db, tickers=missing_fund)
        return missing_fund
    return []


def _ensure_market_data(
    db: Database,
    fetcher: MarketDataFetcher,
    sync_fundamentals: bool = True,
    backtest_days: int = 365,
) -> None:
    """Sync price cache (expanding automatically for 3-year SMA200 warmup) and fundamentals."""
    required_days = max(config.HISTORY_BOOTSTRAP_CALENDAR_DAYS, backtest_days + 360)
    today = config.now_vn().date()
    required_earliest = (today - timedelta(days=required_days - 40)).isoformat()

    vni_count = db.get_price_count(config.BENCHMARK_TICKER)
    earliest_cached = db.get_earliest_cached_date(config.BENCHMARK_TICKER)
    needs_full = vni_count < 740 or (not earliest_cached) or (earliest_cached > required_earliest)

    if needs_full:
        print(f"Bootstrapping historical prices ({required_days} calendar days)...")
        fetcher.sync_prices(db, force_full=True, bootstrap_days=required_days)
    else:
        missing = [
            t for t in [*config.WATCHLIST, config.BENCHMARK_TICKER]
            if db.get_price_count(t) < 200
            or (db.get_earliest_cached_date(t) > required_earliest)
        ]
        if missing:
            fetcher.sync_prices(db, tickers=missing, force_full=True, bootstrap_days=required_days)

    if sync_fundamentals:
        _sync_fundamentals_if_due(db, fetcher)


def _print_backtest_table(res: BacktestResult) -> None:
    print("\n" + "=" * 68)
    print(f"BACKTEST REPORT v4.1 FINAL ({res.start_date} -> {res.end_date} | {res.trading_days} phiên)")
    print("=" * 68)
    print(f"{'Chỉ số':<32} | {'Giá trị':>31}")
    print("-" * 68)
    dd_warn_str = f"{res.drawdown_warnings}" + (
        f" ({', '.join(res.drawdown_warning_dates[:2])})" if res.drawdown_warning_dates else ""
    )
    rows = [
        ("Vốn khởi điểm", f"{res.initial_capital:,.0f} VND"),
        ("NAV cuối kỳ", f"{res.final_nav:,.0f} VND"),
        ("Bot Return", f"{res.total_return_pct:+.2f}%"),
        ("VNINDEX Return", f"{res.vnindex_return_pct:+.2f}%"),
        ("Alpha vs VNINDEX", f"{res.alpha_pct:+.2f}%"),
        ("Sharpe Ratio (Rf=5%)", f"{res.sharpe_ratio:.2f}"),
        ("Sortino Ratio", f"{res.sortino_ratio:.2f}"),
        ("Calmar Ratio", f"{res.calmar_ratio:.2f}"),
        ("Max Drawdown (Bot / VNI)", f"-{res.max_drawdown_pct:.2f}% / -{res.vnindex_max_drawdown_pct:.2f}%"),
        ("Profit Factor", f"{res.profit_factor:.2f}"),
        ("Win Rate / Payoff", f"{res.win_rate_pct:.1f}% / {res.payoff_ratio:.2f}"),
        ("Số lệnh đã đóng", f"{res.closed_trades}"),
        ("Số kỳ xoay vòng tháng", f"{res.rebalance_months}"),
        ("Thoát Catastrophe Stop", f"{res.catastrophe_exits}"),
        ("Phí giao dịch", f"{res.total_fees_vnd:,.0f} VND"),
        ("Thuế bán (0.10%)", f"{res.total_taxes_vnd:,.0f} VND"),
        ("Trượt giá (0.30%/chiều)", f"{res.total_slippage_vnd:,.0f} VND"),
        ("Tổng chi phí + trượt giá", f"{res.total_costs_vnd:,.0f} VND"),
        ("Lệnh hủy Gap Up (>+3.5%)", f"{res.gap_up_rejections}"),
        ("Cảnh báo DD (>=20%)", dd_warn_str),
        ("Chế độ BCTC", res.pit_mode),
    ]
    for label, val in rows:
        print(f"{label:<32} | {val:>31}")
    print("=" * 68)
    print(f"Ghi chú PIT: {res.pit_note}\n")


def _print_optimize_table(report: dict) -> None:
    print("\n" + "=" * 76)
    print("MULTI-FOLD ROLLING WALK-FORWARD OPTIMIZATION REPORT (v4.1 FINAL)")
    print("=" * 76)
    print(f"Số tổ hợp tham số (trong PARAM_BOUNDS): {report['grid_size']}")
    print(f"Số cửa sổ Walk-Forward: {len(report['folds'])}")
    print(f"Chế độ BCTC: {report.get('pit_mode', 'N/A')} — {report.get('pit_note', '')}")
    print("-" * 76)
    if report["folds"]:
        print(f"{'Fold':<5} | {'OOS Window':<23} | {'Champ Ret/DD':>16} | {'Chall Ret/DD':>16}")
        print("-" * 76)
        for f in report["folds"]:
            w = f"{f['oos_start']} -> {f['oos_end']}"
            cp = f"{f['champion_oos_return_pct']:+.2f}% / {f['champion_oos_dd_pct']:.2f}%"
            ch = f"{f['challenger_oos_return_pct']:+.2f}% / {f['challenger_oos_dd_pct']:.2f}%"
            print(f"{f['fold']:<5} | {w:<23} | {cp:>16} | {ch:>16}")
        print("-" * 76)

    cp_agg = report.get("champion_oos") or {}
    ch_agg = report.get("challenger_oos") or {}
    if cp_agg and ch_agg:
        print(f"{'Tổng hợp OOS':<24} | {'Champion':>20} | {'Challenger':>20}")
        print("-" * 76)
        print(f"{'OOS Return (%)':<24} | {cp_agg['return_pct']:>+19.2f}% | {ch_agg['return_pct']:>+19.2f}%")
        print(f"{'OOS Max Drawdown (%)':<24} | {cp_agg['max_dd_pct']:>19.2f}% | {ch_agg['max_dd_pct']:>19.2f}%")
        print(f"{'OOS Profit Factor':<24} | {cp_agg['profit_factor']:>20.2f} | {ch_agg['profit_factor']:>20.2f}")
        print(f"{'OOS Closed Trades':<24} | {int(cp_agg['closed_trades']):>20} | {int(ch_agg['closed_trades']):>20}")
        print(f"{'Return / MaxDD':<24} | {cp_agg['return_over_mdd']:>20.3f} | {ch_agg['return_over_mdd']:>20.3f}")
        print("-" * 76)
    print(f"QUYẾT ĐỊNH: {report['decision']}")
    print(f"Lý do: {report['reason']}")
    if report.get("promoted_version"):
        print(f"Phiên bản mới đã kích hoạt: {report['promoted_version']}")
    print("=" * 76 + "\n")


def _dispatch_mode(args: argparse.Namespace) -> int:
    fetcher = MarketDataFetcher()

    if args.mode == "paper":
        with Database(config.DB_PATH) as db:
            _sync_fundamentals_if_due(db, fetcher)
            broker = PaperBroker(db=db, fetcher=fetcher)
            result = broker.run_daily_session(dry_run=False, sync_market=True, use_fundamentals=True)
            if result["status"] == "SKIPPED_HOLIDAY":
                print(result["message"])
                return 0
            evaluation = evaluate_readiness(db=db)
            html_path = render_dashboard_html(db=db, evaluation=evaluation)
            msg = format_telegram_summary(result, evaluation)
            send_telegram_message(msg, dry_run=False)
            print(msg)
            print(f"Dashboard updated: {html_path}")
        return 0

    if args.mode == "dry-run":
        if not config.SKILL_PATH.exists():
            print(f"ERROR: Missing workspace skill file at {config.SKILL_PATH}")
            return 1
        print(f"Verified workspace skill: {config.SKILL_PATH}")

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_db_path = Path(tmpdir) / "dry_run.db"
            temp_cache_path = Path(tmpdir) / "dry_run_cache.db"
            if config.DB_PATH.exists():
                shutil.copy2(config.DB_PATH, temp_db_path)
            if config.CACHE_DB_PATH.exists():
                shutil.copy2(config.CACHE_DB_PATH, temp_cache_path)
            with Database(temp_db_path, cache_db_path=temp_cache_path) as tmp_db:
                _ensure_market_data(tmp_db, fetcher, sync_fundamentals=True)
                broker = PaperBroker(db=tmp_db, fetcher=fetcher)
                result = broker.run_daily_session(dry_run=True, sync_market=False, use_fundamentals=True)
                evaluation = evaluate_readiness(db=tmp_db)
                html_path = render_dashboard_html(db=tmp_db, evaluation=evaluation)
                msg = format_telegram_summary(result, evaluation)
                send_telegram_message(msg, dry_run=True)
                print("\n" + msg)
                print(f"Dashboard generated: {html_path}")
                print(f"Readiness Status: {evaluation.badge_text}")
        return 0

    if args.mode == "backtest":
        with Database(config.DB_PATH) as db:
            _ensure_market_data(db, fetcher, sync_fundamentals=True, backtest_days=args.days)
            price_data = db.get_all_prices()
            fundamentals_pit = db.get_all_fundamentals()
            params_cfg = config.load_strategy_params()
            active_params = {k: params_cfg[k] for k in config.PARAM_BOUNDS}

            latest_date = db.get_latest_cached_date(config.BENCHMARK_TICKER)
            if not latest_date:
                print("ERROR: No VNINDEX data available for backtest.")
                return 1
            start_d = (date.fromisoformat(latest_date) - timedelta(days=args.days)).isoformat()
            res = run_backtest(
                price_data=price_data,
                fundamentals_pit=fundamentals_pit,
                params=active_params,
                start_date=start_d,
                end_date=latest_date,
                initial_capital=config.INITIAL_CAPITAL,
                use_fundamentals=True,
            )
            _print_backtest_table(res)
        return 0

    if args.mode == "review":
        with Database(config.DB_PATH) as db:
            report = compress_lessons(db=db, max_lessons=config.MAX_ACTIVE_LESSONS, dry_run=False)
            msg = format_review_telegram(report)
            send_telegram_message(msg, dry_run=False)
            print(msg)
        return 0

    if args.mode == "optimize":
        with Database(config.DB_PATH) as db:
            _ensure_market_data(db, fetcher, sync_fundamentals=True)
            price_data = db.get_all_prices()
            fundamentals_pit = db.get_all_fundamentals()
            champion_cfg = config.load_strategy_params()
            report = run_walk_forward_optimization(
                db=db,
                price_data=price_data,
                fundamentals_pit=fundamentals_pit,
                champion_params=champion_cfg,
                dry_run=args.dry_run,
            )
            _print_optimize_table(report)
            msg = format_optimize_telegram(report)
            send_telegram_message(msg, dry_run=bool(args.dry_run))
        return 0

    return 1


def run_cli_mode(args: argparse.Namespace) -> int:
    """Execute CLI mode with urgent Telegram [CRASH ALERT] for paper, review, and optimize."""
    if args.mode in MONITORED_CRASH_MODES:
        try:
            return _dispatch_mode(args)
        except Exception as exc:
            tb_str = traceback.format_exc()
            send_crash_alert(
                mode=args.mode,
                exc=exc,
                tb_str=tb_str,
                dry_run=bool(getattr(args, "dry_run", False)),
            )
            raise
    return _dispatch_mode(args)


def main() -> int:
    _configure_stdio_and_logging()
    parser = argparse.ArgumentParser(description="vn-paper-trader v4.1 Final CLI")
    parser.add_argument(
        "--mode",
        choices=["paper", "dry-run", "backtest", "review", "optimize"],
        required=True,
        help="Execution mode",
    )
    parser.add_argument("--days", type=int, default=365, help="Backtest window in calendar days")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not mutate strategy_params.json or DB (for --mode optimize)",
    )
    args = parser.parse_args()
    return run_cli_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())

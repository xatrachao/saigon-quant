"""Deterministic Tier-3 Health, Cache Integrity & Watchlist Liquidity Diagnostic Script.

Read-only inspection of data/portfolio.db and data/market_cache.db.
Outputs structured report for Antigravity Weekly Health & Monthly Upgrader runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.data_fetcher import audit_price_cache
from src.database import Database
from src.evaluator import evaluate_readiness
from src.quant_engine import compute_indicators


def run_health_check() -> dict[str, Any]:
    today = config.now_vn().date()
    issues: list[str] = []

    with Database(config.DB_PATH, config.CACHE_DB_PATH) as db:
        nav_rows = db.get_nav_history()
        positions = db.get_positions()
        pending = db.get_active_pending_orders()
        trades = db.get_trades(limit=200, desc=True)
        events = db.get_system_events(limit=50)
        integrity_errors = db.count_integrity_errors()
        last_processed = db.get_state("last_processed_date", "")
        last_rebalance = db.get_state("last_rebalance_date", "")
        last_fund_sync = db.get_cache_meta("last_fundamentals_sync_date", "")
        dd_warnings = db.get_state_int("drawdown_warnings", 0)
        dd_warn_active = db.get_state_int("drawdown_warning_active", 0) == 1
        evaluation = evaluate_readiness(db=db)

        # 1. Price cache anomaly scan (>10% jumps)
        anomalies = audit_price_cache(db, threshold=config.SPLIT_ANOMALY_THRESHOLD)
        if anomalies:
            issues.append(f"PRICE_ANOMALIES_FOUND: {list(anomalies.keys())}")

        # 2. Fundamentals freshness check
        fund_age_days: int | None = None
        if last_fund_sync:
            try:
                fund_age_days = (today - date.fromisoformat(last_fund_sync[:10])).days
                if fund_age_days > config.FUNDAMENTALS_REFRESH_DAYS + 7:
                    issues.append(f"FUNDAMENTALS_STALE: {fund_age_days} ngày chưa làm mới")
            except ValueError:
                issues.append(f"INVALID_FUNDAMENTALS_SYNC_DATE: {last_fund_sync}")
        else:
            issues.append("FUNDAMENTALS_NEVER_SYNCED")

        # 3. Watchlist 20D liquidity & bar coverage audit
        illiquid_tickers: list[dict[str, Any]] = []
        sparse_tickers: list[str] = []
        for t in config.WATCHLIST:
            df_t = db.get_prices(t)
            if len(df_t) < 220:
                sparse_tickers.append(f"{t} ({len(df_t)} bars)")
                continue
            ind = compute_indicators(df_t)
            val20 = float(ind["value_20d"].iloc[-1]) if not ind.empty and ind["value_20d"].notna().iloc[-1] else 0.0
            if val20 < config.MIN_AVG_TRADING_VALUE_20D:
                illiquid_tickers.append({"ticker": t, "avg_value_20d_bn": round(val20 / 1e9, 2)})

        if sparse_tickers:
            issues.append(f"SPARSE_PRICE_CACHE: {', '.join(sparse_tickers)}")

        # 4. Recent warning/critical system events (last 14 days)
        recent_critical = [
            e for e in events
            if e.get("severity") == "CRITICAL"
        ][:10]
        recent_errors = [
            e for e in events
            if e.get("event_type") in ("DATA_FETCH_ERROR", "SPLIT_SOURCE_MISMATCH", "AI_BRAKE_ERROR", "AUTO_ROLLBACK")
        ][:10]

        if integrity_errors > 0:
            issues.append(f"INTEGRITY_ERRORS: {integrity_errors}")
        if recent_critical:
            issues.append(f"CRITICAL_EVENTS: {len(recent_critical)}")
        if recent_errors:
            issues.append(f"OPS_ERROR_EVENTS: {len(recent_errors)}")
        if dd_warn_active:
            issues.append("DRAWDOWN_WARNING_ACTIVE (>=20%)")
        if evaluation.status == "RED":
            issues.append(f"EVALUATOR_RED: {evaluation.summary_vi}")

        portfolio_kb = round(config.DB_PATH.stat().st_size / 1024.0, 1) if config.DB_PATH.exists() else 0.0
        cache_mb = round(config.CACHE_DB_PATH.stat().st_size / (1024.0 * 1024.0), 2) if config.CACHE_DB_PATH.exists() else 0.0

        return {
            "checked_at": config.now_vn_iso(),
            "healthy": len(issues) == 0,
            "issues": issues,
            "storage": {
                "portfolio_db_kb": portfolio_kb,
                "market_cache_db_mb": cache_mb,
            },
            "live_state": {
                "last_processed_date": last_processed or "DAY_0_NOT_STARTED",
                "last_rebalance_date": last_rebalance or "NONE",
                "last_fundamentals_sync_date": last_fund_sync or "NONE",
                "fundamentals_age_days": fund_age_days,
                "nav_sessions": len(nav_rows),
                "open_positions": len(positions),
                "active_pending_orders": len(pending),
                "total_trades": len(trades),
                "drawdown_warnings": dd_warnings,
                "drawdown_warning_active": dd_warn_active,
                "integrity_errors": integrity_errors,
            },
            "evaluator": {
                "status": evaluation.status,
                "badge": evaluation.badge_text,
                "trading_days": evaluation.trading_days,
                "summary_vi": evaluation.summary_vi,
            },
            "price_anomalies_count": sum(len(v) for v in anomalies.values()),
            "illiquid_watchlist_tickers": illiquid_tickers,
            "recent_critical_events": recent_critical,
            "recent_ops_errors": recent_errors,
        }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="Tier-3 Health & Cache Integrity Diagnostic")
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    args = parser.parse_args()

    rep = run_health_check()
    if args.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        status_tag = "HEALTHY" if rep["healthy"] else f"ISSUES_DETECTED ({len(rep['issues'])})"
        print(f"=== TIER-3 HEALTH CHECK ({rep['checked_at']}) | {status_tag} ===")
        print(
            f"Storage: portfolio.db={rep['storage']['portfolio_db_kb']} KB | "
            f"market_cache.db={rep['storage']['market_cache_db_mb']} MB"
        )
        ls = rep["live_state"]
        print(
            f"Live State: last_processed={ls['last_processed_date']} | sessions={ls['nav_sessions']} | "
            f"positions={ls['open_positions']} | trades={ls['total_trades']} | "
            f"fund_sync={ls['last_fundamentals_sync_date']} ({ls['fundamentals_age_days']}d)"
        )
        print(f"Evaluator: {rep['evaluator']['badge']} — {rep['evaluator']['summary_vi']}")
        print(f"Price anomalies (>10%): {rep['price_anomalies_count']} | Integrity errors: {ls['integrity_errors']}")
        if rep["illiquid_watchlist_tickers"]:
            il_str = ", ".join(f"{x['ticker']} ({x['avg_value_20d_bn']}B)" for x in rep["illiquid_watchlist_tickers"])
            print(f"Watchlist < 30B GTGD 20p: {il_str}")
        if rep["issues"]:
            print("Issues:")
            for iss in rep["issues"]:
                print(f"  - {iss}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

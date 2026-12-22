"""Tier-2 Self-Improvement: Multi-Fold Rolling Walk-Forward Champion vs Challenger & Auto-Rollback."""

from __future__ import annotations

import itertools
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config
from src.backtester import (
    BacktestResult,
    check_pit_fundamental_coverage,
    precompute_indicator_maps,
    run_backtest,
)
from src.database import Database

logger = logging.getLogger(__name__)


def generate_param_grid() -> list[dict[str, float | int]]:
    """Generate 36 well-spaced v4.1 Final parameter combinations strictly inside PARAM_BOUNDS."""
    rank_buffers = [6, 8, 10]
    skip_days_list = [15, 21]
    lookback_list = [105, 126, 147]
    cat_stops = [0.20, 0.25]

    grid: list[dict[str, float | int]] = []
    for rb, s_days, lb_days, cstop in itertools.product(
        rank_buffers, skip_days_list, lookback_list, cat_stops
    ):
        cand = {
            "rank_buffer": rb,
            "skip_days": s_days,
            "lookback_days": lb_days,
            "catastrophe_stop_pct": cstop,
        }
        grid.append(config.validate_strategy_params(cand))
    return grid


def build_walk_forward_folds(
    trading_dates: list[str],
    is_days: int = config.WF_IS_DAYS,
    oos_days: int = config.WF_OOS_DAYS,
) -> list[dict[str, str]]:
    """Build rolling multi-fold (IS=270d, OOS=90d) windows producing >= 2 folds over ~540 days."""
    n = len(trading_dates)
    if n < is_days + oos_days:
        if n >= 200:
            oos_days = max(35, n // 5)
            is_days = max(90, n - 2 * oos_days)
        else:
            return []

    folds: list[dict[str, str]] = []
    end_idx = n
    while end_idx - oos_days - is_days >= 0:
        oos_end = end_idx - 1
        oos_start = end_idx - oos_days
        is_end = oos_start - 1
        is_start = oos_start - is_days
        folds.append(
            {
                "is_start": trading_dates[is_start],
                "is_end": trading_dates[is_end],
                "oos_start": trading_dates[oos_start],
                "oos_end": trading_dates[oos_end],
            }
        )
        end_idx -= oos_days
        if len(folds) >= 4:
            break

    folds.reverse()
    return folds


def _return_over_mdd(ret_pct: float, max_dd_pct: float) -> float:
    denom = max(max_dd_pct, 0.5)
    return ret_pct / denom


def _aggregate_oos(results: list[BacktestResult]) -> dict[str, float]:
    """Stitch sequential OOS daily equity curves so MaxDD reflects true cumulative drawdown."""
    if not results:
        return {
            "return_pct": 0.0,
            "max_dd_pct": 0.0,
            "profit_factor": 0.0,
            "closed_trades": 0,
            "return_over_mdd": 0.0,
        }

    stitched_nav: list[float] = [1.0]
    current_equity = 1.0
    gross_win = 0.0
    gross_loss = 0.0
    total_trades = 0

    for res in results:
        if res.nav_curve and float(res.nav_curve[0]["nav"]) > 0:
            fold_base = float(res.nav_curve[0]["nav"])
            for row in res.nav_curve:
                ratio = float(row["nav"]) / fold_base
                stitched_nav.append(current_equity * ratio)
            current_equity = stitched_nav[-1]
        else:
            current_equity *= 1.0 + res.total_return_pct / 100.0
            stitched_nav.append(current_equity)

        for t in res.trades:
            if t["side"] == "SELL":
                total_trades += 1
                pnl = float(t.get("realized_pnl_vnd") or 0.0)
                if pnl > 0:
                    gross_win += pnl
                elif pnl < 0:
                    gross_loss += abs(pnl)

    arr = np.array(stitched_nav, dtype=float)
    peaks = np.maximum.accumulate(arr)
    dds = np.where(peaks > 0, (peaks - arr) / peaks, 0.0)
    stitched_max_dd = float(np.max(dds) * 100.0)
    tot_ret = (arr[-1] / arr[0] - 1.0) * 100.0

    if gross_loss > 0:
        pf = gross_win / gross_loss
    elif gross_win > 0:
        pf = 9.99
    else:
        pf = 0.0

    return {
        "return_pct": round(tot_ret, 2),
        "max_dd_pct": round(stitched_max_dd, 2),
        "profit_factor": round(pf, 2),
        "closed_trades": total_trades,
        "return_over_mdd": round(_return_over_mdd(tot_ret, stitched_max_dd), 3),
    }


def check_promotion_gate(
    challenger_oos: dict[str, float],
    champion_oos: dict[str, float],
) -> tuple[bool, list[str]]:
    """Evaluate strict Walk-Forward Promotion Gate for Challenger vs Champion."""
    failures: list[str] = []
    if int(challenger_oos["closed_trades"]) < config.WF_MIN_OOS_TRADES:
        failures.append(
            f"Số lệnh OOS {int(challenger_oos['closed_trades'])} < {config.WF_MIN_OOS_TRADES}"
        )
    if float(challenger_oos["return_pct"]) <= 0.0:
        failures.append(f"Lợi nhuận OOS {challenger_oos['return_pct']:.2f}% <= 0%")
    if float(challenger_oos["profit_factor"]) < config.WF_MIN_PROFIT_FACTOR:
        failures.append(
            f"Profit Factor OOS {challenger_oos['profit_factor']:.2f} < {config.WF_MIN_PROFIT_FACTOR}"
        )
    if float(challenger_oos["max_dd_pct"]) > config.WF_MAX_DRAWDOWN_PCT:
        failures.append(
            f"Max Drawdown OOS {challenger_oos['max_dd_pct']:.2f}% > {config.WF_MAX_DRAWDOWN_PCT:.1f}%"
        )

    ch_ratio = float(challenger_oos["return_over_mdd"])
    cp_ratio = float(champion_oos["return_over_mdd"])
    if cp_ratio > 0:
        required = cp_ratio * config.WF_MIN_IMPROVEMENT_RATIO
        if ch_ratio < required:
            failures.append(
                f"Return/MaxDD Challenger ({ch_ratio:.3f}) < 1.10 × Champion ({required:.3f})"
            )
    else:
        if ch_ratio <= max(0.0, cp_ratio):
            failures.append(
                f"Return/MaxDD Challenger ({ch_ratio:.3f}) không vượt trội Champion ({cp_ratio:.3f})"
            )

    return len(failures) == 0, failures


def run_walk_forward_optimization(
    db: Database | None,
    price_data: dict[str, pd.DataFrame],
    fundamentals_pit: dict[str, list[dict[str, Any]]] | None,
    champion_params: dict[str, Any],
    dry_run: bool = True,
    params_path: Path = config.STRATEGY_PARAMS_PATH,
) -> dict[str, Any]:
    """Run Multi-Fold Rolling Walk-Forward optimization inside PARAM_BOUNDS."""
    champion_clean = config.validate_strategy_params(champion_params)
    precomputed, close_history = precompute_indicator_maps(price_data)
    vni_dates = sorted(precomputed.get(config.BENCHMARK_TICKER, {}).keys())

    if len(vni_dates) > config.OPTIMIZE_HISTORY_DAYS:
        vni_dates = vni_dates[-config.OPTIMIZE_HISTORY_DAYS :]

    folds = build_walk_forward_folds(vni_dates, config.WF_IS_DAYS, config.WF_OOS_DAYS)
    if len(folds) < 2:
        return {
            "decision": "KEEP CHAMPION",
            "reason": f"Không đủ dữ liệu để tạo >= 2 cửa sổ Walk-Forward (chỉ có {len(vni_dates)} phiên, {len(folds)} fold).",
            "folds": folds,
            "grid_size": 0,
            "pit_note": "",
            "champion_params": champion_clean,
            "challenger_params": champion_clean,
            "champion_oos": {},
            "challenger_oos": {},
            "gate_failures": ["INSUFFICIENT_FOLDS"],
            "promoted_version": None,
        }

    use_fund, pit_note = check_pit_fundamental_coverage(
        fundamentals_pit, folds[0]["is_start"], config.WATCHLIST
    )
    grid = generate_param_grid()

    champion_oos_results: list[BacktestResult] = []
    challenger_oos_results: list[BacktestResult] = []
    fold_details: list[dict[str, Any]] = []
    best_last_challenger = champion_clean

    for idx, fold in enumerate(folds, start=1):
        best_score = -1e9
        best_params = champion_clean
        best_is_res: BacktestResult | None = None

        for cand in grid:
            res_is = run_backtest(
                price_data=price_data,
                fundamentals_pit=fundamentals_pit,
                params=cand,
                start_date=fold["is_start"],
                end_date=fold["is_end"],
                use_fundamentals=use_fund,
                precomputed_by_date=precomputed,
                precomputed_close_history=close_history,
            )
            trade_bonus = 0.0 if res_is.closed_trades >= 4 else -1.5
            score = _return_over_mdd(res_is.total_return_pct, res_is.max_drawdown_pct) + trade_bonus
            if score > best_score:
                best_score = score
                best_params = cand
                best_is_res = res_is

        oos_champ = run_backtest(
            price_data=price_data,
            fundamentals_pit=fundamentals_pit,
            params=champion_clean,
            start_date=fold["oos_start"],
            end_date=fold["oos_end"],
            use_fundamentals=use_fund,
            precomputed_by_date=precomputed,
            precomputed_close_history=close_history,
        )
        oos_chall = run_backtest(
            price_data=price_data,
            fundamentals_pit=fundamentals_pit,
            params=best_params,
            start_date=fold["oos_start"],
            end_date=fold["oos_end"],
            use_fundamentals=use_fund,
            precomputed_by_date=precomputed,
            precomputed_close_history=close_history,
        )
        champion_oos_results.append(oos_champ)
        challenger_oos_results.append(oos_chall)
        best_last_challenger = best_params

        fold_details.append(
            {
                "fold": idx,
                **fold,
                "is_best_return_pct": best_is_res.total_return_pct if best_is_res else 0.0,
                "champion_oos_return_pct": oos_champ.total_return_pct,
                "champion_oos_dd_pct": oos_champ.max_drawdown_pct,
                "champion_oos_trades": oos_champ.closed_trades,
                "challenger_oos_return_pct": oos_chall.total_return_pct,
                "challenger_oos_dd_pct": oos_chall.max_drawdown_pct,
                "challenger_oos_trades": oos_chall.closed_trades,
                "challenger_params": best_params,
            }
        )

    champ_oos_agg = _aggregate_oos(champion_oos_results)
    chall_oos_agg = _aggregate_oos(challenger_oos_results)
    promoted, failures = check_promotion_gate(chall_oos_agg, champ_oos_agg)
    decision = "PROMOTE" if promoted else "KEEP CHAMPION"
    promoted_version: str | None = None

    if promoted and not dry_run and db is not None:
        next_ver = db.get_next_version_label()
        nav_rows = db.get_nav_history(limit=1)
        cur_nav = float(nav_rows[-1]["nav"]) if nav_rows else config.INITIAL_CAPITAL
        cur_vni = float(nav_rows[-1]["vnindex_close"]) if nav_rows else None
        if cur_vni is None and vni_dates:
            cur_vni = float(precomputed[config.BENCHMARK_TICKER][vni_dates[-1]]["close"])

        note = (
            f"Walk-Forward {len(folds)} folds OOS: Return {chall_oos_agg['return_pct']:.2f}%, "
            f"PF {chall_oos_agg['profit_factor']:.2f}, DD {chall_oos_agg['max_dd_pct']:.2f}%"
        )
        db.register_param_version(
            version=next_ver,
            params=best_last_challenger,
            promotion_notes=note,
            baseline_nav=cur_nav,
            baseline_vnindex=cur_vni,
            oos_return_pct=chall_oos_agg["return_pct"],
            oos_max_dd_pct=chall_oos_agg["max_dd_pct"],
            oos_profit_factor=chall_oos_agg["profit_factor"],
        )
        config.save_strategy_params(
            {"version": next_ver, "updated_at": config.now_vn_iso(), **best_last_challenger},
            path=params_path,
        )
        db.log_event(
            event_type="PARAM_PROMOTED",
            message=f"Thăng hạng tham số {next_ver}: {note}",
            trade_date=vni_dates[-1],
            severity="INFO",
            details=best_last_challenger,
        )
        promoted_version = next_ver

    return {
        "decision": decision,
        "reason": (
            "Challenger đạt toàn bộ cổng thăng hạng Multi-Fold Walk-Forward."
            if promoted
            else "; ".join(failures)
        ),
        "folds": fold_details,
        "grid_size": len(grid),
        "pit_mode": "PIT_45D" if use_fund else "MOMENTUM_REGIME_ONLY",
        "pit_note": pit_note,
        "champion_params": champion_clean,
        "challenger_params": best_last_challenger,
        "champion_oos": champ_oos_agg,
        "challenger_oos": chall_oos_agg,
        "gate_failures": failures,
        "promoted_version": promoted_version,
        "dry_run": dry_run,
    }


def check_auto_rollback(
    db: Database,
    current_nav: float,
    current_vnindex: float,
    trade_date: str,
    params_path: Path = config.STRATEGY_PARAMS_PATH,
) -> dict[str, Any] | None:
    """Auto-rollback to prior Champion if upgraded version loses >=8% while VNINDEX drops <4%."""
    active = db.get_active_param_version()
    if not active or active["version"] == "v1":
        return None
    baseline_nav = active.get("baseline_nav")
    baseline_vni = active.get("baseline_vnindex")
    if not baseline_nav or float(baseline_nav) <= 0:
        return None

    nav_change = current_nav / float(baseline_nav) - 1.0
    vni_change = (
        (current_vnindex / float(baseline_vni) - 1.0)
        if (baseline_vni and float(baseline_vni) > 0)
        else 0.0
    )

    if nav_change <= -config.ROLLBACK_BOT_DD and vni_change > -config.ROLLBACK_VNINDEX_MAX_DD:
        prev = db.get_previous_param_version(active["version"])
        if not prev:
            return None
        prev_params = config.validate_strategy_params(json.loads(prev["params_json"]))
        reason = (
            f"AUTO-ROLLBACK {active['version']} -> {prev['version']}: "
            f"NAV giảm {nav_change*100:.2f}% kể từ khi nâng cấp trong khi VNINDEX chỉ biến động {vni_change*100:.2f}%."
        )
        db.rollback_to_param_version(prev["version"], active["version"], reason)
        config.save_strategy_params(
            {"version": prev["version"], "updated_at": config.now_vn_iso(), **prev_params},
            path=params_path,
        )
        db.log_event(
            event_type="AUTO_ROLLBACK",
            message=reason,
            trade_date=trade_date,
            severity="CRITICAL",
            details={
                "from_version": active["version"],
                "to_version": prev["version"],
                "nav_change_pct": round(nav_change * 100.0, 2),
                "vnindex_change_pct": round(vni_change * 100.0, 2),
            },
        )
        logger.warning(reason)
        return {
            "from_version": active["version"],
            "to_version": prev["version"],
            "reason": reason,
        }
    return None

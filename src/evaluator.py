"""60-Session Live Readiness Scorecard calibrated for v4.1 Final Monthly Rotation.

States: COLLECTING (blue) | GREEN | YELLOW | YELLOW_BEAR_DEFENSIVE (yellow) | RED.
Calibrated for low-turnover monthly momentum:
- Sample gate: >= 2 closed trades OR >= 3 rebalance months inside the 60-session window
- Drawdown gate: Bot MaxDD < 15.0%
- Severe DD warning gate: drawdown_warnings (DD >= 20%) == 0
- Integrity gate: 0 violations (T+2.5 / Sector Cap / Corporate Action)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

import config
from src.backtester import compute_curve_metrics, run_backtest
from src.database import Database


@dataclass
class GateResult:
    name: str
    passed: bool
    value_text: str
    target_text: str


@dataclass
class MetricScore:
    name: str
    value: float | None
    value_text: str
    grade: str  # XUẤT SẮC | ĐẠT | CHƯA ĐẠT | RỚT | N/A
    target_text: str


@dataclass
class EvaluationResult:
    status: str  # COLLECTING | GREEN | YELLOW | YELLOW_BEAR_DEFENSIVE | RED
    badge_text: str
    color: str  # blue | green | yellow | red
    trading_days: int
    window_target: int
    progress_pct: float
    summary_vi: str
    telegram_line: str
    gates: list[GateResult] = field(default_factory=list)
    metrics: list[MetricScore] = field(default_factory=list)
    raw_metrics: dict[str, Any] = field(default_factory=dict)


def evaluate_readiness(
    db: Database | None = None,
    nav_rows: list[dict[str, Any]] | None = None,
    closed_trades: list[dict[str, Any]] | None = None,
    kill_switch_triggers: int | None = None,
    drawdown_warnings: int | None = None,
    integrity_errors: int | None = None,
    latest_regime: str | None = None,
    backtest_return_pct: float | None = None,
    rebalance_months: int | None = None,
    price_data: dict[str, pd.DataFrame] | None = None,
    fundamentals_pit: dict[str, list[dict[str, Any]]] | None = None,
    strategy_params: dict[str, Any] | None = None,
) -> EvaluationResult:
    """Score live paper-trading readiness on the most recent 60 sessions."""
    if nav_rows is None and db is not None:
        nav_rows = db.get_nav_history(limit=config.EVAL_WINDOW_DAYS)
    nav_rows = list(nav_rows or [])[-config.EVAL_WINDOW_DAYS :]
    trading_days = len(nav_rows)
    start_date = str(nav_rows[0]["date"]) if nav_rows else None
    end_date = str(nav_rows[-1]["date"]) if nav_rows else None

    if closed_trades is None and db is not None:
        closed_trades = db.get_trades(side="SELL", start_date=start_date)
    closed_trades = list(closed_trades or [])

    if drawdown_warnings is not None:
        severe_dd_alerts = int(drawdown_warnings)
    elif kill_switch_triggers is not None:
        severe_dd_alerts = int(kill_switch_triggers)
    elif db is not None:
        severe_dd_alerts = db.get_state_int("drawdown_warnings", 0) + db.get_state_int("kill_switch_triggers", 0)
    else:
        severe_dd_alerts = 0

    if integrity_errors is None:
        integrity_errors = db.count_integrity_errors(start_date=start_date) if db is not None else 0

    if latest_regime is None:
        if nav_rows:
            latest_regime = str(nav_rows[-1].get("regime", "UPTREND"))
        elif db is not None:
            latest_regime = db.get_state("latest_regime", "UPTREND")
        else:
            latest_regime = "UPTREND"

    if rebalance_months is None:
        distinct_months = {str(r["date"])[:7] for r in nav_rows if r.get("date")}
        rebalance_months = len(distinct_months)

    nav_vals = [float(r["nav"]) for r in nav_rows]
    vni_vals = [float(r["vnindex_close"]) for r in nav_rows]
    m = compute_curve_metrics(nav_vals, vni_vals, closed_trades)

    alpha = m["alpha_pct"]
    sharpe = m["sharpe_ratio"]
    sortino = m["sortino_ratio"]
    pf = m["profit_factor"]
    win_rate = m["win_rate_pct"]
    payoff = m["payoff_ratio"]
    bot_ret = m["total_return_pct"]
    vni_ret = m["vnindex_return_pct"]
    bot_dd = m["max_drawdown_pct"]
    vni_dd = m["vnindex_max_drawdown_pct"]
    closed_count = len(closed_trades)

    if backtest_return_pct is None and db is not None and start_date and end_date and trading_days >= 2:
        try:
            pd_map = price_data if price_data is not None else db.get_all_prices()
            f_map = fundamentals_pit if fundamentals_pit is not None else db.get_all_fundamentals()
            sp = strategy_params if strategy_params is not None else config.load_strategy_params()
            active_params = {k: sp[k] for k in config.PARAM_BOUNDS}
            bt = run_backtest(
                price_data=pd_map,
                fundamentals_pit=f_map,
                params=active_params,
                start_date=start_date,
                end_date=end_date,
                initial_capital=nav_vals[0] if nav_vals else config.INITIAL_CAPITAL,
                use_fundamentals=any(bool(v) for v in f_map.values()),
            )
            backtest_return_pct = bt.total_return_pct
        except Exception:
            backtest_return_pct = None

    has_min_trades = closed_count >= config.EVAL_MIN_CLOSED_TRADES
    gate_sample_ok = has_min_trades or (rebalance_months >= config.EVAL_MIN_REBALANCE_MONTHS)
    gate_dd_ok = bot_dd < config.EVAL_MAX_DRAWDOWN_PCT
    gate_dd_warn_ok = severe_dd_alerts == 0
    gate_integrity_ok = integrity_errors == 0

    gates = [
        GateResult(
            name="Mẫu kiểm định (Lệnh đóng / Xoay vòng)",
            passed=gate_sample_ok,
            value_text=f"{closed_count} lệnh đóng · {rebalance_months} kỳ tháng",
            target_text=f">= {config.EVAL_MIN_CLOSED_TRADES} lệnh đóng hoặc >= {config.EVAL_MIN_REBALANCE_MONTHS} kỳ xoay vòng",
        ),
        GateResult(
            name="Drawdown kiểm soát",
            passed=gate_dd_ok,
            value_text=f"Bot -{bot_dd:.2f}% / VNI -{vni_dd:.2f}%",
            target_text=f"< {config.EVAL_MAX_DRAWDOWN_PCT:.0f}%",
        ),
        GateResult(
            name="Cảnh báo sụt giảm sâu (DD >= 20%)",
            passed=gate_dd_warn_ok,
            value_text=f"{severe_dd_alerts} lần",
            target_text="0 lần",
        ),
        GateResult(
            name="Lỗi toàn vẹn (T+2.5 / Sector / Cổ tức)",
            passed=gate_integrity_ok,
            value_text=f"{integrity_errors} lỗi",
            target_text="0 lỗi",
        ),
    ]

    if alpha > 3.5:
        alpha_grade = "XUẤT SẮC"
    elif alpha >= 1.5:
        alpha_grade = "ĐẠT"
    elif alpha < 0.0:
        alpha_grade = "RỚT"
    else:
        alpha_grade = "CHƯA ĐẠT"

    if sharpe > 1.8:
        sharpe_grade = "XUẤT SẮC"
    elif sharpe >= 1.2:
        sharpe_grade = "ĐẠT"
    elif sharpe < 0.8:
        sharpe_grade = "RỚT"
    else:
        sharpe_grade = "CHƯA ĐẠT"

    if sortino > 2.5:
        sortino_grade = "XUẤT SẮC"
    elif sortino >= 1.6:
        sortino_grade = "ĐẠT"
    elif sortino < 1.0:
        sortino_grade = "RỚT"
    else:
        sortino_grade = "CHƯA ĐẠT"

    if not has_min_trades:
        pf_grade = "N/A"
        pf_text = f"N/A ({closed_count}/{config.EVAL_MIN_CLOSED_TRADES} lệnh)"
        pw_grade = "N/A"
        pw_text = f"N/A ({closed_count}/{config.EVAL_MIN_CLOSED_TRADES} lệnh)"
    else:
        pf_text = f"{pf:.2f}"
        if pf > 1.8:
            pf_grade = "XUẤT SẮC"
        elif pf >= 1.4:
            pf_grade = "ĐẠT"
        elif pf < 1.15:
            pf_grade = "RỚT"
        else:
            pf_grade = "CHƯA ĐẠT"

        pw_text = f"{payoff:.2f} / {win_rate:.1f}%"
        if payoff >= 2.0 and win_rate >= 45.0:
            pw_grade = "XUẤT SẮC"
        elif payoff >= 1.6 and win_rate >= 40.0:
            pw_grade = "ĐẠT"
        elif payoff < 1.3:
            pw_grade = "RỚT"
        else:
            pw_grade = "CHƯA ĐẠT"

    if backtest_return_pct is None:
        drift_val: float | None = None
        drift_text = "N/A"
        drift_grade = "CHƯA ĐẠT"
    else:
        drift_val = round(bot_ret - backtest_return_pct, 2)
        drift_text = f"Thực {bot_ret:+.2f}% vs BT {backtest_return_pct:+.2f}%"
        if backtest_return_pct > 0:
            shortfall_ratio = (backtest_return_pct - bot_ret) / abs(backtest_return_pct)
            if bot_ret >= backtest_return_pct:
                drift_grade = "XUẤT SẮC"
            elif shortfall_ratio <= 0.25:
                drift_grade = "ĐẠT"
            elif shortfall_ratio > 0.35:
                drift_grade = "RỚT"
            else:
                drift_grade = "CHƯA ĐẠT"
        else:
            diff_pts = bot_ret - backtest_return_pct
            if diff_pts >= 0:
                drift_grade = "XUẤT SẮC"
            elif diff_pts >= -2.5:
                drift_grade = "ĐẠT"
            elif diff_pts < -3.5:
                drift_grade = "RỚT"
            else:
                drift_grade = "CHƯA ĐẠT"

    metrics = [
        MetricScore("Alpha vs VNINDEX", alpha, f"{alpha:+.2f}%", alpha_grade, "Đạt >= +1.5% | XS > +3.5%"),
        MetricScore("Sharpe Ratio", sharpe, f"{sharpe:.2f}", sharpe_grade, "Đạt >= 1.2 | XS > 1.8"),
        MetricScore("Sortino Ratio", sortino, f"{sortino:.2f}", sortino_grade, "Đạt >= 1.6 | XS > 2.5"),
        MetricScore("Profit Factor", pf if has_min_trades else None, pf_text, pf_grade, "Đạt >= 1.4 | XS > 1.8"),
        MetricScore("Payoff & Win Rate", payoff if has_min_trades else None, pw_text, pw_grade, "Đạt >= 1.6 & >= 40%"),
        MetricScore("Độ lệch vs Backtest", drift_val, drift_text, drift_grade, "Hụt <= 25% so với BT"),
    ]

    passed_metrics = sum(1 for x in metrics if x.grade in ("ĐẠT", "XUẤT SẮC"))
    progress_pct = round(min(100.0, trading_days / config.EVAL_WINDOW_DAYS * 100.0), 1)
    raw = {
        **m,
        "closed_trades": closed_count,
        "rebalance_months": rebalance_months,
        "backtest_return_pct": backtest_return_pct,
        "drawdown_warnings": severe_dd_alerts,
        "kill_switch_triggers": severe_dd_alerts,
        "integrity_errors": integrity_errors,
        "passed_metrics_count": passed_metrics,
        "latest_regime": latest_regime,
    }

    if trading_days < config.EVAL_WINDOW_DAYS:
        badge = f"ĐANG THU THẬP DỮ LIỆU ({trading_days}/{config.EVAL_WINDOW_DAYS} phiên)"
        summary = (
            f"Cần thêm {config.EVAL_WINDOW_DAYS - trading_days} phiên giao dịch để chấm điểm chính thức. "
            f"Tạm thời đạt {passed_metrics}/6 chỉ số, {closed_count} lệnh đóng."
        )
        return EvaluationResult(
            status="COLLECTING",
            badge_text=badge,
            color="blue",
            trading_days=trading_days,
            window_target=config.EVAL_WINDOW_DAYS,
            progress_pct=progress_pct,
            summary_vi=summary,
            telegram_line=f"📊 Sẵn sàng 60 phiên: {badge} | {passed_metrics}/6 chỉ số",
            gates=gates,
            metrics=metrics,
            raw_metrics=raw,
        )

    # Bear defensive exception: deep market drop (>= 8%), bot holds MaxDD <= 6%, few closed trades
    bear_defensive = (
        not has_min_trades
        and gate_dd_ok
        and gate_dd_warn_ok
        and gate_integrity_ok
        and vni_ret <= -8.0
        and bot_dd <= 6.0
    )
    if bear_defensive:
        badge = "ĐÈN VÀNG (ĐẠT PHÒNG THỦ - CHỜ THÊM LỆNH ĐÓNG)"
        summary = (
            f"Thị trường giảm sâu {vni_ret:.2f}%, nhưng Bot giữ MaxDD chỉ {bot_dd:.2f}% (<= 6%). "
            f"Mới có {closed_count} lệnh đóng, cần theo dõi thêm để kiểm định đầy đủ."
        )
        return EvaluationResult(
            status="YELLOW_BEAR_DEFENSIVE",
            badge_text=badge,
            color="yellow",
            trading_days=trading_days,
            window_target=config.EVAL_WINDOW_DAYS,
            progress_pct=100.0,
            summary_vi=summary,
            telegram_line=f"🟡 Sẵn sàng 60 phiên: {badge} | DD {bot_dd:.2f}% vs VNI {vni_ret:.2f}%",
            gates=gates,
            metrics=metrics,
            raw_metrics=raw,
        )

    all_gates_ok = gate_sample_ok and gate_dd_ok and gate_dd_warn_ok and gate_integrity_ok
    alpha_ok = alpha_grade in ("ĐẠT", "XUẤT SẮC")
    pf_ok = pf_grade in ("ĐẠT", "XUẤT SẮC")
    sharpe_ok = sharpe_grade in ("ĐẠT", "XUẤT SẮC")

    if all_gates_ok and has_min_trades and passed_metrics >= 5 and alpha_ok and pf_ok and sharpe_ok:
        badge = "ĐÈN XANH (ĐỦ CHUẨN TIỀN THẬT)"
        summary = (
            f"Đạt 4/4 cổng cứng và {passed_metrics}/6 chỉ số (Alpha {alpha:+.2f}%, "
            f"PF {pf:.2f}, Sharpe {sharpe:.2f}). Sẵn sàng giải ngân thử 50% vốn."
        )
        return EvaluationResult(
            status="GREEN",
            badge_text=badge,
            color="green",
            trading_days=trading_days,
            window_target=config.EVAL_WINDOW_DAYS,
            progress_pct=100.0,
            summary_vi=summary,
            telegram_line=f"🟢 Sẵn sàng 60 phiên: {badge} | {passed_metrics}/6 chỉ số | Alpha {alpha:+.2f}%",
            gates=gates,
            metrics=metrics,
            raw_metrics=raw,
        )

    red_reasons: list[str] = []
    if not all_gates_ok:
        failed_g = [g.name for g in gates if not g.passed]
        red_reasons.append(f"Rớt cổng cứng: {', '.join(failed_g)}")
    if has_min_trades and pf < 1.15:
        red_reasons.append(f"Profit Factor {pf:.2f} < 1.15")
    if alpha < 0.0 and latest_regime not in ("BEAR", "RISK_OFF", "DOWNTREND"):
        red_reasons.append(f"Alpha âm {alpha:+.2f}% ngoài chu kỳ giảm ({latest_regime})")

    if red_reasons:
        badge = "ĐÈN ĐỎ (DỪNG & ĐẠI TU)"
        summary = "; ".join(red_reasons) + "."
        return EvaluationResult(
            status="RED",
            badge_text=badge,
            color="red",
            trading_days=trading_days,
            window_target=config.EVAL_WINDOW_DAYS,
            progress_pct=100.0,
            summary_vi=summary,
            telegram_line=f"🔴 Sẵn sàng 60 phiên: {badge} | {summary}",
            gates=gates,
            metrics=metrics,
            raw_metrics=raw,
        )

    badge = "ĐÈN VÀNG (CHẠY TIẾP 30 PHIÊN)"
    if not has_min_trades:
        summary = (
            f"Đạt 4/4 cổng cứng ({rebalance_months} kỳ xoay vòng, MaxDD {bot_dd:.2f}%), "
            f"nhưng mới có {closed_count}/{config.EVAL_MIN_CLOSED_TRADES} lệnh đóng để xác nhận PF/Payoff. Chạy paper thêm 30 phiên."
        )
    else:
        missing = [m_item.name for m_item in metrics if m_item.grade not in ("ĐẠT", "XUẤT SẮC")]
        summary = (
            f"Đạt 4/4 cổng cứng nhưng chỉ đạt {passed_metrics}/6 chỉ số "
            f"(cần cải thiện: {', '.join(missing) or 'kiểm định thêm'}). Chạy paper thêm 30 phiên."
        )
    return EvaluationResult(
        status="YELLOW",
        badge_text=badge,
        color="yellow",
        trading_days=trading_days,
        window_target=config.EVAL_WINDOW_DAYS,
        progress_pct=100.0,
        summary_vi=summary,
        telegram_line=f"🟡 Sẵn sàng 60 phiên: {badge} | {passed_metrics}/6 chỉ số",
        gates=gates,
        metrics=metrics,
        raw_metrics=raw,
    )

"""Dashboard HTML generator (docs/index.html, Chart.js Dark Mode) and Telegram reporter."""

from __future__ import annotations

import html
import json
import logging
import traceback
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import requests

import config
from src.backtester import compute_curve_metrics
from src.database import Database
from src.evaluator import EvaluationResult, evaluate_readiness
from src.quant_engine import build_watchlist_radar as _build_watchlist_radar_pure

logger = logging.getLogger(__name__)


def _compute_drawdown_series(values: list[float]) -> list[float]:
    """Compute underwater drawdown series in percent (<= 0.0) relative to running peak."""
    peak = 0.0
    out: list[float] = []
    for raw in values:
        v = float(raw)
        if v > peak:
            peak = v
        if peak <= 0.0:
            out.append(0.0)
        else:
            out.append(round(((v / peak) - 1.0) * 100.0, 2))
    return out


def build_watchlist_radar(
    db: Database,
    as_of_date: str | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load DB data read-only and compute the 25-stock Quant Radar snapshot (PIT_45D causal)."""
    if not as_of_date:
        nav_rows = db.get_nav_history()
        if nav_rows:
            as_of_date = str(nav_rows[-1]["date"])
        else:
            as_of_date = db.get_latest_cached_date(config.BENCHMARK_TICKER) or config.now_vn().date().isoformat()

    if params is None:
        params_cfg = config.load_strategy_params()
        active_params = {k: params_cfg[k] for k in config.PARAM_BOUNDS}
    else:
        active_params = dict(params)

    held_tickers = {p["ticker"] for p in db.get_positions()}
    price_data = db.get_all_prices(end_date=as_of_date)
    fundamentals_map = {
        t: db.get_latest_fundamental_pit(t, as_of_date)
        for t in config.WATCHLIST
    }
    return _build_watchlist_radar_pure(
        price_data=price_data,
        fundamentals_map=fundamentals_map,
        params=active_params,
        held_tickers=held_tickers,
        as_of_date=as_of_date,
        watchlist=config.WATCHLIST,
        use_fundamentals=True,
    )


def compute_rebalance_countdown(
    as_of_date: str,
    session_of_month: int | None = None,
) -> dict[str, Any]:
    """Estimate next monthly rebalance date (1st weekday of next month) and countdown."""
    try:
        cur_d = date.fromisoformat(as_of_date[:10])
    except ValueError:
        cur_d = config.now_vn().date()

    if cur_d.month == 12:
        nxt = date(cur_d.year + 1, 1, 1)
    else:
        nxt = date(cur_d.year, cur_d.month + 1, 1)
    while nxt.weekday() >= 5:  # Skip Saturday/Sunday
        nxt += timedelta(days=1)
    days_left = max(0, (nxt - cur_d).days)

    if session_of_month is not None and 1 <= session_of_month <= config.REBALANCE_WINDOW_SESSIONS:
        label = f"Cửa sổ xoay vòng: phiên {session_of_month}/{config.REBALANCE_WINDOW_SESSIONS}"
        in_window = True
    else:
        label = f"Xoay vòng tiếp: ~{nxt.isoformat()} (còn {days_left} ngày)"
        in_window = False

    return {
        "as_of_date": cur_d.isoformat(),
        "next_rebalance_est_date": nxt.isoformat(),
        "calendar_days_left": days_left,
        "in_window": in_window,
        "label": label,
    }


def compute_system_health(
    db: Database,
    as_of_date: str,
    reference_date: date | None = None,
) -> dict[str, Any]:
    """Inspect read-only data freshness, BCTC coverage, Gemini model, and session warnings."""
    ref_d = reference_date or config.now_vn().date()
    try:
        cur_d = date.fromisoformat(as_of_date[:10])
        price_lag_days = max(0, (ref_d - cur_d).days)
    except ValueError:
        price_lag_days = 0
    price_stale = price_lag_days >= config.STALE_DATA_ALERT_DAYS

    last_fund_sync = db.get_cache_meta("last_fundamentals_sync_date", "") or ""
    fund_all = db.get_all_fundamentals()
    fund_coverage = sum(1 for t in config.WATCHLIST if len(fund_all.get(t, [])) >= 4)
    if not last_fund_sync:
        fund_lag_days: int | None = None
        fund_stale = fund_coverage < len(config.WATCHLIST)
    else:
        try:
            fund_lag_days = max(0, (ref_d - date.fromisoformat(last_fund_sync[:10])).days)
            fund_stale = fund_lag_days > (config.FUNDAMENTALS_REFRESH_DAYS + 5) or fund_coverage < len(config.WATCHLIST)
        except ValueError:
            fund_lag_days = None
            fund_stale = True

    events = db.get_system_events(limit=200)
    today_warnings = sum(
        1
        for e in events
        if str(e.get("trade_date")) == as_of_date
        and str(e.get("severity")) in ("WARNING", "CRITICAL")
    )
    primary_source = (db.get_cache_meta(f"price_source:{config.BENCHMARK_TICKER}", "") or "DNSE").upper()
    gemini_model = config.get_gemini_model()

    return {
        "as_of_date": as_of_date,
        "primary_source": primary_source,
        "price_lag_days": price_lag_days,
        "price_stale": price_stale,
        "last_fund_sync": last_fund_sync or "Seed",
        "fund_lag_days": fund_lag_days,
        "fund_coverage": fund_coverage,
        "fund_total": len(config.WATCHLIST),
        "fund_stale": fund_stale,
        "gemini_model": gemini_model,
        "today_warnings": today_warnings,
    }


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def _fmt_vnd(val: float | int | None) -> str:
    if val is None:
        return "0"
    return f"{float(val):,.0f}"


def _badge_color_css(color: str) -> tuple[str, str, str]:
    mapping = {
        "green": ("#052e16", "#22c55e", "#bbf7d0"),
        "yellow": ("#422006", "#eab308", "#fef08a"),
        "red": ("#450a0a", "#ef4444", "#fecaca"),
        "blue": ("#172554", "#3b82f6", "#bfdbfe"),
    }
    return mapping.get(color, ("#1e293b", "#94a3b8", "#e2e8f0"))


def _grade_pill(grade: str) -> str:
    if grade == "XUẤT SẮC":
        cls = "pill-excel"
    elif grade == "ĐẠT":
        cls = "pill-pass"
    elif grade == "RỚT":
        cls = "pill-fail"
    else:
        cls = "pill-warn"
    return f'<span class="pill {cls}">{_esc(grade)}</span>'


def render_dashboard_html(
    db: Database,
    evaluation: EvaluationResult | None = None,
    output_path: Path = config.DASHBOARD_HTML_PATH,
) -> Path:
    """Generate responsive Dark Mode docs/index.html with Readiness Scorecard and Chart.js."""
    if evaluation is None:
        evaluation = evaluate_readiness(db=db)

    nav_rows = db.get_nav_history()
    positions = db.get_positions()
    pending = db.get_active_pending_orders()
    trades = db.get_trades(limit=50, desc=True)
    closed_sells = db.get_trades(side="SELL")
    lessons = db.get_active_lessons()
    events = db.get_system_events(limit=80)

    metrics = compute_curve_metrics(
        [float(r["nav"]) for r in nav_rows],
        [float(r["vnindex_close"]) for r in nav_rows],
        closed_sells,
    )

    latest_nav = nav_rows[-1] if nav_rows else None
    nav_val = float(latest_nav["nav"]) if latest_nav else db.get_cash()
    cash_val = float(latest_nav["cash"]) if latest_nav else db.get_cash()
    equity_val = float(latest_nav["equity_value"]) if latest_nav else 0.0
    bot_ret = float(latest_nav["bot_return_pct"]) if latest_nav else 0.0
    vni_ret = float(latest_nav["vnindex_return_pct"]) if latest_nav else 0.0
    alpha = float(latest_nav["alpha_pct"]) if latest_nav else 0.0
    regime = str(latest_nav["regime"]) if latest_nav else db.get_state("latest_regime", "UPTREND")
    param_ver = str(latest_nav["param_version"]) if latest_nav else db.get_state("active_param_version", "v1")
    last_rebal = db.get_state("last_rebalance_date", "") or "Chưa xoay vòng"
    b_above = (
        int(latest_nav["breadth_above_sma50"])
        if (latest_nav and latest_nav.get("breadth_above_sma50") is not None)
        else db.get_state_int("latest_breadth_above", 0)
    )
    b_total = (
        int(latest_nav["breadth_total"])
        if (latest_nav and latest_nav.get("breadth_total") is not None)
        else db.get_state_int("latest_breadth_total", len(config.WATCHLIST))
    )
    b_pct = (
        float(latest_nav["breadth_pct"])
        if (latest_nav and latest_nav.get("breadth_pct") is not None)
        else db.get_state_float("latest_breadth_pct", (b_above / b_total * 100.0) if b_total > 0 else 0.0)
    )
    dd_warn_active = db.get_state_int("drawdown_warning_active", 0) == 1
    dd_badge_html = (
        '<span class="pill pill-warn">DRAWDOWN WARNING (>=20%)</span>'
        if dd_warn_active
        else ""
    )
    breadth_cls = "pill-pass" if b_pct >= 40.0 else "pill-warn"
    breadth_text = f"Market Breadth: {b_above}/{b_total} mã > SMA50 ({b_pct:.1f}%)"
    total_fees = db.get_state_float("cumulative_fees_vnd", 0.0)
    total_taxes = db.get_state_float("cumulative_taxes_vnd", 0.0)
    total_slip = db.get_state_float("cumulative_slippage_vnd", 0.0)
    total_costs = total_fees + total_taxes + total_slip
    updated_str = latest_nav["date"] if latest_nav else config.now_vn().strftime("%Y-%m-%d")

    radar = build_watchlist_radar(db=db, as_of_date=updated_str)
    rebal_info = compute_rebalance_countdown(updated_str)
    health = compute_system_health(db=db, as_of_date=updated_str)

    bg_c, border_c, text_c = _badge_color_css(evaluation.color)
    regime_cls = {
        "UPTREND": "pill-pass",
        "DOWNTREND": "pill-warn",
        "RISK_ON": "pill-pass",
        "RISK_OFF": "pill-warn",
        "BULL": "pill-pass",
        "SIDEWAY": "pill-warn",
        "BEAR": "pill-fail",
    }.get(regime, "pill-info")
    regime_label = (
        f"VNINDEX {'>=' if regime == 'UPTREND' else '<'} SMA200 ({regime})"
        if regime in ("UPTREND", "DOWNTREND")
        else f"Bối cảnh: {regime}"
    )

    labels_json = json.dumps([r["date"] for r in nav_rows])
    bot_series_json = json.dumps([round(float(r["bot_return_pct"]), 2) for r in nav_rows])
    vni_series_json = json.dumps([round(float(r["vnindex_return_pct"]), 2) for r in nav_rows])
    bot_dd_json = json.dumps(_compute_drawdown_series([float(r["nav"]) for r in nav_rows]))
    vni_dd_json = json.dumps(_compute_drawdown_series([float(r["vnindex_close"]) for r in nav_rows]))

    gates_html = "".join(
        f"""
        <div class="gate-item {'gate-pass' if g.passed else 'gate-fail'}">
            <div>
                <div class="gate-name">{_esc(g.name)}</div>
                <div class="gate-sub">{_esc(g.value_text)} · Chuẩn: {_esc(g.target_text)}</div>
            </div>
            <span class="pill {'pill-pass' if g.passed else 'pill-fail'}">{'PASS' if g.passed else 'FAIL'}</span>
        </div>
        """
        for g in evaluation.gates
    )

    metrics_rows_html = "".join(
        f"""
        <tr>
            <td>{_esc(m.name)}</td>
            <td class="num">{_esc(m.value_text)}</td>
            <td class="muted">{_esc(m.target_text)}</td>
            <td>{_grade_pill(m.grade)}</td>
        </tr>
        """
        for m in evaluation.metrics
    )

    if positions:
        pos_rows_html = "".join(
            f"""
            <tr>
                <td><strong>{_esc(p['ticker'])}</strong></td>
                <td>{_esc(p['sector'])}</td>
                <td class="num">{int(p['quantity']):,}</td>
                <td class="num">{_fmt_vnd(p['entry_price'])}</td>
                <td class="num">{_fmt_vnd(p['last_known_close'])}</td>
                <td class="num {'pos' if p['last_known_close'] >= p['entry_price'] else 'neg'}">{((p['last_known_close']/p['entry_price'])-1)*100:+.2f}%</td>
                <td class="num">{f"{float(p['mom_score'])*100:+.1f}%" if p.get('mom_score') is not None else '—'}</td>
                <td class="num">{float(p['stop_loss_pct'])*100:.0f}%</td>
                <td>{_esc(p['entry_date'])}</td>
            </tr>
            """
            for p in positions
        )
    else:
        pos_rows_html = '<tr><td colspan="9" class="empty">Không có vị thế đang mở.</td></tr>'

    if pending:
        pend_rows_html = "".join(
            f"""
            <tr>
                <td>{_esc(o['created_date'])}</td>
                <td><span class="pill {'pill-pass' if o['side']=='BUY' else 'pill-fail'}">{_esc(o['side'])}</span></td>
                <td><strong>{_esc(o['ticker'])}</strong></td>
                <td class="num">{int(o['quantity']):,}</td>
                <td class="num">{_fmt_vnd(o['est_price'])}</td>
                <td class="num">{f"{float(o['mom_score'])*100:+.1f}%" if o.get('mom_score') is not None else (f"{float(o['rs_score']):+.3f}" if o.get('rs_score') is not None else '—')}</td>
                <td>{_esc(o['status'])}</td>
                <td>{_esc(o['reason'])}</td>
            </tr>
            """
            for o in pending
        )
    else:
        pend_rows_html = '<tr><td colspan="8" class="empty">Không có lệnh chờ khớp sáng mai.</td></tr>'

    if trades:
        trade_rows_html = "".join(
            f"""
            <tr>
                <td>{_esc(t['date'])}</td>
                <td><span class="pill {'pill-pass' if t['side']=='BUY' else 'pill-fail'}">{_esc(t['side'])}</span></td>
                <td><strong>{_esc(t['ticker'])}</strong></td>
                <td class="num">{int(t['quantity']):,}</td>
                <td class="num">{_fmt_vnd(t['fill_price'])}</td>
                <td class="num">{_fmt_vnd(t['fee_vnd']+t['tax_vnd']+t['slippage_vnd'])}</td>
                <td class="num {'pos' if (t.get('realized_pnl_vnd') or 0) > 0 else ('neg' if (t.get('realized_pnl_vnd') or 0) < 0 else '')}">{(_fmt_vnd(t['realized_pnl_vnd']) + f" ({t['realized_pnl_pct']:+.2f}%)") if t.get('realized_pnl_vnd') is not None else '—'}</td>
                <td class="muted">{_esc(t['reason'])}</td>
            </tr>
            """
            for t in trades
        )
    else:
        trade_rows_html = '<tr><td colspan="8" class="empty">Chưa có giao dịch khớp lệnh.</td></tr>'

    if lessons:
        lessons_html = "".join(
            f"""
            <tr>
                <td><strong>{_esc(l['ticker'])}</strong></td>
                <td>{_esc(l['sector'])}</td>
                <td class="num">{int(l['weight'])}/5</td>
                <td>{_esc(l['lesson_text'])}</td>
            </tr>
            """
            for l in lessons[: config.MAX_ACTIVE_LESSONS]
        )
    else:
        lessons_html = '<tr><td colspan="4" class="empty">Chưa có bài học AI nào được ghi nhận.</td></tr>'

    if events:
        today_events_count = sum(1 for e in events if str(e.get("trade_date")) == updated_str)
        warn_events_count = sum(
            1 for e in events if str(e.get("severity")) in ("WARNING", "CRITICAL")
        )
        events_html = "".join(
            f"""
            <tr data-date="{_esc(e['trade_date'])}" data-severity="{_esc(e['severity'])}" data-type="{_esc(e['event_type'])}" data-important="{'1' if (str(e['trade_date']) == updated_str or str(e['event_type']) != 'DATA_SOURCE_FAILOVER') else '0'}">
                <td class="muted">{_esc(e['trade_date'])}</td>
                <td><span class="pill {'pill-fail' if e['severity']=='CRITICAL' else ('pill-warn' if e['severity']=='WARNING' else 'pill-info')}">{_esc(e['event_type'])}</span></td>
                <td>{_esc(e.get('ticker') or '—')}</td>
                <td>{_esc(e['message'])}</td>
            </tr>
            """
            for e in events
        )
        events_html += (
            '<tr id="eventsEmptyRow" style="display:none;"><td colspan="4" class="empty">'
            'Không có sự kiện khớp bộ lọc hiện tại.</td></tr>'
        )
    else:
        today_events_count = 0
        warn_events_count = 0
        events_html = '<tr><td colspan="4" class="empty">Chưa có sự kiện hệ thống.</td></tr>'

    # Watchlist Momentum Radar rows (25 HOSE leaders)
    radar_rows = radar.get("rows", [])
    radar_sectors = sorted({str(r["sector"]) for r in radar_rows})
    radar_sector_options = "".join(
        f'<option value="{_esc(s)}">{_esc(s)}</option>' for s in radar_sectors
    )
    if radar_rows:
        radar_rows_html = "".join(
            f"""
            <tr data-qualified="{'1' if r['qualified'] else '0'}" data-pit="{'1' if r['pit_ok'] else '0'}" data-near="{'1' if (r['dist_sma200_pct'] is not None and float(r['dist_sma200_pct']) > -5.0) else '0'}" data-sector="{_esc(r['sector'])}" data-mom="{r['mom_score'] if r['mom_score'] is not None else -999}" data-dist="{r['dist_sma200_pct'] if r['dist_sma200_pct'] is not None else -999}">
                <td class="num muted">{f"#{r['rank']}" if r['rank'] is not None else '—'}</td>
                <td><strong>{_esc(r['ticker'])}</strong></td>
                <td class="muted">{_esc(r['sector'])}</td>
                <td class="num">{_fmt_vnd(r['close']) if r['close'] is not None else '—'}</td>
                <td class="num {'pos' if (r['dist_sma200_pct'] is not None and r['dist_sma200_pct'] > 0) else ('neg' if (r['dist_sma200_pct'] is not None and r['dist_sma200_pct'] <= 0) else '')}">{f"{float(r['dist_sma200_pct']):+.1f}%" if r['dist_sma200_pct'] is not None else '—'}</td>
                <td class="num {'pos' if (r['mom_score'] is not None and r['mom_score'] > 0) else ('neg' if (r['mom_score'] is not None and r['mom_score'] <= 0) else '')}">{f"{float(r['mom_score'])*100:+.1f}%" if r['mom_score'] is not None else '—'}</td>
                <td class="num muted">{f"{float(r['value_20d'])/1e9:.0f}B" if r.get('value_20d') else '—'}</td>
                <td class="muted" style="font-size:0.78rem;">{_esc(r['fund_summary'])}</td>
                <td><span class="pill {_esc(r['status_cls'])}">{_esc(r['status_label'])}</span><div class="muted" style="font-size:0.72rem;margin-top:2px;">{_esc(r['reason'])}</div></td>
            </tr>
            """
            for r in radar_rows
        )
        radar_rows_html += (
            '<tr id="radarEmptyRow" style="display:none;"><td colspan="9" class="empty">'
            'Không có mã nào khớp bộ lọc hiện tại.</td></tr>'
        )
    else:
        radar_rows_html = '<tr><td colspan="9" class="empty">Chưa có dữ liệu Radar 25 mã.</td></tr>'

    # System Health tiles
    price_health_pill = (
        f'<span class="pill pill-warn">TRỄ {health["price_lag_days"]} NGÀY</span>'
        if health["price_stale"]
        else '<span class="pill pill-pass">TƯƠI</span>'
    )
    fund_health_pill = (
        '<span class="pill pill-warn">CẦN ĐỒNG BỘ</span>'
        if health["fund_stale"]
        else '<span class="pill pill-pass">SẴN SÀNG</span>'
    )
    warn_health_pill = (
        f'<span class="pill pill-warn">{health["today_warnings"]} cảnh báo</span>'
        if health["today_warnings"] > 0
        else '<span class="pill pill-pass">0 cảnh báo</span>'
    )
    rebal_pill_cls = "pill-pass" if rebal_info["in_window"] else "pill-info"

    doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VN Paper Trader v4.1 Final — Q1 Skip-1M Monthly Momentum Dashboard</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
  <style>
    :root {{
      --bg: #0b1120; --card: #111827; --border: #1f2937; --text: #e5e7eb;
      --muted: #94a3b8; --green: #22c55e; --red: #ef4444; --blue: #3b82f6; --yellow: #eab308;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.45;
    }}
    .container {{ max-width: 1280px; margin: 0 auto; padding: 16px; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; margin-bottom: 16px; padding-bottom: 12px; border-bottom: 1px solid var(--border);
    }}
    h1 {{ margin: 0; font-size: 1.35rem; }}
    h2 {{ margin: 0 0 12px; font-size: 1.05rem; color: #f8fafc; }}
    .meta {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: 0.85rem; color: var(--muted); }}
    .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 16px; }}
    .scorecard {{ background: linear-gradient(135deg, {bg_c} 0%, #111827 75%); border: 1px solid {border_c}; }}
    .score-header {{ display: flex; flex-wrap: wrap; justify-content: space-between; gap: 10px; align-items: center; }}
    .score-badge {{
      display: inline-block; padding: 6px 12px; border-radius: 999px; font-weight: 700;
      font-size: 0.9rem; background: {bg_c}; border: 1px solid {border_c}; color: {text_c};
    }}
    .progress-wrap {{ background: #1f2937; border-radius: 999px; height: 10px; margin: 12px 0; overflow: hidden; }}
    .progress-bar {{ height: 100%; background: {border_c}; width: {evaluation.progress_pct}%; transition: width 0.4s; }}
    .gates-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; margin-top: 12px; }}
    .gate-item {{
      display: flex; justify-content: space-between; align-items: center; gap: 8px;
      padding: 10px 12px; border-radius: 8px; background: rgba(15, 23, 42, 0.75); border: 1px solid var(--border);
    }}
    .gate-name {{ font-size: 0.85rem; font-weight: 600; }}
    .gate-sub {{ font-size: 0.75rem; color: var(--muted); }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 16px; }}
    .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }}
    .kpi-label {{ font-size: 0.75rem; color: var(--muted); margin-bottom: 4px; }}
    .kpi-val {{ font-size: 1.15rem; font-weight: 700; }}
    .health-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; }}
    .health-tile {{
      display: flex; justify-content: space-between; align-items: center; gap: 8px;
      padding: 10px 12px; border-radius: 8px; background: rgba(15, 23, 42, 0.75); border: 1px solid var(--border);
    }}
    .health-title {{ font-size: 0.78rem; font-weight: 600; color: #f8fafc; }}
    .health-sub {{ font-size: 0.73rem; color: var(--muted); margin-top: 2px; }}
    .toolbar {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px; }}
    .card-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 10px; }}
    .card-head h2 {{ margin: 0; }}
    .filter-btn {{
      background: #1e293b; color: #cbd5e1; border: 1px solid #334155; border-radius: 999px;
      padding: 5px 12px; font-size: 0.76rem; font-weight: 600; cursor: pointer;
    }}
    .filter-btn:hover {{ background: #334155; }}
    .filter-btn.active {{ background: #1d4ed8; border-color: #3b82f6; color: #ffffff; }}
    .filter-select {{
      background: #0f172a; color: #e5e7eb; border: 1px solid #334155; border-radius: 8px;
      padding: 5px 10px; font-size: 0.78rem;
    }}
    .pos {{ color: var(--green); }} .neg {{ color: var(--red); }} .muted {{ color: var(--muted); }}
    .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
    .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; white-space: nowrap; }}
    .pill-excel {{ background: #064e3b; color: #6ee7b7; border: 1px solid #10b981; }}
    .pill-pass {{ background: #052e16; color: #86efac; border: 1px solid #22c55e; }}
    .pill-warn {{ background: #422006; color: #fde047; border: 1px solid #eab308; }}
    .pill-fail {{ background: #450a0a; color: #fca5a5; border: 1px solid #ef4444; }}
    .pill-info {{ background: #172554; color: #93c5fd; border: 1px solid #3b82f6; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }}
    th {{ color: var(--muted); font-weight: 600; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.03em; }}
    .empty {{ text-align: center; color: var(--muted); padding: 16px; }}
    .chart-box {{ position: relative; height: 300px; }}
    .chart-box-sm {{ position: relative; height: 210px; }}
    footer {{ text-align: center; color: var(--muted); font-size: 0.78rem; padding: 16px 0; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>VN Paper Trader v4.1 Final (Q1 Skip-1M Momentum)</h1>
        <div class="meta">Cập nhật: {_esc(updated_str)} · Xoay vòng gần nhất: {_esc(last_rebal)} · Tiền mặt: {_fmt_vnd(cash_val)} VND · Cổ phiếu: {_fmt_vnd(equity_val)} VND</div>
      </div>
      <div class="meta">
        <span class="pill {regime_cls}">{_esc(regime_label)}</span>
        <span class="pill {breadth_cls}">{_esc(breadth_text)}</span>
        <span class="pill {rebal_pill_cls}">{_esc(rebal_info['label'])}</span>
        {dd_badge_html}
        <span class="pill pill-info">Params: {_esc(param_ver)}</span>
      </div>
    </header>
    <section class="card scorecard">
      <div class="score-header">
        <div>
          <h2 style="margin-bottom:4px;">Bảng Chấm Điểm Sẵn Sàng Tiền Thật (60 Phiên)</h2>
          <div class="muted" style="font-size:0.86rem;">{_esc(evaluation.summary_vi)}</div>
        </div>
        <span class="score-badge">{_esc(evaluation.badge_text)}</span>
      </div>
      <div class="progress-wrap"><div class="progress-bar"></div></div>
      <div class="gates-grid">{gates_html}</div>
      <div class="table-wrap" style="margin-top:14px;">
        <table>
          <thead><tr><th>Chỉ số (Rf=5%/năm)</th><th class="num">Giá trị</th><th>Ngưỡng chuẩn</th><th>Đánh giá</th></tr></thead>
          <tbody>{metrics_rows_html}</tbody>
        </table>
      </div>
    </section>
    <section class="kpi-grid">
      <div class="kpi"><div class="kpi-label">Tổng NAV</div><div class="kpi-val">{_fmt_vnd(nav_val)}</div></div>
      <div class="kpi"><div class="kpi-label">Lãi / Lỗ (%)</div><div class="kpi-val {'pos' if bot_ret >= 0 else 'neg'}">{bot_ret:+.2f}%</div></div>
      <div class="kpi"><div class="kpi-label">Alpha vs VNINDEX</div><div class="kpi-val {'pos' if alpha >= 0 else 'neg'}">{alpha:+.2f}%</div></div>
      <div class="kpi"><div class="kpi-label">Sharpe Ratio</div><div class="kpi-val">{metrics['sharpe_ratio']:.2f}</div></div>
      <div class="kpi"><div class="kpi-label">Sortino Ratio</div><div class="kpi-val">{metrics['sortino_ratio']:.2f}</div></div>
      <div class="kpi"><div class="kpi-label">Calmar Ratio</div><div class="kpi-val">{metrics['calmar_ratio']:.2f}</div></div>
      <div class="kpi"><div class="kpi-label">Profit Factor</div><div class="kpi-val">{metrics['profit_factor']:.2f}</div></div>
      <div class="kpi"><div class="kpi-label">Win Rate (%)</div><div class="kpi-val">{metrics['win_rate_pct']:.1f}%</div></div>
      <div class="kpi"><div class="kpi-label">Max Drawdown</div><div class="kpi-val neg">-{metrics['max_drawdown_pct']:.2f}%</div></div>
      <div class="kpi"><div class="kpi-label">Phí + Thuế + Trượt giá</div><div class="kpi-val">{_fmt_vnd(total_costs)}</div></div>
    </section>
    <section class="card">
      <div class="health-grid">
        <div class="health-tile">
          <div><div class="health-title">Dữ liệu Giá (OHLCV)</div><div class="health-sub">Nguồn: {_esc(health['primary_source'])} · Phiên {_esc(health['as_of_date'])}</div></div>
          {price_health_pill}
        </div>
        <div class="health-tile">
          <div><div class="health-title">Dữ liệu BCTC (PIT 45d)</div><div class="health-sub">{health['fund_coverage']}/{health['fund_total']} mã · Đồng bộ: {_esc(health['last_fund_sync'])}</div></div>
          {fund_health_pill}
        </div>
        <div class="health-tile">
          <div><div class="health-title">Gemini AI Brake</div><div class="health-sub">{_esc(health['gemini_model'])} · RSS Grounding</div></div>
          <span class="pill pill-info">Fail-Safe ON</span>
        </div>
        <div class="health-tile">
          <div><div class="health-title">Sức khỏe Phiên {_esc(health['as_of_date'])}</div><div class="health-sub">Kiểm tra cảnh báo & lỗi dữ liệu</div></div>
          {warn_health_pill}
        </div>
      </div>
    </section>
    <section class="card"><h2>Tăng trưởng NAV Bot vs VNINDEX (%)</h2><div class="chart-box"><canvas id="navChart"></canvas></div></section>
    <section class="card"><h2>Biểu đồ Sụt giảm từ Đỉnh — Drawdown (%)</h2><div class="chart-box-sm"><canvas id="ddChart"></canvas></div></section>
    <section class="card"><h2>Vị Thế Đang Mở ({len(positions)})</h2><div class="table-wrap"><table><thead><tr><th>Mã</th><th>Ngành</th><th class="num">KL</th><th class="num">Giá vốn</th><th class="num">Giá hiện tại</th><th class="num">P/L</th><th class="num">Mom Score</th><th class="num">Cat Stop</th><th>Ngày khớp</th></tr></thead><tbody>{pos_rows_html}</tbody></table></div></section>
    <section class="card"><h2>Lệnh Chờ Khớp Sáng Mai ({len(pending)})</h2><div class="table-wrap"><table><thead><tr><th>Ngày tạo</th><th>Chiều</th><th>Mã</th><th class="num">KL</th><th class="num">Giá ước tính</th><th class="num">Mom Score</th><th>Trạng thái</th><th>Lý do</th></tr></thead><tbody>{pend_rows_html}</tbody></table></div></section>
    <section class="card">
      <div class="card-head">
        <h2>Radar Động Lượng 25 Mã HOSE (PIT 45d · Skip-1M)</h2>
        <div class="meta">
          <span class="pill pill-excel">Đạt chuẩn: {radar['qualified_count']}/{radar['total_count']}</span>
          <span class="pill pill-pass">Đạt BCTC: {radar['pit_pass_count']}/{radar['total_count']}</span>
          <span class="pill pill-info">&gt; SMA200: {radar['above_sma200_count']}/{radar['total_count']}</span>
          <span class="pill pill-info">Rank Buffer: Top {radar['rank_buffer']}</span>
        </div>
      </div>
      <div class="toolbar" id="radarToolbar">
        <button type="button" class="filter-btn active" data-radar-filter="all">Tất cả ({radar['total_count']})</button>
        <button type="button" class="filter-btn" data-radar-filter="qualified">Đạt chuẩn ({radar['qualified_count']})</button>
        <button type="button" class="filter-btn" data-radar-filter="pit">Đạt BCTC ({radar['pit_pass_count']})</button>
        <button type="button" class="filter-btn" data-radar-filter="near">Cận SMA200 (&gt; -5%)</button>
        <select id="radarSectorFilter" class="filter-select" aria-label="Lọc ngành">
          <option value="ALL">Tất cả ngành</option>
          {radar_sector_options}
        </select>
      </div>
      <div class="table-wrap">
        <table id="radarTable">
          <thead><tr><th class="num">Rank</th><th>Mã</th><th>Ngành</th><th class="num">Giá</th><th class="num">% vs SMA200</th><th class="num">Skip-1M</th><th class="num">GTGD 20p</th><th>BCTC (PIT 45d)</th><th>Trạng thái / Lý do</th></tr></thead>
          <tbody>{radar_rows_html}</tbody>
        </table>
      </div>
    </section>
    <section class="card"><h2>Lịch Sử Giao Dịch (50 lệnh gần nhất)</h2><div class="table-wrap"><table><thead><tr><th>Ngày</th><th>Chiều</th><th>Mã</th><th class="num">KL</th><th class="num">Giá khớp</th><th class="num">Chi phí</th><th class="num">P/L thực nhận</th><th>Lý do</th></tr></thead><tbody>{trade_rows_html}</tbody></table></div></section>
    <section class="card"><h2>Kho Kinh Nghiệm AI ({len(lessons)}/{config.MAX_ACTIVE_LESSONS})</h2><div class="table-wrap"><table><thead><tr><th>Mã</th><th>Ngành</th><th class="num">Trọng số</th><th>Bài học</th></tr></thead><tbody>{lessons_html}</tbody></table></div></section>
    <section class="card">
      <div class="card-head">
        <h2>Nhật Ký Sự Kiện Hệ Thống</h2>
        <div class="toolbar" id="eventsToolbar" style="margin-bottom:0;">
          <button type="button" class="filter-btn active" data-event-filter="important">Quan trọng &amp; Gần đây</button>
          <button type="button" class="filter-btn" data-event-filter="today">Hôm nay ({today_events_count})</button>
          <button type="button" class="filter-btn" data-event-filter="warn">Cảnh báo / Lỗi ({warn_events_count})</button>
          <button type="button" class="filter-btn" data-event-filter="all">Tất cả ({len(events)})</button>
        </div>
      </div>
      <div class="table-wrap">
        <table id="eventsTable">
          <thead><tr><th>Ngày</th><th>Loại sự kiện</th><th>Mã</th><th>Nội dung</th></tr></thead>
          <tbody>{events_html}</tbody>
        </table>
      </div>
    </section>
    <footer>vn-paper-trader v4.1 Final · Q1 Skip-1M Monthly Momentum · 25 HOSE Leaders · PIT 45d · T+1 Open · Slippage 0.3% · Lô 100 · T+2.5 · VNINDEX {vni_ret:+.2f}%</footer>
  </div>
  <script>
    const labels = {labels_json};
    const botData = {bot_series_json};
    const vniData = {vni_series_json};
    const botDdData = {bot_dd_json};
    const vniDdData = {vni_dd_json};
    const latestDate = {json.dumps(updated_str)};
    const ctx = document.getElementById('navChart').getContext('2d');
    new Chart(ctx, {{
      type: 'line',
      data: {{
        labels,
        datasets: [
          {{ label: 'Bot NAV (%)', data: botData, borderColor: '#22c55e', backgroundColor: 'rgba(34, 197, 94, 0.12)', borderWidth: 2, tension: 0.2, fill: true, pointRadius: labels.length > 30 ? 0 : 3 }},
          {{ label: 'VNINDEX (%)', data: vniData, borderColor: '#3b82f6', borderWidth: 2, borderDash: [5, 4], tension: 0.2, fill: false, pointRadius: labels.length > 30 ? 0 : 3 }}
        ]
      }},
      options: {{
        responsive: true, maintainAspectRatio: false,
        interaction: {{ mode: 'index', intersect: false }},
        plugins: {{ legend: {{ labels: {{ color: '#cbd5e1' }} }} }},
        scales: {{
          x: {{ ticks: {{ color: '#94a3b8' }}, grid: {{ color: '#1f2937' }} }},
          y: {{ ticks: {{ color: '#94a3b8', callback: v => v + '%' }}, grid: {{ color: '#1f2937' }} }}
        }}
      }}
    }});
    const ddCtx = document.getElementById('ddChart').getContext('2d');
    new Chart(ddCtx, {{
      type: 'line',
      data: {{
        labels,
        datasets: [
          {{ label: 'Bot Drawdown (%)', data: botDdData, borderColor: '#ef4444', backgroundColor: 'rgba(239, 68, 68, 0.18)', borderWidth: 2, tension: 0.2, fill: true, pointRadius: labels.length > 30 ? 0 : 3 }},
          {{ label: 'VNINDEX Drawdown (%)', data: vniDdData, borderColor: '#3b82f6', backgroundColor: 'rgba(59, 130, 246, 0.08)', borderWidth: 1.5, borderDash: [5, 4], tension: 0.2, fill: true, pointRadius: labels.length > 30 ? 0 : 2 }}
        ]
      }},
      options: {{
        responsive: true, maintainAspectRatio: false,
        interaction: {{ mode: 'index', intersect: false }},
        plugins: {{ legend: {{ labels: {{ color: '#cbd5e1' }} }} }},
        scales: {{
          x: {{ ticks: {{ color: '#94a3b8' }}, grid: {{ color: '#1f2937' }} }},
          y: {{ suggestedMax: 0, ticks: {{ color: '#94a3b8', callback: v => v + '%' }}, grid: {{ color: '#1f2937' }} }}
        }}
      }}
    }});

    // Radar 25-stock filter controls
    (function() {{
      const radarBtns = document.querySelectorAll('[data-radar-filter]');
      const sectorSel = document.getElementById('radarSectorFilter');
      const radarRows = Array.from(document.querySelectorAll('#radarTable tbody tr[data-sector]'));
      const radarEmpty = document.getElementById('radarEmptyRow');
      let activeFilter = 'all';
      function applyRadarFilter() {{
        const sec = sectorSel ? sectorSel.value : 'ALL';
        let visible = 0;
        radarRows.forEach(tr => {{
          const matchSec = sec === 'ALL' || tr.dataset.sector === sec;
          let matchMode = true;
          if (activeFilter === 'qualified') matchMode = tr.dataset.qualified === '1';
          else if (activeFilter === 'pit') matchMode = tr.dataset.pit === '1';
          else if (activeFilter === 'near') matchMode = tr.dataset.near === '1';
          const show = matchSec && matchMode;
          tr.style.display = show ? '' : 'none';
          if (show) visible += 1;
        }});
        if (radarEmpty) radarEmpty.style.display = visible === 0 ? '' : 'none';
      }}
      radarBtns.forEach(btn => {{
        btn.addEventListener('click', () => {{
          radarBtns.forEach(b => b.classList.remove('active'));
          btn.classList.add('active');
          activeFilter = btn.dataset.radarFilter;
          applyRadarFilter();
        }});
      }});
      if (sectorSel) sectorSel.addEventListener('change', applyRadarFilter);
      applyRadarFilter();
    }})();

    // System events filter controls (default: Quan trọng & Gần đây)
    (function() {{
      const evBtns = document.querySelectorAll('[data-event-filter]');
      const evRows = Array.from(document.querySelectorAll('#eventsTable tbody tr[data-date]'));
      const evEmpty = document.getElementById('eventsEmptyRow');
      let activeEv = 'important';
      function applyEventsFilter() {{
        let visible = 0;
        evRows.forEach(tr => {{
          let show = true;
          if (activeEv === 'important') show = tr.dataset.important === '1';
          else if (activeEv === 'today') show = tr.dataset.date === latestDate;
          else if (activeEv === 'warn') show = tr.dataset.severity === 'WARNING' || tr.dataset.severity === 'CRITICAL';
          tr.style.display = show ? '' : 'none';
          if (show) visible += 1;
        }});
        if (evEmpty) evEmpty.style.display = visible === 0 ? '' : 'none';
      }}
      evBtns.forEach(btn => {{
        btn.addEventListener('click', () => {{
          evBtns.forEach(b => b.classList.remove('active'));
          btn.classList.add('active');
          activeEv = btn.dataset.eventFilter;
          applyEventsFilter();
        }});
      }});
      applyEventsFilter();
    }})();
  </script>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(doc, encoding="utf-8")
    return output_path


def format_telegram_summary(session_result: dict[str, Any], evaluation: EvaluationResult) -> str:
    b_above = session_result.get("breadth_above_sma50")
    b_total = session_result.get("breadth_total")
    b_pct = session_result.get("breadth_pct")
    breadth_str = (
        f"Market Breadth: {b_above}/{b_total} mã > SMA50 ({b_pct:.1f}%)"
        if (b_above is not None and b_total is not None and b_pct is not None)
        else "Market Breadth: N/A"
    )
    last_rebal = session_result.get("last_rebalance_date") or "Chưa xoay vòng"
    reg = str(session_result.get("regime", "UPTREND"))
    vni_cmp = ">=" if session_result.get("vni_above_sma200", reg == "UPTREND") else "<"

    lines = [
        f"📈 VN Paper Trader v4.1 Final ({session_result['trade_date']}) | VNI {vni_cmp} SMA200 ({reg}) | {session_result['param_version']}",
        f"🌐 {breadth_str} | Xoay vòng gần nhất: {last_rebal}",
        f"💰 NAV: {_fmt_vnd(session_result['nav'])} VND ({session_result['bot_return_pct']:+.2f}%) | Alpha: {session_result['alpha_pct']:+.2f}%",
        f"📉 DD: {session_result['drawdown_pct']:.2f}% | Khớp: {len(session_result.get('filled_trades', []))} | Chờ MUA: {len(session_result.get('new_buy_orders', []))} | Chờ BÁN: {len(session_result.get('new_sell_orders', []))}",
    ]

    radar_summary = session_result.get("radar_summary")
    if isinstance(radar_summary, dict):
        q_cnt = int(radar_summary.get("qualified_count", 0))
        t_cnt = int(radar_summary.get("total_count", len(config.WATCHLIST)))
        leaders = radar_summary.get("top_leaders") or []
        if q_cnt > 0 and leaders:
            leader_txt = ", ".join(
                f"{x['ticker']} ({float(x['mom_score'])*100:+.1f}%)"
                for x in leaders[:3]
                if x.get("mom_score") is not None
            )
            if leader_txt:
                lines.append(f"🎯 Radar: {q_cnt}/{t_cnt} đạt chuẩn | Top: {leader_txt}")
        elif leaders:
            near_parts = []
            for x in leaders[:3]:
                d_txt = f"{float(x['dist_sma200_pct']):+.1f}%" if x.get("dist_sma200_pct") is not None else "N/A"
                if x.get("mom_score") is not None:
                    near_parts.append(f"{x['ticker']} ({d_txt}, M:{float(x['mom_score'])*100:+.1f}%)")
                else:
                    near_parts.append(f"{x['ticker']} ({d_txt})")
            lines.append(f"🎯 Radar: 0/{t_cnt} đạt chuẩn | Sát SMA200: {', '.join(near_parts)}")

    for buy in session_result.get("new_buy_orders", [])[:5]:
        ms = f"{float(buy['mom_score'])*100:+.1f}%" if buy.get("mom_score") is not None else "N/A"
        max_gap_price = float(buy["est_price"]) * config.MAX_BUY_OPEN_GAP_RATIO
        ai_part = (
            f" | AI: SAFE {int(buy['ai_risk_score'])}/10"
            if buy.get("ai_risk_score") is not None
            else ""
        )
        lines.append(
            f"🟢 Chờ MUA {buy['ticker']} ({buy['quantity']:,} cp @ {_fmt_vnd(buy['est_price'])} "
            f"| Max Gap +3.5%: {_fmt_vnd(max_gap_price)} | Skip-1M: {ms}{ai_part})"
        )
    for alert in session_result.get("alerts", [])[:5]:
        lines.append(f"⚠️ {alert}")
    lines.append(evaluation.telegram_line)
    dash_url = config.get_dashboard_url()
    if dash_url:
        lines.append(f"🔗 Dashboard: {dash_url}")
    return "\n".join(lines)


def format_review_telegram(report: dict[str, Any]) -> str:
    """Format concise weekly Sunday lesson-compression summary for Telegram."""
    return (
        f"🧠 VN Paper Trader v4.1 — Nén Bài Học AI ({config.now_vn().strftime('%Y-%m-%d')})\n"
        f"📚 Bài học kích hoạt: {report.get('before', 0)} → {report.get('after', 0)}/{config.MAX_ACTIVE_LESSONS}\n"
        f"⚙️ Phương thức: {report.get('method', 'N/A')}"
    )


def format_optimize_telegram(report: dict[str, Any]) -> str:
    """Format monthly Multi-Fold Walk-Forward optimization report for Telegram."""
    cp = report.get("champion_oos") or {}
    ch = report.get("challenger_oos") or {}
    decision = str(report.get("decision", "KEEP CHAMPION"))
    icon = "🚀" if decision == "PROMOTE" else "🛡️"
    lines = [
        f"{icon} VN Paper Trader v4.1 — Walk-Forward ({config.now_vn().strftime('%Y-%m-%d')})",
        f"📌 Quyết định: {decision}"
        + (f" ({report['promoted_version']})" if report.get("promoted_version") else ""),
        f"📊 Folds: {len(report.get('folds', []))} | Grid: {report.get('grid_size', 0)} tổ hợp | BCTC: {report.get('pit_mode', 'N/A')}",
    ]
    if cp and ch:
        lines.append(
            f"🏆 Champion OOS: {cp.get('return_pct', 0.0):+.2f}% | DD {cp.get('max_dd_pct', 0.0):.2f}% | PF {cp.get('profit_factor', 0.0):.2f}"
        )
        lines.append(
            f"⚔️ Challenger OOS: {ch.get('return_pct', 0.0):+.2f}% | DD {ch.get('max_dd_pct', 0.0):.2f}% | PF {ch.get('profit_factor', 0.0):.2f}"
        )
    if report.get("reason"):
        lines.append(f"📝 Lý do: {report['reason']}")
    return "\n".join(lines)


def format_crash_alert(mode: str, exc: BaseException, tb_str: str) -> str:
    """Format urgent Telegram [CRASH ALERT] with mode, VN timestamp, error type, and last 5 traceback lines."""
    tb_lines = [line for line in (tb_str or "").splitlines() if line.strip()]
    tail_5 = "\n".join(tb_lines[-5:]) if tb_lines else f"{type(exc).__name__}: {exc}"
    return (
        f"🚨 [CRASH ALERT] vn-paper-trader\n"
        f"Mode: {mode}\n"
        f"Giờ VN: {config.now_vn_iso()}\n"
        f"Lỗi: {type(exc).__name__}: {exc}\n"
        f"Traceback (5 dòng cuối):\n{tail_5}"
    )


def send_crash_alert(
    mode: str,
    exc: BaseException,
    tb_str: str | None = None,
    dry_run: bool = False,
) -> tuple[str, bool]:
    """Build and dispatch urgent [CRASH ALERT] to Telegram safely without swallowing original crash."""
    formatted_tb = tb_str if tb_str is not None else traceback.format_exc()
    msg = format_crash_alert(mode, exc, formatted_tb)
    sent = False
    try:
        sent = send_telegram_message(msg, dry_run=dry_run)
    except Exception as send_exc:
        logger.error("Failed sending crash alert: %s", send_exc)
    return msg, sent


def send_telegram_message(text: str, dry_run: bool = False) -> bool:
    token = config.get_telegram_bot_token()
    chat_id = config.get_telegram_chat_id()
    if dry_run or not token or not chat_id:
        logger.info("Telegram preview (not sent):\n%s", text)
        return False
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        resp = requests.post(
            url,
            json={"chat_id": chat_id, "text": text, "disable_web_page_preview": True},
            timeout=15,
        )
        resp.raise_for_status()
        return True
    except Exception as exc:
        logger.warning("Failed sending Telegram message: %s", exc)
        return False

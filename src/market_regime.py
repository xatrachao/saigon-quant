"""Informational Market Context Classifier for v4.1 Final (VNINDEX vs SMA200 + 25-stock Breadth).

In v4.1 Final (Q1 core), market regime & breadth provide transparent macro context for
docs/index.html and Telegram reports, WITHOUT locking buys or forcing mid-month sells.
Stock-level Close > SMA200 naturally scales cash exposure during broad downturns.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import pandas as pd

import config


@dataclass(frozen=True)
class MarketRegimeResult:
    """Snapshot of informational VNINDEX trend context and 25-stock Market Breadth."""

    regime: str  # UPTREND | DOWNTREND (informational context only)
    date: str
    close: float
    sma50: float
    sma200: float
    daily_return: float
    volume: float
    vol_sma20: float
    max_positions: int
    max_weight: float
    reason: str
    vni_above_sma200: bool = True
    breadth_above_sma50: int = 0
    breadth_total: int = 0
    breadth_pct: float | None = None


def enrich_vnindex_indicators(vnindex_df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly causal SMA50, SMA200, Vol SMA20, and daily_return to VNINDEX frame."""
    df = vnindex_df.sort_values("date").reset_index(drop=True).copy()
    df["sma50"] = df["close"].rolling(50, min_periods=50).mean()
    df["sma200"] = df["close"].rolling(200, min_periods=200).mean()
    df["vol_sma20"] = df["volume"].rolling(20, min_periods=20).mean()
    df["daily_return"] = df["close"].pct_change()
    return df


def compute_market_breadth(
    latest_indicators: dict[str, pd.Series],
    watchlist: list[str] | None = None,
) -> tuple[int, int, float | None]:
    """Compute strictly causal Day-T breadth: fraction of watchlist with Close[T] > SMA50[T]."""
    target = watchlist if watchlist is not None else config.WATCHLIST
    above = 0
    total = 0
    for ticker in target:
        row = latest_indicators.get(ticker)
        if row is None or row.empty:
            continue
        close = row.get("close")
        sma50 = row.get("sma50")
        if pd.isna(close) or pd.isna(sma50):
            continue
        total += 1
        if float(close) > float(sma50):
            above += 1
    pct = (above / total) if total > 0 else None
    return above, total, pct


def classify_regime_from_row(
    row: pd.Series,
    breadth_above: int = 0,
    breadth_total: int = 0,
) -> MarketRegimeResult:
    """Compute informational VNINDEX vs SMA200 context + Market Breadth (never locks buys)."""
    close = float(row["close"])
    sma50 = float(row["sma50"]) if pd.notna(row.get("sma50")) else None
    sma200 = float(row["sma200"]) if pd.notna(row.get("sma200")) else None
    ret = float(row["daily_return"]) if pd.notna(row.get("daily_return")) else 0.0
    vol = float(row["volume"]) if pd.notna(row.get("volume")) else 0.0
    vol_sma20 = float(row["vol_sma20"]) if pd.notna(row.get("vol_sma20")) else 0.0
    dt_str = str(row["date"])[:10]

    breadth_pct = (breadth_above / breadth_total) if breadth_total > 0 else None

    if sma200 is not None:
        vni_above_sma200 = bool(close >= sma200)
    elif sma50 is not None:
        vni_above_sma200 = bool(close >= sma50)
    else:
        vni_above_sma200 = True

    regime = "UPTREND" if vni_above_sma200 else "DOWNTREND"
    s200_str = f"{sma200:.1f}" if sma200 is not None else "N/A"
    b_desc = (
        f", Breadth {breadth_above}/{breadth_total} ({breadth_pct*100:.1f}%)"
        if breadth_pct is not None
        else ""
    )
    cmp_sym = ">=" if vni_above_sma200 else "<"
    reason = f"Bối cảnh {regime}: VNINDEX ({close:.1f}) {cmp_sym} SMA200 ({s200_str}){b_desc} [Chỉ hiển thị]"

    cfg = config.REGIME_CONFIG[regime]
    return MarketRegimeResult(
        regime=regime,
        date=dt_str,
        close=close,
        sma50=sma50 if sma50 is not None else float("nan"),
        sma200=sma200 if sma200 is not None else float("nan"),
        daily_return=ret,
        volume=vol,
        vol_sma20=vol_sma20,
        max_positions=int(cfg["max_positions"]),
        max_weight=float(cfg["max_weight"]),
        reason=reason,
        vni_above_sma200=vni_above_sma200,
        breadth_above_sma50=breadth_above,
        breadth_total=breadth_total,
        breadth_pct=breadth_pct,
    )


def apply_breadth_filter(
    regime: MarketRegimeResult,
    above_sma50: int,
    total_valid: int,
) -> MarketRegimeResult:
    """Attach freshly computed watchlist breadth to informational MarketRegimeResult."""
    breadth_pct = (above_sma50 / total_valid) if total_valid > 0 else None
    s200_str = f"{regime.sma200:.1f}" if pd.notna(regime.sma200) else "N/A"
    cmp_sym = ">=" if regime.vni_above_sma200 else "<"
    b_desc = (
        f", Breadth {above_sma50}/{total_valid} ({breadth_pct*100:.1f}%)"
        if breadth_pct is not None
        else ""
    )
    reason = f"Bối cảnh {regime.regime}: VNINDEX ({regime.close:.1f}) {cmp_sym} SMA200 ({s200_str}){b_desc} [Chỉ hiển thị]"
    return replace(
        regime,
        max_positions=config.MAX_POSITIONS,
        max_weight=config.TARGET_WEIGHT,
        reason=reason,
        breadth_above_sma50=above_sma50,
        breadth_total=total_valid,
        breadth_pct=breadth_pct,
    )


def classify_market_regime(
    vnindex_df: pd.DataFrame,
    as_of_date: str | None = None,
    latest_indicators: dict[str, pd.Series] | None = None,
) -> MarketRegimeResult:
    """Compute informational VNINDEX vs SMA200 context + Breadth as of as_of_date."""
    above, total = 0, 0
    if latest_indicators is not None:
        above, total, _ = compute_market_breadth(latest_indicators)

    if vnindex_df is None or vnindex_df.empty:
        fallback = pd.Series(
            {
                "date": as_of_date or config.now_vn().date().isoformat(),
                "close": 0.0,
                "sma50": float("nan"),
                "sma200": float("nan"),
                "daily_return": 0.0,
                "volume": 0.0,
                "vol_sma20": 0.0,
            }
        )
        return classify_regime_from_row(fallback, above, total)

    df = vnindex_df.sort_values("date").copy()
    if as_of_date is not None:
        df = df[df["date"] <= as_of_date]
    if df.empty:
        fallback = pd.Series(
            {
                "date": as_of_date or config.now_vn().date().isoformat(),
                "close": 0.0,
                "sma50": float("nan"),
                "sma200": float("nan"),
                "daily_return": 0.0,
                "volume": 0.0,
                "vol_sma20": 0.0,
            }
        )
        return classify_regime_from_row(fallback, above, total)

    enriched = enrich_vnindex_indicators(df)
    return classify_regime_from_row(enriched.iloc[-1], above, total)

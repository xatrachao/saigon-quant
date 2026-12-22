"""Vietnam stock market data fetcher with vnstock primary, public API fallbacks, SQLite caching, and Data Sanity Guard."""

from __future__ import annotations

import logging
import time
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import requests

import config
from src.database import Database

logger = logging.getLogger(__name__)

_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
}


def _epoch_to_vn_date(ts: float | int) -> str:
    return datetime.fromtimestamp(float(ts), tz=config.VN_TZ).strftime("%Y-%m-%d")


def _quarter_end_date(year: int, quarter: int) -> date:
    if quarter == 1:
        return date(year, 3, 31)
    if quarter == 2:
        return date(year, 6, 30)
    if quarter == 3:
        return date(year, 9, 30)
    return date(year, 12, 31)


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def normalize_ohlcv_units(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Normalize equity prices to native VND while leaving index points untouched."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    out = df.copy()
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["date"] = out["date"].astype(str).str.slice(0, 10)
    out = out.dropna(subset=["date", "open", "high", "low", "close", "volume"])
    out = out.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)

    if ticker != config.BENCHMARK_TICKER and not out.empty:
        median_close = float(out["close"].median())
        if 0 < median_close < 1000.0:
            for col in ("open", "high", "low", "close"):
                out[col] = (out[col] * 1000.0).round(2)
    return out


def detect_price_anomalies(
    df: pd.DataFrame,
    ticker: str,
    threshold: float = 0.10,
) -> list[dict[str, Any]]:
    """Scan an OHLCV DataFrame for abnormal single-session close jumps (> threshold, default 10%)."""
    if df is None or df.empty or len(df) < 2:
        return []
    ordered = df.sort_values("date").reset_index(drop=True)
    closes = pd.to_numeric(ordered["close"], errors="coerce")
    dates = ordered["date"].astype(str)
    anomalies: list[dict[str, Any]] = []
    for i in range(1, len(ordered)):
        prev_c = closes.iloc[i - 1]
        curr_c = closes.iloc[i]
        if pd.isna(prev_c) or pd.isna(curr_c) or prev_c <= 0 or curr_c <= 0:
            continue
        pct_move = float(curr_c / prev_c - 1.0)
        if abs(pct_move) > threshold:
            anomalies.append(
                {
                    "ticker": ticker,
                    "date": str(dates.iloc[i])[:10],
                    "prev_date": str(dates.iloc[i - 1])[:10],
                    "prev_close": round(float(prev_c), 2),
                    "close": round(float(curr_c), 2),
                    "return_pct": round(pct_move * 100.0, 2),
                }
            )
    return anomalies


def check_source_scale_mismatch(
    existing_df: pd.DataFrame,
    incoming_df: pd.DataFrame,
    ticker: str,
    existing_source: str = "",
    incoming_source: str = "",
    diff_threshold: float = config.CORPORATE_ACTION_DIFF_THRESHOLD,
) -> tuple[bool, float | None, str]:
    """Split/Source Mismatch Guard detecting scale divergence between cached and incoming bars.

    Returns (is_mismatch, ratio_api_over_db, detail_message).
    """
    if ticker == config.BENCHMARK_TICKER or existing_df.empty or incoming_df.empty:
        return False, None, ""
    merged = existing_df[["date", "close"]].merge(
        incoming_df[["date", "close"]],
        on="date",
        suffixes=("_db", "_api"),
    )
    if merged.empty:
        return False, None, ""
    merged = merged.sort_values("date")
    last_row = merged.iloc[-1]
    db_close = float(last_row["close_db"])
    api_close = float(last_row["close_api"])
    if db_close <= 0 or api_close <= 0:
        return False, None, ""
    ratio = api_close / db_close
    if abs(ratio - 1.0) <= diff_threshold:
        return False, ratio, ""

    src_diff = bool(existing_source and incoming_source and existing_source != incoming_source)
    if src_diff:
        msg = (
            f"SPLIT/SOURCE MISMATCH {ticker}: lệch thang giá {(ratio-1)*100:+.2f}% giữa nguồn cũ "
            f"({existing_source}) và nguồn mới ({incoming_source}) tại {last_row['date']} "
            f"(DB={db_close:,.0f} vs API={api_close:,.0f}) — chặn ghi đè trộn nguồn."
        )
        return True, ratio, msg
    return False, ratio, ""


def audit_price_cache(
    db: Database,
    tickers: list[str] | None = None,
    threshold: float = 0.10,
) -> dict[str, list[dict[str, Any]]]:
    """Audit all cached tickers in SQLite price_cache for unadjusted split/source jumps (>10%)."""
    target = tickers if tickers is not None else [*config.WATCHLIST, config.BENCHMARK_TICKER]
    report: dict[str, list[dict[str, Any]]] = {}
    for t in target:
        df = db.get_prices(t)
        found = detect_price_anomalies(df, t, threshold=threshold)
        if found:
            report[t] = found
    return report


def validate_ohlcv_bars(
    df: pd.DataFrame,
    ticker: str,
    existing_prev_close: float | None = None,
    is_corporate_action: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Data Sanity Guard rejecting invalid prices, broken OHLC envelopes, or >7.2% HOSE jumps."""
    warnings: list[str] = []
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"]), warnings

    valid_rows: list[dict[str, Any]] = []
    prev_close = existing_prev_close

    for _, row in df.sort_values("date").iterrows():
        o = _safe_float(row["open"])
        h = _safe_float(row["high"])
        l = _safe_float(row["low"])
        c = _safe_float(row["close"])
        v = _safe_float(row["volume"])
        d = str(row["date"])[:10]

        if o is None or h is None or l is None or c is None or v is None:
            warnings.append(f"{ticker} {d}: NaN/null OHLCV rejected")
            continue
        if o <= 0 or h <= 0 or l <= 0 or c <= 0:
            warnings.append(f"{ticker} {d}: non-positive price rejected ({o}, {h}, {l}, {c})")
            continue
        if v < 0:
            warnings.append(f"{ticker} {d}: negative volume rejected ({v})")
            continue
        if h < l:
            warnings.append(f"{ticker} {d}: high < low rejected ({h} < {l})")
            continue
        if h < max(o, c) * 0.999 or l > min(o, c) * 1.001:
            warnings.append(
                f"{ticker} {d}: OHLC envelope violation rejected (O={o}, H={h}, L={l}, C={c})"
            )
            continue

        if (
            ticker != config.BENCHMARK_TICKER
            and prev_close is not None
            and prev_close > 0
            and not is_corporate_action
        ):
            daily_move = abs(c / prev_close - 1.0)
            if daily_move > config.SANITY_MAX_DAILY_MOVE:
                warnings.append(
                    f"{ticker} {d}: single-session move {daily_move*100:.2f}% exceeds HOSE ±7.2% limit "
                    f"(prev={prev_close:.0f}, close={c:.0f})"
                )
                continue

        valid_rows.append(
            {"date": d, "open": o, "high": h, "low": l, "close": c, "volume": v}
        )
        prev_close = c

    if not valid_rows:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"]), warnings
    return pd.DataFrame(valid_rows), warnings


class MarketDataFetcher:
    """Fetches OHLCV and fundamental data with retry, backoff, and multi-source fallback."""

    def __init__(
        self,
        request_delay: float = 0.25,
        timeout: int = 15,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        sources: list[str] | None = None,
    ) -> None:
        self.request_delay = request_delay
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.sources = [s.upper() for s in sources] if sources else list(config.PUBLIC_OHLCV_SOURCES)
        self.fundamental_sources = list(config.FUNDAMENTAL_SOURCES)
        self.vnstock_v6_sources = list(config.VNSTOCK_V6_SOURCES)
        self.vnstock_legacy_sources = list(config.VNSTOCK_LEGACY_SOURCES)
        self.session = requests.Session()
        self.session.headers.update(_DEFAULT_HEADERS)
        self._vnstock_available: bool | None = None

    def _retry_call(self, fn: Any, label: str) -> Any:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
                sleep_s = self.retry_base_delay * (2 ** attempt)
                logger.debug("Retry %d/%d for %s after error: %s", attempt + 1, self.max_retries, label, exc)
                if attempt < self.max_retries - 1 and sleep_s > 0:
                    time.sleep(sleep_s)
        raise RuntimeError(f"Failed {label} after {self.max_retries} attempts: {last_exc}")

    # --- Primary: vnstock (supports v6 Market sources & legacy v3/v4 VCI/TCBS) ---
    def _fetch_ohlcv_vnstock(
        self, ticker: str, start_date: str, end_date: str, source: str | None = None
    ) -> tuple[pd.DataFrame, str]:
        if self._vnstock_available is False:
            raise RuntimeError("vnstock not usable without API keys")
        try:
            import vnstock  # type: ignore[import-not-found]
        except Exception as exc:
            self._vnstock_available = False
            raise RuntimeError(f"vnstock import failed: {exc}") from exc

        if hasattr(vnstock, "Market"):
            market_cls = getattr(vnstock, "Market")
            src_list = [source.lower()] if source else self.vnstock_v6_sources
            last_err: Exception | None = None
            for src in src_list:
                try:
                    m = market_cls(src)
                    node = m.index(ticker) if ticker == config.BENCHMARK_TICKER else m.equity(ticker)
                    df = node.ohlcv(start=start_date, end=end_date, interval="1D")
                    if df is not None and not df.empty:
                        return self._standardize_vnstock_df(df, ticker), f"vnstock:{src}"
                except Exception as exc:
                    last_err = exc
                    continue
            if source is None:
                self._vnstock_available = False
            raise RuntimeError(f"vnstock v6 sources unavailable ({last_err})")

        if hasattr(vnstock, "Vnstock"):
            src_list = [source.upper()] if source else self.vnstock_legacy_sources
            last_err = None
            for src in src_list:
                try:
                    stock = vnstock.Vnstock().stock(symbol=ticker, source=src)
                    df = stock.quote.history(start=start_date, end=end_date, interval="1D")
                    if df is not None and not df.empty:
                        return self._standardize_vnstock_df(df, ticker), f"vnstock:{src}"
                except Exception as exc:
                    last_err = exc
                    continue
            raise RuntimeError(f"vnstock legacy sources failed ({last_err})")

        self._vnstock_available = False
        raise RuntimeError("Unsupported vnstock interface")

    def _standardize_vnstock_df(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        cols = {c.lower(): c for c in df.columns}
        date_col = cols.get("time") or cols.get("date") or cols.get("tradingdate")
        if not date_col:
            raise ValueError(f"No date column in vnstock DataFrame: {list(df.columns)}")
        out = pd.DataFrame(
            {
                "date": pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d"),
                "open": df[cols["open"]],
                "high": df[cols["high"]],
                "low": df[cols["low"]],
                "close": df[cols["close"]],
                "volume": df[cols["volume"]],
            }
        )
        return normalize_ohlcv_units(out, ticker)

    # --- Fallback 1: Vietcap (VCI) OHLC (native VND for stocks, points for VNINDEX) ---
    def _fetch_ohlcv_vci(self, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        start_dt = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=config.VN_TZ)
        end_dt = datetime.strptime(end_date, "%Y-%m-%d").replace(hour=23, minute=59, tzinfo=config.VN_TZ)
        days_span = max(30, (end_dt - start_dt).days + 20)
        count_back = min(2000, int(days_span * 0.78) + 25)
        url = "https://trading.vietcap.com.vn/api/chart/OHLCChart/gap-chart"
        payload = {
            "timeFrame": "ONE_DAY",
            "symbols": [ticker],
            "to": int(end_dt.timestamp()),
            "countBack": count_back,
        }
        headers = {
            "Content-Type": "application/json",
            "Origin": "https://trading.vietcap.com.vn",
            "Referer": "https://trading.vietcap.com.vn/",
        }
        resp = self.session.post(url, json=payload, headers=headers, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, list) or not data or not data[0].get("t"):
            raise ValueError(f"Empty VCI OHLC response for {ticker}")
        item = data[0]
        df = pd.DataFrame(
            {
                "date": [_epoch_to_vn_date(t) for t in item["t"]],
                "open": item["o"],
                "high": item["h"],
                "low": item["l"],
                "close": item["c"],
                "volume": item["v"],
            }
        )
        df = df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()
        return normalize_ohlcv_units(df, ticker)

    # --- Fallback 2: DNSE Entrade Chart API ---
    def _fetch_ohlcv_dnse(self, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        start_ts = int(datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=config.VN_TZ).timestamp())
        end_ts = int(
            datetime.strptime(end_date, "%Y-%m-%d").replace(hour=23, minute=59, tzinfo=config.VN_TZ).timestamp()
        )
        endpoint = "index" if ticker == config.BENCHMARK_TICKER else "stock"
        url = (
            f"https://services.entrade.com.vn/chart-api/v2/ohlcs/{endpoint}"
            f"?from={start_ts}&to={end_ts}&symbol={ticker}&resolution=1D"
        )
        headers = {
            "Origin": "https://www.dnse.com.vn",
            "Referer": "https://www.dnse.com.vn/",
        }
        resp = self.session.get(url, headers=headers, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        if not data or not data.get("t"):
            raise ValueError(f"Empty DNSE response for {ticker}")
        df = pd.DataFrame(
            {
                "date": [_epoch_to_vn_date(t) for t in data["t"]],
                "open": data["o"],
                "high": data["h"],
                "low": data["l"],
                "close": data["c"],
                "volume": data["v"],
            }
        )
        df = df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()
        return normalize_ohlcv_units(df, ticker)

    # --- Fallback 3: SSI iBoard Chart API ---
    def _fetch_ohlcv_ssi(self, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        start_ts = int(datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=config.VN_TZ).timestamp())
        end_ts = int(
            datetime.strptime(end_date, "%Y-%m-%d").replace(hour=23, minute=59, tzinfo=config.VN_TZ).timestamp()
        )
        url = (
            f"https://iboard-api.ssi.com.vn/statistics/charts/history"
            f"?resolution=1D&symbol={ticker}&from={start_ts}&to={end_ts}"
        )
        headers = {
            "Origin": "https://iboard.ssi.com.vn",
            "Referer": "https://iboard.ssi.com.vn/",
        }
        resp = self.session.get(url, headers=headers, timeout=self.timeout)
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("data") or {}
        if not data.get("t"):
            raise ValueError(f"Empty SSI response for {ticker}")
        df = pd.DataFrame(
            {
                "date": [_epoch_to_vn_date(t) for t in data["t"]],
                "open": data["o"],
                "high": data["h"],
                "low": data["l"],
                "close": data["c"],
                "volume": data["v"],
            }
        )
        df = df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()
        return normalize_ohlcv_units(df, ticker)

    def _fetch_ohlcv_tcbs(self, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        start_ts = int(datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=config.VN_TZ).timestamp())
        end_ts = int(
            datetime.strptime(end_date, "%Y-%m-%d").replace(hour=23, minute=59, tzinfo=config.VN_TZ).timestamp()
        )
        url = (
            f"https://apifull.tcbs.com.vn/standard-chart/v1/hchart/history"
            f"?symbol={ticker}&resolution=D&from={start_ts}&to={end_ts}"
        )
        resp = self.session.get(url, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict) or not data.get("t"):
            raise ValueError(f"Empty TCBS response for {ticker}")
        df = pd.DataFrame(
            {
                "date": [_epoch_to_vn_date(t) for t in data["t"]],
                "open": data["o"],
                "high": data["h"],
                "low": data["l"],
                "close": data["c"],
                "volume": data["v"],
            }
        )
        df = df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()
        return normalize_ohlcv_units(df, ticker)

    def _build_provider_chain(self, ticker: str, start_date: str, end_date: str) -> list[tuple[str, Any]]:
        dispatch: dict[str, Any] = {
            "VCI": lambda: self._retry_call(lambda: self._fetch_ohlcv_vci(ticker, start_date, end_date), f"vci:{ticker}"),
            "DNSE": lambda: self._retry_call(lambda: self._fetch_ohlcv_dnse(ticker, start_date, end_date), f"dnse:{ticker}"),
            "SSI": lambda: self._retry_call(lambda: self._fetch_ohlcv_ssi(ticker, start_date, end_date), f"ssi:{ticker}"),
            "TCBS": lambda: self._retry_call(lambda: self._fetch_ohlcv_tcbs(ticker, start_date, end_date), f"tcbs:{ticker}"),
        }
        chain: list[tuple[str, Any]] = []
        if self._vnstock_available is not False:
            chain.append(("vnstock", lambda: self._fetch_ohlcv_vnstock(ticker, start_date, end_date)))
        for src in self.sources:
            key = src.upper()
            if key in dispatch:
                chain.append((key.lower(), dispatch[key]))
        return chain

    def fetch_ohlcv(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        db: Database | None = None,
        is_corporate_action: bool = False,
    ) -> tuple[pd.DataFrame, str]:
        """Fetch OHLCV with retry, backoff, Data Sanity Guard validation, and automatic source failover."""
        providers = self._build_provider_chain(ticker, start_date, end_date)
        errors: list[str] = []
        failed_sources: list[str] = []

        for name, fn in providers:
            try:
                res = fn()
                if isinstance(res, tuple):
                    df, actual_name = res
                else:
                    df, actual_name = res, name

                if df is None or df.empty:
                    raise ValueError(f"Empty OHLCV returned by {actual_name}")

                clean_df, sanity_warns = validate_ohlcv_bars(
                    df, ticker, existing_prev_close=None, is_corporate_action=is_corporate_action
                )
                # Split/Source Mismatch Guard: reject feeds containing unadjusted >10% jumps
                if ticker != config.BENCHMARK_TICKER and not clean_df.empty:
                    split_jumps = detect_price_anomalies(clean_df, ticker, threshold=0.10)
                    if split_jumps:
                        first_j = split_jumps[0]
                        raise ValueError(
                            f"Split/Source Mismatch Guard rejected {actual_name}: "
                            f"{ticker} {first_j['date']} nhảy {first_j['return_pct']:+.2f}% (>10%)"
                        )
                latest_rejected = (
                    clean_df.empty
                    or (len(sanity_warns) > 0 and str(clean_df["date"].iloc[-1]) != str(df["date"].iloc[-1]))
                )
                if latest_rejected:
                    raise ValueError(
                        f"Data Sanity Guard failed on {actual_name}: {'; '.join(sanity_warns[:2])}"
                    )

                if failed_sources:
                    msg = (
                        f"Failover nguồn dữ liệu {ticker}: {', '.join(failed_sources)} -> {actual_name}"
                    )
                    logger.warning(msg)
                    if db is not None:
                        db.log_event(
                            "DATA_SOURCE_FAILOVER",
                            msg,
                            trade_date=end_date,
                            severity="WARNING",
                            ticker=ticker,
                            details={
                                "failed_sources": failed_sources,
                                "succeeded_source": actual_name,
                                "errors": errors,
                            },
                        )
                return clean_df, actual_name
            except Exception as exc:
                errors.append(f"{name}: {exc}")
                # Do not spam failover events for disabled unconfigured vnstock v6
                if name != "vnstock" or "without API keys" not in str(exc):
                    failed_sources.append(name)

        raise RuntimeError(f"All OHLCV providers failed for {ticker}: {' | '.join(errors)}")

    def get_latest_vnindex_date(self) -> str:
        """Fetch recent VNINDEX candles and return latest trading date YYYY-MM-DD."""
        end_d = config.now_vn().date()
        start_d = end_d - timedelta(days=config.DAILY_INCREMENTAL_CALENDAR_DAYS)
        df, src = self.fetch_ohlcv(
            config.BENCHMARK_TICKER, start_d.isoformat(), end_d.isoformat()
        )
        if df.empty:
            raise RuntimeError("Could not determine latest VNINDEX trading date")
        logger.info("Latest VNINDEX date from %s: %s", src, df["date"].iloc[-1])
        return str(df["date"].iloc[-1])

    def _has_corporate_action_rebase(
        self, existing_df: pd.DataFrame, incoming_df: pd.DataFrame, ticker: str
    ) -> bool:
        """Detect if overlapping historical bars shifted by >1.5% due to dividend/split adjustment."""
        if ticker == config.BENCHMARK_TICKER or existing_df.empty or incoming_df.empty:
            return False
        merged = existing_df[["date", "close"]].merge(
            incoming_df[["date", "close"]],
            on="date",
            suffixes=("_db", "_api"),
        )
        if merged.empty:
            return False
        last_row = merged.sort_values("date").iloc[-1]
        db_close = float(last_row["close_db"])
        api_close = float(last_row["close_api"])
        if db_close <= 0 or api_close <= 0:
            return False
        return abs(api_close / db_close - 1.0) > config.CORPORATE_ACTION_DIFF_THRESHOLD

    def sync_prices(
        self,
        db: Database,
        tickers: list[str] | None = None,
        force_full: bool = False,
        min_bars: int = 260,
        bootstrap_days: int | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Bootstrap full history or fetch incremental daily bars into SQLite price_cache.

        Avoids colliding Data Sanity Guard with corporate-action price rebases:
        validates incoming bars internally first, checks overlap for adjustment shifts,
        and preserves adjusted bars in fetched_frames so corporate_actions.py can adjust positions.
        """
        target = tickers if tickers is not None else [*config.WATCHLIST, config.BENCHMARK_TICKER]
        end_d = config.now_vn().date()
        open_tickers = {p["ticker"] for p in db.get_positions()}
        fetched_frames: dict[str, pd.DataFrame] = {}
        full_days = bootstrap_days if bootstrap_days is not None else config.HISTORY_BOOTSTRAP_CALENDAR_DAYS

        for idx, ticker in enumerate(target):
            cached_count = db.get_price_count(ticker)
            is_bootstrap = force_full or cached_count < min_bars
            lookback_days = (
                full_days
                if is_bootstrap
                else config.DAILY_INCREMENTAL_CALENDAR_DAYS
            )
            start_d = end_d - timedelta(days=lookback_days)

            try:
                raw_df, src = self.fetch_ohlcv(
                    ticker,
                    start_d.isoformat(),
                    end_d.isoformat(),
                    db=db,
                    is_corporate_action=is_bootstrap,
                )

                # Step 1: Always validate incoming frame internally bar-to-bar first
                clean_df, warnings = validate_ohlcv_bars(
                    raw_df, ticker, existing_prev_close=None, is_corporate_action=is_bootstrap
                )

                rebased = False
                cached_src = db.get_cache_meta(f"price_source:{ticker}", "") or db.get_state(
                    f"price_source:{ticker}", ""
                )
                if not is_bootstrap and not clean_df.empty:
                    existing_df = db.get_prices(ticker)
                    src_mismatch, _, mismatch_msg = check_source_scale_mismatch(
                        existing_df, clean_df, ticker, existing_source=cached_src, incoming_source=src
                    )
                    if src_mismatch:
                        logger.warning("Split/Source Mismatch Guard: %s", mismatch_msg)
                        db.log_event(
                            "SPLIT_SOURCE_MISMATCH",
                            mismatch_msg,
                            trade_date=end_d.isoformat(),
                            severity="WARNING",
                            ticker=ticker,
                            details={"cached_source": cached_src, "incoming_source": src},
                        )
                        # Block cross-source overwrite onto existing price_cache!
                        continue

                    rebased = self._has_corporate_action_rebase(existing_df, clean_df, ticker)

                    if rebased:
                        logger.warning(
                            "Detected historical price rebase (>1.5%%) for %s — corporate action adjustment path enabled.",
                            ticker,
                        )
                        # Non-open tickers can be cleanly refreshed immediately with zero seam
                        if ticker not in open_tickers:
                            full_df = self.reload_full_history(db, ticker)
                            if not full_df.empty:
                                fetched_frames[ticker] = full_df
                            db.log_event(
                                "CORPORATE_ACTION_CACHE_RELOAD",
                                f"Tự tải lại toàn bộ lịch sử giá điều chỉnh cho {ticker} (không giữ vị thế).",
                                trade_date=end_d.isoformat(),
                                severity="INFO",
                                ticker=ticker,
                            )
                            continue
                        # Open position: keep clean_df in fetched_frames WITHOUT overwriting DB yet,
                        # letting detect_and_adjust_corporate_actions adjust position + reload history cleanly.
                        fetched_frames[ticker] = clean_df
                        continue

                    # No corporate-action rebase: apply boundary sanity check against cached prior close
                    first_new_date = str(clean_df["date"].iloc[0])
                    prior = existing_df[existing_df["date"] < first_new_date]
                    if not prior.empty:
                        existing_prev = float(prior["close"].iloc[-1])
                        clean_df, boundary_warns = validate_ohlcv_bars(
                            clean_df, ticker, existing_prev_close=existing_prev, is_corporate_action=False
                        )
                        warnings.extend(boundary_warns)

                for w in warnings:
                    logger.warning("Data Sanity Guard: %s", w)
                    db.log_event(
                        "DATA_SANITY_REJECT",
                        w,
                        trade_date=end_d.isoformat(),
                        severity="WARNING",
                        ticker=ticker,
                    )

                if not clean_df.empty:
                    if is_bootstrap:
                        db.replace_prices(ticker, clean_df)
                        db.set_cache_meta(f"price_source:{ticker}", src)
                    else:
                        db.upsert_prices(ticker, clean_df)
                        if not cached_src:
                            db.set_cache_meta(f"price_source:{ticker}", src)
                    fetched_frames[ticker] = clean_df
                    logger.info(
                        "Synced %s (%s): %d bars (%s -> %s) via %s",
                        ticker,
                        "FULL" if is_bootstrap else "INCR",
                        len(clean_df),
                        clean_df["date"].iloc[0],
                        clean_df["date"].iloc[-1],
                        src,
                    )
            except Exception as exc:
                logger.warning("Failed syncing prices for %s: %s", ticker, exc)
                db.log_event(
                    "DATA_FETCH_ERROR",
                    f"Không thể tải giá {ticker}: {exc}",
                    trade_date=end_d.isoformat(),
                    severity="WARNING",
                    ticker=ticker,
                )

            if idx < len(target) - 1 and self.request_delay > 0:
                time.sleep(self.request_delay)

        return fetched_frames

    def reload_full_history(self, db: Database, ticker: str) -> pd.DataFrame:
        """Reload full adjusted history for a ticker (used after corporate action detection)."""
        end_d = config.now_vn().date()
        start_d = end_d - timedelta(days=config.HISTORY_BOOTSTRAP_CALENDAR_DAYS)
        raw_df, src = self.fetch_ohlcv(ticker, start_d.isoformat(), end_d.isoformat(), db=db, is_corporate_action=True)
        clean_df, _ = validate_ohlcv_bars(raw_df, ticker, is_corporate_action=True)
        if not clean_df.empty:
            db.replace_prices(ticker, clean_df)
            db.set_cache_meta(f"price_source:{ticker}", src)
            logger.info("Reloaded adjusted history for %s (%d bars via %s)", ticker, len(clean_df), src)
        return clean_df

    # --- Fundamentals Primary: Simplize (global cloud-friendly, quarterly ratios for Bank/Invest/Non-Bank) ---
    def fetch_fundamentals_simplize(self, ticker: str, size: int = 32) -> list[dict[str, Any]]:
        headers = {
            "Origin": "https://simplize.vn",
            "Referer": "https://simplize.vn/",
        }
        url = f"https://api.simplize.vn/api/company/fi/ratio/{ticker}?period=Q&size={size}"
        resp = self.session.get(url, headers=headers, timeout=self.timeout)
        resp.raise_for_status()
        payload = resp.json()
        items = (payload.get("data") or {}).get("items") or []
        if not items:
            raise ValueError(f"Empty Simplize fundamental ratio response for {ticker}")

        records: list[dict[str, Any]] = []
        for item in items:
            pname = str(item.get("periodDateName", "")).strip()  # e.g. "Q3/2026"
            if not pname.startswith("Q") or "/" not in pname:
                continue
            try:
                q_part, y_part = pname.split("/", 1)
                qt_i = int(q_part[1:])
                yr_i = int(y_part)
            except (ValueError, IndexError):
                continue
            if qt_i not in (1, 2, 3, 4):
                continue

            rep_date = _quarter_end_date(yr_i, qt_i)
            avail_date = rep_date + timedelta(days=config.PIT_REPORTING_LAG_DAYS)

            roe_pct = _safe_float(item.get("op17"))
            roa_pct = _safe_float(item.get("op18"))
            de_pct = _safe_float(item.get("op34"))
            pe = _safe_float(item.get("op1"))
            pb = _safe_float(item.get("op2"))
            roe_dec = (roe_pct / 100.0) if roe_pct is not None else None
            roa_dec = (roa_pct / 100.0) if roa_pct is not None else None
            de_dec = (de_pct / 100.0) if de_pct is not None else None
            # Accounting identity fallback when op1 is temporarily null on a profitable quarter: P/E = P/B / ROE
            if pe is None and pb is not None and pb > 0.0 and roe_dec is not None and roe_dec > 0.0:
                pe = round(pb / roe_dec, 4)

            records.append(
                {
                    "report_date": rep_date.isoformat(),
                    "available_date": avail_date.isoformat(),
                    "period_type": "QUARTER",
                    "roe": roe_dec,
                    "pe": pe,
                    "pb": pb,
                    "roa": roa_dec,
                    "debt_to_equity": de_dec,
                    "cfo_ttm": None,
                    "raw": {"year": yr_i, "quarter": qt_i, "source": "simplize"},
                }
            )
        if not records:
            raise ValueError(f"No valid quarterly snapshots parsed from Simplize for {ticker}")
        return records

    # --- Fundamentals Fallback: VCI IQ Insight (true quarterly history back to 2018) ---
    def fetch_fundamentals_vci(self, ticker: str) -> list[dict[str, Any]]:
        headers = {
            "Origin": "https://iq.vietcap.com.vn",
            "Referer": "https://iq.vietcap.com.vn/",
        }
        ratio_url = f"https://iq.vietcap.com.vn/api/iq-insight-service/v1/company/{ticker}/statistics-financial"
        cf_url = f"https://iq.vietcap.com.vn/api/iq-insight-service/v1/company/{ticker}/financial-statement?section=CASH_FLOW"

        ratio_resp = self.session.get(ratio_url, headers=headers, timeout=self.timeout)
        ratio_resp.raise_for_status()
        ratio_rows = ratio_resp.json().get("data") or []

        # Cash flow quarters -> trailing 4-quarter sum (CFO TTM)
        cfo_ttm_by_period: dict[tuple[int, int], float] = {}
        try:
            cf_resp = self.session.get(cf_url, headers=headers, timeout=self.timeout)
            cf_resp.raise_for_status()
            quarters = (cf_resp.json().get("data") or {}).get("quarters") or []
            quarters_sorted = sorted(
                [q for q in quarters if q.get("yearReport") and q.get("lengthReport") in (1, 2, 3, 4)],
                key=lambda q: (int(q["yearReport"]), int(q["lengthReport"])),
            )
            cfo_vals: list[tuple[tuple[int, int], float]] = []
            for q in quarters_sorted:
                key = (int(q["yearReport"]), int(q["lengthReport"]))
                raw_cfo = _safe_float(q.get("cfa18"))
                if raw_cfo is not None:
                    cfo_vals.append((key, raw_cfo))
            for i in range(3, len(cfo_vals)):
                period_key = cfo_vals[i][0]
                cfo_ttm_by_period[period_key] = sum(v for _, v in cfo_vals[i - 3 : i + 1])
        except Exception as exc:
            logger.debug("Cash flow fetch failed for %s: %s", ticker, exc)

        records: list[dict[str, Any]] = []
        for row in ratio_rows:
            if row.get("ratioType") != "RATIO_TTM":
                continue
            yr = row.get("yearReport") or row.get("year")
            qt = row.get("quarter")
            if yr is None or qt not in (1, 2, 3, 4):
                continue
            yr_i, qt_i = int(yr), int(qt)
            rep_date = _quarter_end_date(yr_i, qt_i)
            avail_date = rep_date + timedelta(days=config.PIT_REPORTING_LAG_DAYS)

            roe = _safe_float(row.get("roe"))
            roa = _safe_float(row.get("roa"))
            pe = _safe_float(row.get("pe"))
            pb = _safe_float(row.get("pb"))
            de = _safe_float(row.get("debtToEquity"))
            cfo_ttm = cfo_ttm_by_period.get((yr_i, qt_i))

            records.append(
                {
                    "report_date": rep_date.isoformat(),
                    "available_date": avail_date.isoformat(),
                    "period_type": "QUARTER",
                    "roe": roe,
                    "pe": pe,
                    "pb": pb,
                    "roa": roa,
                    "debt_to_equity": de,
                    "cfo_ttm": cfo_ttm,
                    "raw": {"year": yr_i, "quarter": qt_i},
                }
            )
        return records

    def fetch_fundamentals(
        self, ticker: str, db: Database | None = None
    ) -> tuple[list[dict[str, Any]], str]:
        """Fetch quarterly fundamentals with multi-source failover (Simplize -> VCI)."""
        dispatch: dict[str, Any] = {
            "SIMPLIZE": lambda: self._retry_call(
                lambda: self.fetch_fundamentals_simplize(ticker), f"simplize_fund:{ticker}"
            ),
            "VCI": lambda: self._retry_call(
                lambda: self.fetch_fundamentals_vci(ticker), f"vci_fund:{ticker}"
            ),
        }
        errors: list[str] = []
        failed_sources: list[str] = []
        today = config.now_vn().date().isoformat()

        for src in self.fundamental_sources:
            key = src.upper()
            fn = dispatch.get(key)
            if fn is None:
                continue
            try:
                recs = fn()
                if not recs:
                    raise ValueError(f"Empty fundamentals from {key.lower()}")
                if failed_sources:
                    msg = f"Failover nguồn BCTC {ticker}: {', '.join(failed_sources)} -> {key.lower()}"
                    logger.warning(msg)
                    if db is not None:
                        db.log_event(
                            "FUNDAMENTAL_SOURCE_FAILOVER",
                            msg,
                            trade_date=today,
                            severity="WARNING",
                            ticker=ticker,
                        )
                return recs, key.lower()
            except Exception as exc:
                errors.append(f"{key.lower()}: {exc}")
                failed_sources.append(key.lower())

        raise RuntimeError(f"All fundamental providers failed for {ticker}: {' | '.join(errors)}")

    def sync_fundamentals(
        self, db: Database, tickers: list[str] | None = None
    ) -> dict[str, int]:
        """Fetch historical quarterly fundamentals and cache with 45-day Point-in-Time lag."""
        target = tickers if tickers is not None else config.WATCHLIST
        counts: dict[str, int] = {}
        today = config.now_vn().date().isoformat()

        for idx, ticker in enumerate(target):
            try:
                recs, src = self.fetch_fundamentals(ticker, db=db)
                saved = db.upsert_fundamentals(ticker, recs)
                counts[ticker] = saved
                logger.info(
                    "Synced fundamentals for %s: %d quarterly snapshots via %s",
                    ticker,
                    saved,
                    src,
                )
            except Exception as exc:
                counts[ticker] = 0
                logger.warning("Failed syncing fundamentals for %s: %s", ticker, exc)
                db.log_event(
                    "FUNDAMENTAL_FETCH_ERROR",
                    f"Không thể tải BCTC {ticker}: {exc}",
                    trade_date=today,
                    severity="WARNING",
                    ticker=ticker,
                )
            if idx < len(target) - 1 and self.request_delay > 0:
                time.sleep(self.request_delay)
        succeeded = sum(1 for v in counts.values() if v > 0)
        if tickers is None and succeeded >= max(1, len(target) // 2):
            db.set_cache_meta("last_fundamentals_sync_date", today)
        elif tickers is not None and len(target) >= len(config.WATCHLIST) and succeeded >= max(1, len(target) // 2):
            db.set_cache_meta("last_fundamentals_sync_date", today)
        return counts

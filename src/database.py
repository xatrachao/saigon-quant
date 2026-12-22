"""Split SQLite persistence layer for vn-paper-trader.

- data/portfolio.db (~50 KB, committed to Git): live portfolio state, positions, pending_orders,
  trades, nav_history, lessons_learned, param_versions, system_events, system_state.
- data/market_cache.db (~3.6 MB, gitignored & persisted via actions/cache): OHLCV price_cache,
  PIT fundamental_cache, and cache_meta (price_source:<ticker>, last_fundamentals_sync_date).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

import config


class Database:
    """Thread-safe lightweight SQLite wrapper storing all trading state and caches."""

    def __init__(
        self,
        db_path: Path | str = config.DB_PATH,
        cache_db_path: Path | str | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if cache_db_path is not None:
            self.cache_db_path = Path(cache_db_path)
        elif self.db_path.resolve() == config.DB_PATH.resolve():
            self.cache_db_path = config.CACHE_DB_PATH
        else:
            self.cache_db_path = self.db_path.with_name(f"{self.db_path.stem}_cache.db")
        self.cache_db_path.parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=DELETE")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA busy_timeout=30000")

        self.cache_conn = sqlite3.connect(str(self.cache_db_path), timeout=30.0)
        self.cache_conn.row_factory = sqlite3.Row
        self.cache_conn.execute("PRAGMA journal_mode=DELETE")
        self.cache_conn.execute("PRAGMA busy_timeout=30000")

        self.init_schema()
        self._migrate_schema()
        self._migrate_legacy_cache_tables()
        self._hydrate_fundamentals_seed_if_empty()
        self._seed_defaults()

    def close(self) -> None:
        self.conn.close()
        self.cache_conn.close()

    def __enter__(self) -> Database:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def init_schema(self) -> None:
        """Create portfolio tables in portfolio.db and market cache tables in market_cache.db."""
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS system_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS positions (
                    ticker TEXT PRIMARY KEY,
                    sector TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    entry_price REAL NOT NULL,
                    entry_date TEXT NOT NULL,
                    stop_loss_pct REAL NOT NULL,
                    peak_price REAL NOT NULL,
                    last_known_close REAL NOT NULL,
                    below_sma50_streak INTEGER NOT NULL DEFAULT 0,
                    entry_fees REAL NOT NULL DEFAULT 0.0,
                    entry_slippage REAL NOT NULL DEFAULT 0.0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pending_orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_date TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    side TEXT NOT NULL CHECK(side IN ('BUY', 'SELL')),
                    quantity INTEGER NOT NULL,
                    est_price REAL NOT NULL,
                    stop_loss_pct REAL,
                    reason TEXT NOT NULL,
                    rs_score REAL,
                    ai_risk_score INTEGER,
                    ai_summary TEXT,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    defer_count INTEGER NOT NULL DEFAULT 0,
                    resolved_date TEXT,
                    fill_price REAL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_pending_orders_status ON pending_orders(status);

                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    side TEXT NOT NULL CHECK(side IN ('BUY', 'SELL')),
                    quantity INTEGER NOT NULL,
                    order_open_price REAL NOT NULL,
                    fill_price REAL NOT NULL,
                    gross_value REAL NOT NULL,
                    fee_vnd REAL NOT NULL,
                    tax_vnd REAL NOT NULL,
                    slippage_vnd REAL NOT NULL,
                    net_cash_flow REAL NOT NULL,
                    entry_price REAL,
                    realized_pnl_vnd REAL,
                    realized_pnl_pct REAL,
                    holding_days INTEGER,
                    reason TEXT NOT NULL,
                    regime TEXT NOT NULL,
                    param_version TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_trades_date ON trades(date);

                CREATE TABLE IF NOT EXISTS nav_history (
                    date TEXT PRIMARY KEY,
                    nav REAL NOT NULL,
                    cash REAL NOT NULL,
                    equity_value REAL NOT NULL,
                    vnindex_close REAL NOT NULL,
                    bot_return_pct REAL NOT NULL,
                    vnindex_return_pct REAL NOT NULL,
                    alpha_pct REAL NOT NULL,
                    regime TEXT NOT NULL,
                    drawdown_pct REAL NOT NULL,
                    open_positions INTEGER NOT NULL,
                    cumulative_costs_vnd REAL NOT NULL,
                    param_version TEXT NOT NULL,
                    breadth_pct REAL,
                    breadth_above_sma50 INTEGER,
                    breadth_total INTEGER
                );

                CREATE TABLE IF NOT EXISTS lessons_learned (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    lesson_text TEXT NOT NULL,
                    weight INTEGER NOT NULL DEFAULT 3,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    source_trade_id INTEGER
                );
                CREATE INDEX IF NOT EXISTS idx_lessons_active ON lessons_learned(is_active, weight);

                CREATE TABLE IF NOT EXISTS param_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version TEXT UNIQUE NOT NULL,
                    created_at TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    promotion_notes TEXT,
                    baseline_nav REAL,
                    baseline_vnindex REAL,
                    oos_return_pct REAL,
                    oos_max_dd_pct REAL,
                    oos_profit_factor REAL
                );

                CREATE TABLE IF NOT EXISTS system_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    severity TEXT NOT NULL DEFAULT 'INFO',
                    ticker TEXT,
                    message TEXT NOT NULL,
                    details_json TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_system_events_date ON system_events(trade_date);
                """
            )
        with self.cache_conn:
            self.cache_conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS cache_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS price_cache (
                    ticker TEXT NOT NULL,
                    date TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (ticker, date)
                );
                CREATE INDEX IF NOT EXISTS idx_price_cache_date ON price_cache(date);

                CREATE TABLE IF NOT EXISTS fundamental_cache (
                    ticker TEXT NOT NULL,
                    report_date TEXT NOT NULL,
                    available_date TEXT NOT NULL,
                    period_type TEXT NOT NULL DEFAULT 'QUARTER',
                    roe REAL,
                    pe REAL,
                    pb REAL,
                    roa REAL,
                    debt_to_equity REAL,
                    cfo_ttm REAL,
                    raw_json TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (ticker, report_date)
                );
                CREATE INDEX IF NOT EXISTS idx_fundamental_cache_avail
                    ON fundamental_cache(ticker, available_date);
                """
            )

    def _migrate_legacy_cache_tables(self) -> None:
        """Move legacy price_cache/fundamental_cache from single-file portfolio.db into market_cache.db."""
        tables = {
            row["name"]
            for row in self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        migrated_any = False

        if "price_cache" in tables:
            old_prices = self.conn.execute(
                "SELECT ticker, date, open, high, low, close, volume, updated_at FROM price_cache"
            ).fetchall()
            if old_prices:
                with self.cache_conn:
                    self.cache_conn.executemany(
                        """
                        INSERT OR IGNORE INTO price_cache
                            (ticker, date, open, high, low, close, volume, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [tuple(r) for r in old_prices],
                    )
            with self.conn:
                self.conn.execute("DROP TABLE IF EXISTS price_cache")
            migrated_any = True

        if "fundamental_cache" in tables:
            old_funds = self.conn.execute(
                """
                SELECT ticker, report_date, available_date, period_type,
                       roe, pe, pb, roa, debt_to_equity, cfo_ttm, raw_json, updated_at
                FROM fundamental_cache
                """
            ).fetchall()
            if old_funds:
                with self.cache_conn:
                    self.cache_conn.executemany(
                        """
                        INSERT OR IGNORE INTO fundamental_cache (
                            ticker, report_date, available_date, period_type,
                            roe, pe, pb, roa, debt_to_equity, cfo_ttm, raw_json, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [tuple(r) for r in old_funds],
                    )
            with self.conn:
                self.conn.execute("DROP TABLE IF EXISTS fundamental_cache")
            migrated_any = True

        if migrated_any:
            self.conn.execute("VACUUM")

    def _hydrate_fundamentals_seed_if_empty(self) -> None:
        """Hydrate market_cache.db from compact fundamentals_seed.json only on production cache miss."""
        if self.db_path.resolve() != config.DB_PATH.resolve():
            return
        if not config.FUNDAMENTALS_SEED_PATH.exists():
            return
        row = self.cache_conn.execute("SELECT COUNT(*) AS cnt FROM fundamental_cache").fetchone()
        if row and int(row["cnt"]) > 0:
            return
        try:
            payload = json.loads(config.FUNDAMENTALS_SEED_PATH.read_text(encoding="utf-8"))
            records_by_ticker = payload.get("fundamentals") or {}
            for ticker, recs in records_by_ticker.items():
                if recs:
                    self.upsert_fundamentals(ticker, recs)
            seed_date = str(payload.get("generated_at", ""))[:10]
            if seed_date:
                self.set_cache_meta("last_fundamentals_sync_date", seed_date)
        except Exception:
            pass

    def _migrate_schema(self) -> None:
        """Apply safe additive SQLite migrations for existing v3.1 databases."""
        with self.conn:
            po_cols = {
                row["name"]
                for row in self.conn.execute("PRAGMA table_info(pending_orders)").fetchall()
            }
            if "rs_score" not in po_cols:
                self.conn.execute("ALTER TABLE pending_orders ADD COLUMN rs_score REAL")
            if "mom_score" not in po_cols:
                self.conn.execute("ALTER TABLE pending_orders ADD COLUMN mom_score REAL")

            pos_cols = {
                row["name"]
                for row in self.conn.execute("PRAGMA table_info(positions)").fetchall()
            }
            if "mom_score" not in pos_cols:
                self.conn.execute("ALTER TABLE positions ADD COLUMN mom_score REAL")

            nav_cols = {
                row["name"]
                for row in self.conn.execute("PRAGMA table_info(nav_history)").fetchall()
            }
            if "breadth_pct" not in nav_cols:
                self.conn.execute("ALTER TABLE nav_history ADD COLUMN breadth_pct REAL")
            if "breadth_above_sma50" not in nav_cols:
                self.conn.execute("ALTER TABLE nav_history ADD COLUMN breadth_above_sma50 INTEGER")
            if "breadth_total" not in nav_cols:
                self.conn.execute("ALTER TABLE nav_history ADD COLUMN breadth_total INTEGER")

            # Upgrade legacy v3 param_versions v1 schema to v4.0 bounds cleanly if needed
            v1_row = self.conn.execute(
                "SELECT id, params_json FROM param_versions WHERE version = 'v1'"
            ).fetchone()
            if v1_row:
                try:
                    config.validate_strategy_params(json.loads(v1_row["params_json"]))
                except Exception:
                    self.conn.execute(
                        "UPDATE param_versions SET params_json = ?, promotion_notes = ? WHERE id = ?",
                        (
                            json.dumps(config.DEFAULT_STRATEGY_PARAMS, ensure_ascii=False),
                            "Migrated to v4.1 Final Q1 Skip-1M Monthly Momentum default parameters",
                            v1_row["id"],
                        ),
                    )

    def _seed_defaults(self) -> None:
        now = config.now_vn_iso()
        defaults = {
            "cash": str(config.INITIAL_CAPITAL),
            "initial_capital": str(config.INITIAL_CAPITAL),
            "peak_nav": str(config.INITIAL_CAPITAL),
            "kill_switch_active": "0",
            "kill_switch_triggers": "0",
            "kill_switch_triggered_date": "",
            "kill_switch_cooldown_remaining": "0",
            "recovery_trades_remaining": "0",
            "last_processed_date": "",
            "active_param_version": "v1",
            "initial_vnindex_close": "",
            "cumulative_fees_vnd": "0.0",
            "cumulative_taxes_vnd": "0.0",
            "cumulative_slippage_vnd": "0.0",
            "latest_regime": "UPTREND",
            "drawdown_warnings": "0",
            "drawdown_warning_active": "0",
            "last_rebalance_date": "",
            "last_rebalance_month": "",
            "initial_deployed": "0",
        }
        with self.conn:
            for k, v in defaults.items():
                self.conn.execute(
                    "INSERT OR IGNORE INTO system_state (key, value, updated_at) VALUES (?, ?, ?)",
                    (k, v, now),
                )
            existing_v1 = self.conn.execute(
                "SELECT 1 FROM param_versions WHERE version = 'v1'"
            ).fetchone()
            if not existing_v1:
                self.conn.execute(
                    """
                    INSERT INTO param_versions (
                        version, created_at, params_json, is_active, status,
                        promotion_notes, baseline_nav, baseline_vnindex,
                        oos_return_pct, oos_max_dd_pct, oos_profit_factor
                    ) VALUES (?, ?, ?, 1, 'CHAMPION', ?, ?, NULL, NULL, NULL, NULL)
                    """,
                    (
                        "v1",
                        now,
                        json.dumps(config.DEFAULT_STRATEGY_PARAMS, ensure_ascii=False),
                        "Initial default parameters",
                        config.INITIAL_CAPITAL,
                    ),
                )

    # --- system_state ---
    def get_state(self, key: str, default: str = "") -> str:
        row = self.conn.execute(
            "SELECT value FROM system_state WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else default

    def get_state_float(self, key: str, default: float = 0.0) -> float:
        raw = self.get_state(key, "")
        try:
            return float(raw) if raw != "" else default
        except ValueError:
            return default

    def get_state_int(self, key: str, default: int = 0) -> int:
        raw = self.get_state(key, "")
        try:
            return int(float(raw)) if raw != "" else default
        except ValueError:
            return default

    def set_state(self, key: str, value: Any) -> None:
        now = config.now_vn_iso()
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO system_state (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (key, str(value), now),
            )

    def get_cash(self) -> float:
        return self.get_state_float("cash", config.INITIAL_CAPITAL)

    def set_cash(self, cash: float) -> None:
        self.set_state("cash", round(float(cash), 2))

    # --- cache_meta (stored in market_cache.db) ---
    def get_cache_meta(self, key: str, default: str = "") -> str:
        row = self.cache_conn.execute(
            "SELECT value FROM cache_meta WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else default

    def set_cache_meta(self, key: str, value: Any) -> None:
        now = config.now_vn_iso()
        with self.cache_conn:
            self.cache_conn.execute(
                """
                INSERT INTO cache_meta (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (key, str(value), now),
            )

    # --- price_cache (stored in market_cache.db) ---
    def upsert_prices(self, ticker: str, df: pd.DataFrame) -> int:
        """Upsert OHLCV rows for ticker. Expects columns: date, open, high, low, close, volume."""
        if df is None or df.empty:
            return 0
        now = config.now_vn_iso()
        rows = [
            (
                ticker,
                str(r["date"])[:10],
                float(r["open"]),
                float(r["high"]),
                float(r["low"]),
                float(r["close"]),
                float(r["volume"]),
                now,
            )
            for _, r in df.iterrows()
        ]
        with self.cache_conn:
            self.cache_conn.executemany(
                """
                INSERT INTO price_cache (ticker, date, open, high, low, close, volume, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, date) DO UPDATE SET
                    open=excluded.open,
                    high=excluded.high,
                    low=excluded.low,
                    close=excluded.close,
                    volume=excluded.volume,
                    updated_at=excluded.updated_at
                """,
                rows,
            )
        return len(rows)

    def replace_prices(self, ticker: str, df: pd.DataFrame) -> int:
        """Atomically wipe and reload all cached bars for a single ticker."""
        with self.cache_conn:
            self.cache_conn.execute("DELETE FROM price_cache WHERE ticker = ?", (ticker,))
        return self.upsert_prices(ticker, df)

    def get_prices(
        self,
        ticker: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        query = "SELECT date, open, high, low, close, volume FROM price_cache WHERE ticker = ?"
        params: list[Any] = [ticker]
        if start_date:
            query += " AND date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND date <= ?"
            params.append(end_date)
        query += " ORDER BY date ASC"
        rows = self.cache_conn.execute(query, params).fetchall()
        if not rows:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
        return pd.DataFrame([dict(r) for r in rows])

    def get_all_prices(
        self,
        tickers: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        target = tickers if tickers is not None else [*config.WATCHLIST, config.BENCHMARK_TICKER]
        return {t: self.get_prices(t, start_date=start_date, end_date=end_date) for t in target}

    def get_price_count(self, ticker: str) -> int:
        row = self.cache_conn.execute(
            "SELECT COUNT(*) AS cnt FROM price_cache WHERE ticker = ?", (ticker,)
        ).fetchone()
        return int(row["cnt"]) if row else 0

    def get_latest_cached_date(self, ticker: str = config.BENCHMARK_TICKER) -> str:
        row = self.cache_conn.execute(
            "SELECT MAX(date) AS max_d FROM price_cache WHERE ticker = ?", (ticker,)
        ).fetchone()
        return str(row["max_d"]) if row and row["max_d"] else ""

    def get_earliest_cached_date(self, ticker: str = config.BENCHMARK_TICKER) -> str:
        row = self.cache_conn.execute(
            "SELECT MIN(date) AS min_d FROM price_cache WHERE ticker = ?", (ticker,)
        ).fetchone()
        return str(row["min_d"]) if row and row["min_d"] else ""

    def get_trading_dates(
        self,
        ticker: str = config.BENCHMARK_TICKER,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[str]:
        query = "SELECT date FROM price_cache WHERE ticker = ?"
        params: list[Any] = [ticker]
        if start_date:
            query += " AND date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND date <= ?"
            params.append(end_date)
        query += " ORDER BY date ASC"
        return [str(r["date"]) for r in self.cache_conn.execute(query, params).fetchall()]

    # --- fundamental_cache (stored in market_cache.db) ---
    def upsert_fundamentals(self, ticker: str, records: list[dict[str, Any]]) -> int:
        if not records:
            return 0
        now = config.now_vn_iso()
        rows = [
            (
                ticker,
                str(rec["report_date"])[:10],
                str(rec["available_date"])[:10],
                str(rec.get("period_type", "QUARTER")),
                rec.get("roe"),
                rec.get("pe"),
                rec.get("pb"),
                rec.get("roa"),
                rec.get("debt_to_equity"),
                rec.get("cfo_ttm"),
                json.dumps(rec.get("raw", {}), ensure_ascii=False),
                now,
            )
            for rec in records
        ]
        with self.cache_conn:
            self.cache_conn.executemany(
                """
                INSERT INTO fundamental_cache (
                    ticker, report_date, available_date, period_type,
                    roe, pe, pb, roa, debt_to_equity, cfo_ttm, raw_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, report_date) DO UPDATE SET
                    available_date=excluded.available_date,
                    period_type=excluded.period_type,
                    roe=excluded.roe,
                    pe=excluded.pe,
                    pb=excluded.pb,
                    roa=excluded.roa,
                    debt_to_equity=excluded.debt_to_equity,
                    cfo_ttm=excluded.cfo_ttm,
                    raw_json=excluded.raw_json,
                    updated_at=excluded.updated_at
                """,
                rows,
            )
        return len(rows)

    def get_latest_fundamental_pit(
        self, ticker: str, as_of_date: str
    ) -> dict[str, Any] | None:
        """Return most recent fundamental snapshot with available_date <= as_of_date."""
        row = self.cache_conn.execute(
            """
            SELECT * FROM fundamental_cache
            WHERE ticker = ? AND available_date <= ?
            ORDER BY available_date DESC, report_date DESC
            LIMIT 1
            """,
            (ticker, as_of_date),
        ).fetchone()
        return dict(row) if row else None

    def get_all_fundamentals(
        self, tickers: list[str] | None = None
    ) -> dict[str, list[dict[str, Any]]]:
        target = tickers if tickers is not None else config.WATCHLIST
        out: dict[str, list[dict[str, Any]]] = {}
        for t in target:
            rows = self.cache_conn.execute(
                """
                SELECT ticker, report_date, available_date, period_type,
                       roe, pe, pb, roa, debt_to_equity, cfo_ttm
                FROM fundamental_cache
                WHERE ticker = ?
                ORDER BY available_date ASC, report_date ASC
                """,
                (t,),
            ).fetchall()
            out[t] = [dict(r) for r in rows]
        return out

    # --- positions ---
    def get_positions(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM positions ORDER BY ticker ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_position(self, ticker: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM positions WHERE ticker = ?", (ticker,)
        ).fetchone()
        return dict(row) if row else None

    def upsert_position(self, pos: dict[str, Any]) -> None:
        now = config.now_vn_iso()
        mom_val = pos.get("mom_score")
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO positions (
                    ticker, sector, quantity, entry_price, entry_date,
                    stop_loss_pct, peak_price, last_known_close,
                    below_sma50_streak, entry_fees, entry_slippage, mom_score, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker) DO UPDATE SET
                    sector=excluded.sector,
                    quantity=excluded.quantity,
                    entry_price=excluded.entry_price,
                    entry_date=excluded.entry_date,
                    stop_loss_pct=excluded.stop_loss_pct,
                    peak_price=excluded.peak_price,
                    last_known_close=excluded.last_known_close,
                    below_sma50_streak=excluded.below_sma50_streak,
                    entry_fees=excluded.entry_fees,
                    entry_slippage=excluded.entry_slippage,
                    mom_score=excluded.mom_score,
                    updated_at=excluded.updated_at
                """,
                (
                    pos["ticker"],
                    pos["sector"],
                    int(pos["quantity"]),
                    float(pos["entry_price"]),
                    str(pos["entry_date"]),
                    float(pos["stop_loss_pct"]),
                    float(pos["peak_price"]),
                    float(pos["last_known_close"]),
                    int(pos.get("below_sma50_streak", 0)),
                    float(pos.get("entry_fees", 0.0)),
                    float(pos.get("entry_slippage", 0.0)),
                    float(mom_val) if mom_val is not None else None,
                    now,
                ),
            )

    def delete_position(self, ticker: str) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM positions WHERE ticker = ?", (ticker,))

    # --- pending_orders ---
    def add_pending_order(self, order: dict[str, Any]) -> int:
        now = config.now_vn_iso()
        rs_val = order.get("rs_score")
        mom_val = order.get("mom_score")
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT INTO pending_orders (
                    created_date, ticker, sector, side, quantity, est_price,
                    stop_loss_pct, reason, rs_score, mom_score, ai_risk_score, ai_summary,
                    status, defer_count, resolved_date, fill_price, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', 0, NULL, NULL, ?)
                """,
                (
                    str(order["created_date"]),
                    order["ticker"],
                    order["sector"],
                    order["side"],
                    int(order["quantity"]),
                    float(order["est_price"]),
                    order.get("stop_loss_pct"),
                    str(order["reason"]),
                    float(rs_val) if rs_val is not None else None,
                    float(mom_val) if mom_val is not None else None,
                    order.get("ai_risk_score"),
                    order.get("ai_summary"),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_active_pending_orders(self, side: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM pending_orders WHERE status IN ('PENDING', 'DEFERRED_FLOOR', 'DEFERRED_SUSPENDED')"
        params: list[Any] = []
        if side:
            query += " AND side = ?"
            params.append(side)
        query += " ORDER BY id ASC"
        return [dict(r) for r in self.conn.execute(query, params).fetchall()]

    def get_recent_pending_orders(self, limit: int = 30) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM pending_orders ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def update_pending_order(
        self,
        order_id: int,
        status: str,
        resolved_date: str | None = None,
        fill_price: float | None = None,
        defer_count: int | None = None,
        quantity: int | None = None,
        est_price: float | None = None,
    ) -> None:
        now = config.now_vn_iso()
        fields = ["status = ?", "updated_at = ?"]
        vals: list[Any] = [status, now]
        if resolved_date is not None:
            fields.append("resolved_date = ?")
            vals.append(resolved_date)
        if fill_price is not None:
            fields.append("fill_price = ?")
            vals.append(float(fill_price))
        if defer_count is not None:
            fields.append("defer_count = ?")
            vals.append(int(defer_count))
        if quantity is not None:
            fields.append("quantity = ?")
            vals.append(int(quantity))
        if est_price is not None:
            fields.append("est_price = ?")
            vals.append(float(est_price))
        vals.append(order_id)
        with self.conn:
            self.conn.execute(
                f"UPDATE pending_orders SET {', '.join(fields)} WHERE id = ?",
                vals,
            )

    # --- trades ---
    def record_trade(self, trade: dict[str, Any]) -> int:
        now = config.now_vn_iso()
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT INTO trades (
                    date, ticker, sector, side, quantity, order_open_price,
                    fill_price, gross_value, fee_vnd, tax_vnd, slippage_vnd,
                    net_cash_flow, entry_price, realized_pnl_vnd, realized_pnl_pct,
                    holding_days, reason, regime, param_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(trade["date"]),
                    trade["ticker"],
                    trade["sector"],
                    trade["side"],
                    int(trade["quantity"]),
                    float(trade["order_open_price"]),
                    float(trade["fill_price"]),
                    float(trade["gross_value"]),
                    float(trade["fee_vnd"]),
                    float(trade["tax_vnd"]),
                    float(trade["slippage_vnd"]),
                    float(trade["net_cash_flow"]),
                    trade.get("entry_price"),
                    trade.get("realized_pnl_vnd"),
                    trade.get("realized_pnl_pct"),
                    trade.get("holding_days"),
                    str(trade["reason"]),
                    str(trade["regime"]),
                    str(trade["param_version"]),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_trades(
        self,
        side: str | None = None,
        start_date: str | None = None,
        limit: int | None = None,
        desc: bool = False,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM trades WHERE 1=1"
        params: list[Any] = []
        if side:
            query += " AND side = ?"
            params.append(side)
        if start_date:
            query += " AND date >= ?"
            params.append(start_date)
        query += f" ORDER BY date {'DESC' if desc else 'ASC'}, id {'DESC' if desc else 'ASC'}"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)
        return [dict(r) for r in self.conn.execute(query, params).fetchall()]

    def count_weekly_buys(self, trade_date: str) -> int:
        """Count filled BUY trades + active pending BUY orders in the same ISO week."""
        dt = pd.Timestamp(trade_date)
        iso_year, iso_week, _ = dt.isocalendar()
        filled_rows = self.conn.execute(
            "SELECT date FROM trades WHERE side = 'BUY'"
        ).fetchall()
        pending_rows = self.conn.execute(
            "SELECT created_date FROM pending_orders "
            "WHERE side = 'BUY' AND status IN ('PENDING', 'DEFERRED_FLOOR', 'DEFERRED_SUSPENDED')"
        ).fetchall()
        count = 0
        for r in filled_rows:
            rd = pd.Timestamp(r["date"]).isocalendar()
            if rd[0] == iso_year and rd[1] == iso_week:
                count += 1
        for r in pending_rows:
            rd = pd.Timestamp(r["created_date"]).isocalendar()
            if rd[0] == iso_year and rd[1] == iso_week:
                count += 1
        return count

    # --- nav_history ---
    def upsert_nav_history(self, record: dict[str, Any]) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO nav_history (
                    date, nav, cash, equity_value, vnindex_close,
                    bot_return_pct, vnindex_return_pct, alpha_pct,
                    regime, drawdown_pct, open_positions,
                    cumulative_costs_vnd, param_version,
                    breadth_pct, breadth_above_sma50, breadth_total
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(date) DO UPDATE SET
                    nav=excluded.nav,
                    cash=excluded.cash,
                    equity_value=excluded.equity_value,
                    vnindex_close=excluded.vnindex_close,
                    bot_return_pct=excluded.bot_return_pct,
                    vnindex_return_pct=excluded.vnindex_return_pct,
                    alpha_pct=excluded.alpha_pct,
                    regime=excluded.regime,
                    drawdown_pct=excluded.drawdown_pct,
                    open_positions=excluded.open_positions,
                    cumulative_costs_vnd=excluded.cumulative_costs_vnd,
                    param_version=excluded.param_version,
                    breadth_pct=excluded.breadth_pct,
                    breadth_above_sma50=excluded.breadth_above_sma50,
                    breadth_total=excluded.breadth_total
                """,
                (
                    str(record["date"]),
                    float(record["nav"]),
                    float(record["cash"]),
                    float(record["equity_value"]),
                    float(record["vnindex_close"]),
                    float(record["bot_return_pct"]),
                    float(record["vnindex_return_pct"]),
                    float(record["alpha_pct"]),
                    str(record["regime"]),
                    float(record["drawdown_pct"]),
                    int(record["open_positions"]),
                    float(record["cumulative_costs_vnd"]),
                    str(record["param_version"]),
                    float(record["breadth_pct"]) if record.get("breadth_pct") is not None else None,
                    int(record["breadth_above_sma50"]) if record.get("breadth_above_sma50") is not None else None,
                    int(record["breadth_total"]) if record.get("breadth_total") is not None else None,
                ),
            )

    def get_nav_history(self, limit: int | None = None) -> list[dict[str, Any]]:
        if limit is not None:
            rows = self.conn.execute(
                "SELECT * FROM (SELECT * FROM nav_history ORDER BY date DESC LIMIT ?) ORDER BY date ASC",
                (limit,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM nav_history ORDER BY date ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    # --- lessons_learned ---
    def add_lesson(
        self,
        ticker: str,
        sector: str,
        lesson_text: str,
        weight: int = 3,
        source_trade_id: int | None = None,
    ) -> int:
        now = config.now_vn_iso()
        w = max(1, min(5, int(weight)))
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT INTO lessons_learned (
                    created_at, ticker, sector, lesson_text, weight, is_active, source_trade_id
                ) VALUES (?, ?, ?, ?, ?, 1, ?)
                """,
                (now, ticker, sector, lesson_text.strip(), w, source_trade_id),
            )
            return int(cur.lastrowid)

    def get_active_lessons(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM lessons_learned WHERE is_active = 1 ORDER BY weight DESC, id DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def replace_active_lessons(self, lessons: list[dict[str, Any]]) -> None:
        """Deactivate all current lessons and insert compressed active set."""
        now = config.now_vn_iso()
        with self.conn:
            self.conn.execute("UPDATE lessons_learned SET is_active = 0 WHERE is_active = 1")
            for item in lessons[: config.MAX_ACTIVE_LESSONS]:
                self.conn.execute(
                    """
                    INSERT INTO lessons_learned (
                        created_at, ticker, sector, lesson_text, weight, is_active, source_trade_id
                    ) VALUES (?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        item.get("created_at", now),
                        item.get("ticker", "ALL"),
                        item.get("sector", "ALL"),
                        str(item["lesson_text"]).strip(),
                        max(1, min(5, int(item.get("weight", 3)))),
                        item.get("source_trade_id"),
                    ),
                )

    # --- param_versions ---
    def get_active_param_version(self) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM param_versions WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None

    def get_previous_param_version(self, current_version: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            """
            SELECT * FROM param_versions
            WHERE version != ? AND status IN ('CHAMPION', 'RETIRED')
            ORDER BY id DESC LIMIT 1
            """,
            (current_version,),
        ).fetchone()
        return dict(row) if row else None

    def get_next_version_label(self) -> str:
        rows = self.conn.execute("SELECT version FROM param_versions").fetchall()
        max_num = 1
        for r in rows:
            v = str(r["version"]).lstrip("v")
            if v.isdigit():
                max_num = max(max_num, int(v))
        return f"v{max_num + 1}"

    def register_param_version(
        self,
        version: str,
        params: dict[str, float],
        promotion_notes: str,
        baseline_nav: float,
        baseline_vnindex: float | None,
        oos_return_pct: float | None = None,
        oos_max_dd_pct: float | None = None,
        oos_profit_factor: float | None = None,
    ) -> None:
        validated = config.validate_strategy_params(params)
        now = config.now_vn_iso()
        with self.conn:
            self.conn.execute(
                "UPDATE param_versions SET is_active = 0, status = 'RETIRED' WHERE is_active = 1"
            )
            self.conn.execute(
                """
                INSERT INTO param_versions (
                    version, created_at, params_json, is_active, status,
                    promotion_notes, baseline_nav, baseline_vnindex,
                    oos_return_pct, oos_max_dd_pct, oos_profit_factor
                ) VALUES (?, ?, ?, 1, 'CHAMPION', ?, ?, ?, ?, ?, ?)
                """,
                (
                    version,
                    now,
                    json.dumps(validated, ensure_ascii=False),
                    promotion_notes,
                    float(baseline_nav),
                    float(baseline_vnindex) if baseline_vnindex is not None else None,
                    oos_return_pct,
                    oos_max_dd_pct,
                    oos_profit_factor,
                ),
            )
        self.set_state("active_param_version", version)

    def rollback_to_param_version(self, target_version: str, bad_version: str, reason: str) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE param_versions SET is_active = 0, status = 'ROLLED_BACK', promotion_notes = ? WHERE version = ?",
                (reason, bad_version),
            )
            self.conn.execute(
                "UPDATE param_versions SET is_active = 1, status = 'CHAMPION' WHERE version = ?",
                (target_version,),
            )
        self.set_state("active_param_version", target_version)

    def get_param_versions(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM param_versions ORDER BY id DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    # --- system_events ---
    def log_event(
        self,
        event_type: str,
        message: str,
        trade_date: str = "",
        severity: str = "INFO",
        ticker: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> int:
        now = config.now_vn_iso()
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT INTO system_events (
                    timestamp, trade_date, event_type, severity, ticker, message, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    trade_date or now[:10],
                    event_type,
                    severity,
                    ticker,
                    message,
                    json.dumps(details or {}, ensure_ascii=False),
                ),
            )
            return int(cur.lastrowid)

    def get_system_events(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM system_events ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def count_integrity_errors(self, start_date: str | None = None) -> int:
        placeholders = ",".join("?" for _ in config.INTEGRITY_ERROR_TYPES)
        query = f"SELECT COUNT(*) AS cnt FROM system_events WHERE event_type IN ({placeholders})"
        params: list[Any] = list(config.INTEGRITY_ERROR_TYPES)
        if start_date:
            query += " AND trade_date >= ?"
            params.append(start_date)
        row = self.conn.execute(query, params).fetchone()
        return int(row["cnt"]) if row else 0

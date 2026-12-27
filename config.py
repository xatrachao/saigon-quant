"""Core configuration, 25-stock VN watchlist, market rules, and v4.1 Final hard-locked PARAM_BOUNDS."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
DOCS_DIR = BASE_DIR / "docs"
DB_PATH = DATA_DIR / "portfolio.db"
CACHE_DB_PATH = DATA_DIR / "market_cache.db"
FUNDAMENTALS_SEED_PATH = DATA_DIR / "fundamentals_seed.json"
STRATEGY_PARAMS_PATH = DATA_DIR / "strategy_params.json"
DASHBOARD_HTML_PATH = DOCS_DIR / "index.html"
SKILL_PATH = BASE_DIR / ".agents" / "skills" / "vn-quant-guard" / "SKILL.md"

VN_TZ = timezone(timedelta(hours=7))


def now_vn() -> datetime:
    """Return current datetime in Vietnam time (UTC+7)."""
    return datetime.now(VN_TZ)


def now_vn_iso() -> str:
    """Return ISO-8601 timestamp string in Vietnam time (UTC+7)."""
    return now_vn().isoformat(timespec="seconds")


# Watchlist v4.1 Final: 25 liquid leading HOSE bluechips mapped to 8 sectors
SECTOR_MAP: dict[str, str] = {
    # Banking (8)
    "VCB": "Banking",
    "BID": "Banking",
    "CTG": "Banking",
    "MBB": "Banking",
    "ACB": "Banking",
    "TCB": "Banking",
    "STB": "Banking",
    "VPB": "Banking",
    # Securities (3)
    "SSI": "Securities",
    "VCI": "Securities",
    "HCM": "Securities",
    # Tech (2)
    "FPT": "Tech",
    "CTR": "Tech",
    # Retail (4)
    "MWG": "Retail",
    "PNJ": "Retail",
    "FRT": "Retail",
    "DGW": "Retail",
    # Steel (2)
    "HPG": "Steel",
    "HSG": "Steel",
    # Chemicals (2)
    "DGC": "Chemicals",
    "DCM": "Chemicals",
    # Industrial_Logistics (2)
    "GMD": "Industrial_Logistics",
    "KBC": "Industrial_Logistics",
    # Energy_Utilities (2)
    "GAS": "Energy_Utilities",
    "REE": "Energy_Utilities",
}
WATCHLIST: list[str] = list(SECTOR_MAP.keys())
BENCHMARK_TICKER: str = "VNINDEX"

# Portfolio & Vietnam market transaction costs
INITIAL_CAPITAL: float = 100_000_000.0  # 100M VND, no margin
BUY_FEE_RATE: float = 0.0015  # 0.15%
SELL_FEE_RATE: float = 0.0015  # 0.15%
SELL_TAX_RATE: float = 0.0010  # 0.10%
SELL_TOTAL_COST_RATE: float = SELL_FEE_RATE + SELL_TAX_RATE  # 0.25%
SLIPPAGE: float = 0.003  # 0.30% per side
LOT_SIZE: int = 100

# HOSE microstructure & data sanity limits
HOSE_CEILING_LOCK_RATIO: float = 1.068
HOSE_FLOOR_LOCK_RATIO: float = 0.932
HOSE_MAX_FILL_RATIO: float = 1.07
HOSE_MIN_FILL_RATIO: float = 0.93
MAX_BUY_OPEN_GAP_RATIO: float = 1.035  # Reject BUY only on extreme >+3.5% open gap
SANITY_MAX_DAILY_MOVE: float = 0.072  # +-7.2%
SPLIT_ANOMALY_THRESHOLD: float = 0.10  # >10% single-session close jump guard
CORPORATE_ACTION_DIFF_THRESHOLD: float = 0.015  # 1.5%

# Portfolio sizing, Monthly 2-Beat Rotation & Black-Swan Protection (v4.1 Final Q1 Core)
SECTOR_CAP: int = 2
MAX_POSITIONS: int = 4
TARGET_WEIGHT: float = 0.25  # Equal weight 25% NAV/position
SINGLE_LOT_MAX_WEIGHT: float = 0.30  # High-priced 1-lot override max 30% NAV
SETTLEMENT_TRADING_DAYS: int = 2  # Signal from D_fill+2 end; fill from D_fill+3 morning
REBALANCE_WINDOW_SESSIONS: int = 3  # 2-beat monthly rotation window (first 3 sessions of month)

# Informational Drawdown Warning (replaces buy-locking Kill-Switch in v4.1 Final)
DRAWDOWN_WARNING_DD: float = 0.20  # >= 20% drawdown sends Telegram warning without locking buys
DRAWDOWN_WARNING_RESET_DD: float = 0.15  # Re-arms warning once DD recovers below 15%

# Market context display config (informational only in v4.1 — never locks buys or forces sells)
REGIME_CONFIG: dict[str, dict[str, Any]] = {
    "UPTREND": {
        "max_positions": MAX_POSITIONS,
        "max_weight": TARGET_WEIGHT,
    },
    "DOWNTREND": {
        "max_positions": MAX_POSITIONS,
        "max_weight": TARGET_WEIGHT,
    },
}

# Provider failover chains (DNSE & Simplize work reliably from both VN and GitHub Actions US IPs)
VNSTOCK_V6_SOURCES: list[str] = ["dnse", "tcbs", "fhsc", "ssi"]
VNSTOCK_LEGACY_SOURCES: list[str] = ["VCI", "TCBS"]
PUBLIC_OHLCV_SOURCES: list[str] = ["DNSE", "VCI", "SSI"]
FUNDAMENTAL_SOURCES: list[str] = ["SIMPLIZE", "VCI"]

# Minimum Quality Filter thresholds (PIT 45d — no P/E <= 20 ceiling)
MIN_AVG_TRADING_VALUE_20D: float = 30_000_000_000.0  # 30B VND
MIN_ROE: float = 0.10  # 10%
MAX_DEBT_TO_EQUITY: float = 1.5
MIN_BANK_ROA: float = 0.010  # 1.0%
PIT_REPORTING_LAG_DAYS: int = 45

# Hard-locked v4.1 Final parameter bounds for Bounded Self-Improvement (Multi-Fold Walk-Forward)
PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "rank_buffer": (6, 10),
    "skip_days": (15, 25),
    "lookback_days": (105, 147),
    "catastrophe_stop_pct": (0.18, 0.25),
}
INT_PARAM_KEYS: frozenset[str] = frozenset({"rank_buffer", "skip_days", "lookback_days"})

DEFAULT_STRATEGY_PARAMS: dict[str, float | int] = {
    "rank_buffer": 8,
    "skip_days": 21,
    "lookback_days": 126,
    "catastrophe_stop_pct": 0.20,
}

# Data sync & self-improvement settings
HISTORY_BOOTSTRAP_CALENDAR_DAYS: int = 1150
OPTIMIZE_HISTORY_DAYS: int = 540
DAILY_INCREMENTAL_CALENDAR_DAYS: int = 25
FUNDAMENTALS_REFRESH_DAYS: int = 30  # Auto-refresh quarterly BCTC every 30 days
MAX_ACTIVE_LESSONS: int = 15
MAX_PROMPT_LESSONS: int = 10
ROLLBACK_BOT_DD: float = 0.08
ROLLBACK_VNINDEX_MAX_DD: float = 0.04

# Walk-Forward Promotion Gate thresholds
WF_IS_DAYS: int = 270
WF_OOS_DAYS: int = 90
WF_MIN_OOS_TRADES: int = 6
WF_MIN_PROFIT_FACTOR: float = 1.3
WF_MAX_DRAWDOWN_PCT: float = 12.0
WF_MIN_IMPROVEMENT_RATIO: float = 1.10

# 60-Session Live Readiness Evaluator constants (calibrated for v4.1 monthly rotation)
EVAL_WINDOW_DAYS: int = 60
EVAL_MIN_CLOSED_TRADES: int = 2
EVAL_MIN_REBALANCE_MONTHS: int = 3
EVAL_MAX_DRAWDOWN_PCT: float = 15.0
RISK_FREE_RATE_ANNUAL: float = 0.05
TRADING_DAYS_PER_YEAR: int = 250

# Integrity event types tracked by evaluator.py
INTEGRITY_ERROR_TYPES: frozenset[str] = frozenset(
    {
        "INTEGRITY_T25_VIOLATION",
        "INTEGRITY_SECTOR_CAP_VIOLATION",
        "INTEGRITY_FALSE_DIVIDEND_STOP",
    }
)


def get_gemini_api_key() -> str:
    return os.getenv("GEMINI_API_KEY", "").strip()


GEMINI_FALLBACK_MODELS: list[str] = ["gemini-3.1-flash-lite", "gemini-4-hydrogen"]


def get_gemini_model() -> str:
    return os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite").strip() or "gemini-3.1-flash-lite"


def get_telegram_bot_token() -> str:
    return os.getenv("TELEGRAM_BOT_TOKEN", "").strip()


def get_telegram_chat_id() -> str:
    return os.getenv("TELEGRAM_CHAT_ID", "").strip()


DEFAULT_DASHBOARD_URL: str = "https://xatrachao.github.io/saigon-quant/"
STALE_DATA_ALERT_DAYS: int = 5


def get_dashboard_url() -> str:
    return os.getenv("DASHBOARD_URL", DEFAULT_DASHBOARD_URL).strip()


def validate_strategy_params(params: dict[str, Any]) -> dict[str, float | int]:
    """Validate that all 4 v4.1 Final strategy parameters exist and lie strictly within PARAM_BOUNDS."""
    validated: dict[str, float | int] = {}
    for key, (low, high) in PARAM_BOUNDS.items():
        if key not in params:
            raise ValueError(f"Missing required strategy parameter: {key}")
        try:
            val = float(params[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric value for {key}: {params[key]!r}") from exc
        if not (low <= val <= high):
            raise ValueError(
                f"Parameter {key}={val} is outside PARAM_BOUNDS [{low}, {high}]"
            )
        if key in INT_PARAM_KEYS:
            if not val.is_integer():
                raise ValueError(
                    f"Parameter {key}={val} must be an integer within [{int(low)}, {int(high)}]"
                )
            validated[key] = int(val)
        else:
            validated[key] = round(val, 4)
    return validated


def clamp_strategy_params(params: dict[str, Any]) -> dict[str, float | int]:
    """Clamp strategy parameters into PARAM_BOUNDS."""
    clamped: dict[str, float | int] = {}
    for key, (low, high) in PARAM_BOUNDS.items():
        raw = float(params.get(key, DEFAULT_STRATEGY_PARAMS[key]))
        bounded = max(float(low), min(float(high), raw))
        clamped[key] = int(round(bounded)) if key in INT_PARAM_KEYS else round(bounded, 4)
    return validate_strategy_params(clamped)


def load_strategy_params(path: Path = STRATEGY_PARAMS_PATH) -> dict[str, Any]:
    """Load strategy_params.json and verify all parameters lie within PARAM_BOUNDS."""
    if not path.exists():
        data: dict[str, Any] = {
            "version": "v1",
            "updated_at": now_vn_iso(),
            **DEFAULT_STRATEGY_PARAMS,
        }
        save_strategy_params(data, path=path)
        return data

    raw = json.loads(path.read_text(encoding="utf-8"))
    validated = validate_strategy_params(raw)
    return {
        "version": str(raw.get("version", "v1")),
        "updated_at": str(raw.get("updated_at", now_vn_iso())),
        **validated,
    }


def save_strategy_params(data: dict[str, Any], path: Path = STRATEGY_PARAMS_PATH) -> dict[str, Any]:
    """Validate against PARAM_BOUNDS and write strategy_params.json."""
    validated = validate_strategy_params(data)
    payload: dict[str, Any] = {
        "version": str(data.get("version", "v1")),
        "updated_at": str(data.get("updated_at", now_vn_iso())),
        **validated,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload

"""Tier-1 Self-Improvement: Post-mortem trade lessons and memory compression (max 15 active)."""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import BaseModel, Field

import config
from src.ai_brake import GeminiAIBrake
from src.database import Database

logger = logging.getLogger(__name__)


class PostMortemResult(BaseModel):
    has_lesson: bool
    lesson_text: str = ""
    weight: int = Field(default=3, ge=1, le=5)


class CompressedLessonItem(BaseModel):
    ticker: str = "ALL"
    sector: str = "ALL"
    lesson_text: str
    weight: int = Field(default=3, ge=1, le=5)


class CompressedLessonsPayload(BaseModel):
    lessons: list[CompressedLessonItem]


def _truncate_words(text: str, max_words: int = 29) -> str:
    words = text.strip().split()
    return " ".join(words[:max_words])


def analyze_closed_trade(
    db: Database,
    trade: dict[str, Any],
    regime_info: dict[str, Any] | None = None,
    ai_brake: GeminiAIBrake | None = None,
    dry_run: bool = False,
) -> dict[str, Any] | None:
    """Extract at most 1 concise (<30 words) lesson after a closed SELL trade."""
    pnl_pct = float(trade.get("realized_pnl_pct") or 0.0)
    holding_days = int(trade.get("holding_days") or 0)
    regime_name = str((regime_info or {}).get("regime", trade.get("regime", "DOWNTREND")))
    vni_period_drop = float((regime_info or {}).get("vnindex_period_return_pct", 0.0))

    # Skip lessons when a loss is purely driven by a severe broad market crash
    if pnl_pct < 0 and regime_name in ("BEAR", "RISK_OFF", "DOWNTREND") and vni_period_drop <= -5.0:
        db.log_event(
            event_type="POST_MORTEM_SKIP",
            message=f"Bỏ qua bài học {trade['ticker']} do lỗ thuần túy vì VNINDEX sập ({vni_period_drop:.2f}%)",
            trade_date=str(trade.get("date", "")),
            severity="INFO",
            ticker=trade["ticker"],
        )
        return {"has_lesson": False, "reason": "SEVERE_MARKET_CRASH"}

    # Focus lesson extraction on losing trades or fast exits within 10 sessions
    if pnl_pct >= 0 and holding_days > 10:
        return None

    brake = ai_brake or GeminiAIBrake()
    if not brake.api_key:
        if dry_run:
            return {"has_lesson": False, "reason": "DRY_RUN_NO_KEY"}
        return None

    sys_prompt = (
        "Bạn là chuyên gia hậu kiểm giao dịch định lượng chứng khoán Việt Nam. "
        "Từ lệnh đóng dưới đây, rút ra tối đa 1 bài học thực chiến ngắn gọn DƯỚI 30 TỪ "
        "và trọng số weight (1-5). Nếu lỗi thuần túy do thị trường chung VNINDEX sập mạnh "
        "thì đặt has_lesson=false. "
        'Chỉ trả về JSON: {"has_lesson": bool, "lesson_text": str, "weight": 1..5}.'
    )
    user_prompt = json.dumps(
        {
            "ticker": trade["ticker"],
            "sector": trade["sector"],
            "entry_price": trade.get("entry_price"),
            "fill_price": trade.get("fill_price"),
            "realized_pnl_pct": round(pnl_pct, 2),
            "holding_days": holding_days,
            "reason": trade.get("reason"),
            "regime": regime_name,
            "vnindex_period_return_pct": round(vni_period_drop, 2),
        },
        ensure_ascii=False,
    )

    try:
        raw = brake.call_json_task(user_prompt, sys_prompt)
        parsed = PostMortemResult.model_validate(raw)
        if not parsed.has_lesson or not parsed.lesson_text.strip():
            return {"has_lesson": False, "reason": "AI_NO_LESSON"}

        lesson_text = _truncate_words(parsed.lesson_text, 29)
        lesson_id = db.add_lesson(
            ticker=trade["ticker"],
            sector=trade["sector"],
            lesson_text=lesson_text,
            weight=parsed.weight,
            source_trade_id=trade.get("id"),
        )
        db.log_event(
            event_type="POST_MORTEM_LESSON",
            message=f"Thêm bài học #{lesson_id} [{trade['ticker']} w={parsed.weight}]: {lesson_text}",
            trade_date=str(trade.get("date", "")),
            severity="INFO",
            ticker=trade["ticker"],
        )
        return {
            "has_lesson": True,
            "lesson_id": lesson_id,
            "lesson_text": lesson_text,
            "weight": parsed.weight,
        }
    except Exception as exc:
        logger.warning("Post-mortem lesson extraction failed for %s: %s", trade["ticker"], exc)
        return None


def _deterministic_compress(
    active_lessons: list[dict[str, Any]], max_lessons: int
) -> list[dict[str, Any]]:
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    ordered = sorted(
        active_lessons,
        key=lambda x: (int(x.get("weight", 1)), int(x.get("id", 0))),
        reverse=True,
    )
    for item in ordered:
        norm = " ".join(str(item["lesson_text"]).lower().split())
        if norm in seen:
            continue
        seen.add(norm)
        deduped.append(
            {
                "created_at": item.get("created_at", config.now_vn_iso()),
                "ticker": item.get("ticker", "ALL"),
                "sector": item.get("sector", "ALL"),
                "lesson_text": _truncate_words(str(item["lesson_text"]), 29),
                "weight": max(1, min(5, int(item.get("weight", 3)))),
                "source_trade_id": item.get("source_trade_id"),
            }
        )
        if len(deduped) >= max_lessons:
            break
    return deduped


def compress_lessons(
    db: Database,
    ai_brake: GeminiAIBrake | None = None,
    max_lessons: int = config.MAX_ACTIVE_LESSONS,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Compress active AI lessons so count never exceeds max_lessons (15)."""
    active = db.get_active_lessons()
    before_count = len(active)
    if before_count <= max_lessons:
        return {
            "before": before_count,
            "after": before_count,
            "method": "NONE_NEEDED",
        }

    brake = ai_brake or GeminiAIBrake()
    method = "DETERMINISTIC_FALLBACK"
    compressed: list[dict[str, Any]] | None = None

    if brake.api_key:
        sys_prompt = (
            f"Bạn là quản trị viên bộ nhớ AI cho bot chứng khoán Việt Nam. "
            f"Hãy gộp các bài học trùng lặp và giữ lại ĐÚNG tối đa {max_lessons} bài học "
            "chất lượng nhất (mỗi bài dưới 30 từ, weight 1-5). "
            'Chỉ trả về JSON: {"lessons": [{"ticker": str, "sector": str, "lesson_text": str, "weight": 1..5}]}.'
        )
        payload = [
            {
                "ticker": l["ticker"],
                "sector": l["sector"],
                "lesson_text": l["lesson_text"],
                "weight": l["weight"],
            }
            for l in active
        ]
        try:
            raw = brake.call_json_task(json.dumps(payload, ensure_ascii=False), sys_prompt)
            validated = CompressedLessonsPayload.model_validate(raw)
            if validated.lessons:
                compressed = [
                    {
                        "created_at": config.now_vn_iso(),
                        "ticker": x.ticker,
                        "sector": x.sector,
                        "lesson_text": _truncate_words(x.lesson_text, 29),
                        "weight": x.weight,
                        "source_trade_id": None,
                    }
                    for x in sorted(validated.lessons, key=lambda i: i.weight, reverse=True)[:max_lessons]
                ]
                method = "GEMINI_MERGE"
        except Exception as exc:
            logger.warning("Gemini lesson compression failed, falling back to deterministic: %s", exc)

    if compressed is None:
        compressed = _deterministic_compress(active, max_lessons)

    if not dry_run:
        db.replace_active_lessons(compressed)
        db.log_event(
            event_type="LESSON_COMPRESSION",
            message=f"Nén bài học AI: {before_count} -> {len(compressed)} bài ({method})",
            trade_date=config.now_vn().date().isoformat(),
            severity="INFO",
            details={"before": before_count, "after": len(compressed), "method": method},
        )

    return {
        "before": before_count,
        "after": len(compressed),
        "method": method,
    }

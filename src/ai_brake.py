"""Gemini AI Safety Brake with Google Search Grounding, batching, Pydantic validation, and Fail-Safe rules."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Literal

from pydantic import BaseModel, Field

import config
from src.database import Database

logger = logging.getLogger(__name__)


class TickerRiskAssessment(BaseModel):
    ticker: str
    status: Literal["SAFE", "RED_FLAG"]
    risk_score: int = Field(ge=1, le=10)
    red_flags_detected: list[str] = Field(default_factory=list)
    summary_vi: str


class BatchRiskResponse(BaseModel):
    assessments: list[TickerRiskAssessment]


def extract_json_from_text(text: str) -> Any:
    """Extract JSON payload cleanly using JSONDecoder.raw_decode so prose braces never break parsing."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Empty model response text")

    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    candidates_text = [fenced.group(1).strip(), cleaned] if fenced else [cleaned]

    decoder = json.JSONDecoder()
    for block in candidates_text:
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            pass
        for idx, ch in enumerate(block):
            if ch in "{[":
                try:
                    obj, _ = decoder.raw_decode(block[idx:])
                    if isinstance(obj, (dict, list)):
                        return obj
                except json.JSONDecodeError:
                    continue

    raise ValueError(f"Unable to parse valid JSON from Gemini output: {cleaned[:200]}")


def select_relevant_lessons(
    db: Database,
    tickers: list[str],
    sectors: list[str],
    limit: int = config.MAX_PROMPT_LESSONS,
) -> list[dict[str, Any]]:
    """Prioritize same ticker > same sector > highest weight active lessons."""
    lessons = db.get_active_lessons()
    if not lessons:
        return []
    tset = set(tickers)
    sset = set(sectors)

    def _rank(item: dict[str, Any]) -> tuple[int, int, int]:
        ticker_match = 2 if item["ticker"] in tset else (1 if item["ticker"] == "ALL" else 0)
        sector_match = 2 if item["sector"] in sset else (1 if item["sector"] == "ALL" else 0)
        return (ticker_match + sector_match, int(item.get("weight", 1)), int(item.get("id", 0)))

    ranked = sorted(lessons, key=_rank, reverse=True)
    return ranked[:limit]


def _format_lessons_block(lessons: list[dict[str, Any]]) -> str:
    if not lessons:
        return "Chưa có bài học lịch sử nào."
    lines = [
        f"- [{l['ticker']}/{l['sector']} | w={l['weight']}] {l['lesson_text']}"
        for l in lessons[: config.MAX_PROMPT_LESSONS]
    ]
    return "\n".join(lines)


class GeminiAIBrake:
    """Safety Brake using google-genai with Google Search Grounding and strict Fail-Safe."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        request_delay: float = 1.5,
    ) -> None:
        self.api_key = api_key if api_key is not None else config.get_gemini_api_key()
        self.model = model if model is not None else config.get_gemini_model()
        self.request_delay = request_delay
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if not self.api_key:
            raise RuntimeError("Missing GEMINI_API_KEY")
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _call_gemini(
        self,
        prompt: str,
        system_instruction: str,
        use_search: bool = True,
    ) -> str:
        from google.genai import types

        client = self._get_client()
        kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "temperature": 0.0,
        }
        if use_search:
            kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]

        cfg = types.GenerateContentConfig(**kwargs)
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                resp = client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=cfg,
                )
                text = getattr(resp, "text", None)
                if not text:
                    raise RuntimeError("Empty text response from Gemini")
                if self.request_delay > 0:
                    time.sleep(self.request_delay)
                return str(text)
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                is_rate_limit = "429" in msg or "quota" in msg or "resource_exhausted" in msg
                if attempt < 2 and is_rate_limit:
                    time.sleep(3.0 * (attempt + 1))
                    continue
                if attempt < 2:
                    time.sleep(1.5)
                    continue
        raise RuntimeError(f"Gemini API call failed: {last_exc}")

    def evaluate_buy_candidate(
        self,
        ticker: str,
        sector: str,
        context: dict[str, Any],
        lessons: list[dict[str, Any]] | None = None,
        dry_run: bool = False,
    ) -> TickerRiskAssessment:
        """Screen a BUY candidate. FAIL-SAFE: any live error or risk_score>=8 returns RED_FLAG."""
        if not self.api_key:
            if dry_run:
                return TickerRiskAssessment(
                    ticker=ticker,
                    status="SAFE",
                    risk_score=2,
                    red_flags_detected=[],
                    summary_vi="[MOCK] Chưa cấu hình GEMINI_API_KEY trong chế độ dry-run.",
                )
            return TickerRiskAssessment(
                ticker=ticker,
                status="RED_FLAG",
                risk_score=10,
                red_flags_detected=["FAIL_SAFE_NO_API_KEY"],
                summary_vi="Fail-Safe: Thiếu GEMINI_API_KEY -> hủy lệnh mua để bảo toàn vốn.",
            )

        sys_prompt = (
            "Bạn là Phanh An Toàn Quản Trị Rủi Ro (AI Risk Brake) cho hệ thống giao dịch định lượng "
            "chứng khoán Việt Nam. Hãy tìm kiếm tin tức mới nhất (30 ngày gần đây) qua Google Search "
            "để phát hiện rủi ro nghiêm trọng: điều tra/bắt bớ lãnh đạo, gian lận BCTC, bán giải chấp lớn, "
            "nợ xấu tăng đột biến, hủy niêm yết, kiện tụng trọng yếu, hoặc cảnh báo kiểm toán.\n"
            f"Bài học kinh nghiệm cần lưu ý:\n{_format_lessons_block(lessons or [])}\n"
            "Chỉ trả về DUY NHẤT JSON hợp lệ với các trường: "
            '{"ticker": str, "status": "SAFE"|"RED_FLAG", "risk_score": 1..10, '
            '"red_flags_detected": [str], "summary_vi": str}.'
        )
        user_prompt = (
            f"Kiểm tra rủi ro trước khi MUA cổ phiếu HOSE: {ticker} (Ngành: {sector}).\n"
            f"Bối cảnh kỹ thuật: {json.dumps(context, ensure_ascii=False)}"
        )

        try:
            text = self._call_gemini(user_prompt, sys_prompt, use_search=True)
            parsed = extract_json_from_text(text)
            if isinstance(parsed, list) and parsed:
                parsed = parsed[0]
            if isinstance(parsed, dict):
                parsed["ticker"] = ticker
            assessment = TickerRiskAssessment.model_validate(parsed)
            # Consistency fail-safe: high risk score ALWAYS forces RED_FLAG even if model labeled SAFE
            if assessment.risk_score >= 8 and assessment.status != "RED_FLAG":
                assessment = assessment.model_copy(
                    update={
                        "status": "RED_FLAG",
                        "red_flags_detected": [
                            *assessment.red_flags_detected,
                            "FORCED_RED_FLAG_HIGH_RISK_SCORE",
                        ],
                    }
                )
            return assessment
        except Exception as exc:
            logger.warning("AI Brake BUY fail-safe triggered for %s: %s", ticker, exc)
            return TickerRiskAssessment(
                ticker=ticker,
                status="RED_FLAG",
                risk_score=10,
                red_flags_detected=["FAIL_SAFE_API_ERROR"],
                summary_vi=f"Fail-Safe: Lỗi Gemini/JSON ({str(exc)[:100]}) -> hủy mua để bảo toàn vốn.",
            )

    def scan_portfolio_batch(
        self,
        positions_info: list[dict[str, Any]],
        lessons: list[dict[str, Any]] | None = None,
        dry_run: bool = False,
    ) -> tuple[dict[str, TickerRiskAssessment], str | None]:
        """Scan ALL held positions in ONE batched Gemini call.

        On live API error, returns safe keep-position defaults + warning message (never panic-sells).
        """
        if not positions_info:
            return {}, None

        if not self.api_key:
            if dry_run:
                out = {
                    p["ticker"]: TickerRiskAssessment(
                        ticker=p["ticker"],
                        status="SAFE",
                        risk_score=2,
                        red_flags_detected=[],
                        summary_vi="[MOCK] Không phát hiện cờ đỏ trong dry-run.",
                    )
                    for p in positions_info
                }
                return out, None
            warn = "Thiếu GEMINI_API_KEY khi quét rủi ro danh mục -> giữ nguyên vị thế (không bán tháo)."
            logger.warning(warn)
            return {}, warn

        tickers = [p["ticker"] for p in positions_info]
        sys_prompt = (
            "Bạn là Hệ Thống Quét Rủi Ro Khẩn Cấp Hằng Ngày cho danh mục chứng khoán Việt Nam. "
            "Dùng Google Search kiểm tra tin xấu mới nhất (7 ngày gần đây) cho TẤT CẢ mã trong danh sách. "
            "Chỉ gắn RED_FLAG (risk_score >= 8) khi có biến cố trọng yếu thực sự.\n"
            f"Bài học kinh nghiệm:\n{_format_lessons_block(lessons or [])}\n"
            "Chỉ trả về DUY NHẤT JSON hợp lệ có cấu trúc: "
            '{"assessments": [{"ticker": str, "status": "SAFE"|"RED_FLAG", '
            '"risk_score": 1..10, "red_flags_detected": [str], "summary_vi": str}]}.'
        )
        user_prompt = (
            f"Quét rủi ro khẩn cấp cho {len(tickers)} mã đang nắm giữ: {', '.join(tickers)}.\n"
            f"Chi tiết vị thế: {json.dumps(positions_info, ensure_ascii=False)}"
        )

        try:
            text = self._call_gemini(user_prompt, sys_prompt, use_search=True)
            parsed = extract_json_from_text(text)
            if isinstance(parsed, list):
                parsed = {"assessments": parsed}
            validated = BatchRiskResponse.model_validate(parsed)
            return {a.ticker.upper(): a for a in validated.assessments}, None
        except Exception as exc:
            warn = f"Lỗi Gemini Batch Scan ({str(exc)[:120]}) -> giữ nguyên vị thế, không bán tháo."
            logger.warning(warn)
            return {}, warn

    def call_json_task(self, prompt: str, system_instruction: str) -> Any:
        """Utility for Tier-1 Post-Mortem & lesson compression (no search tool needed)."""
        text = self._call_gemini(prompt, system_instruction, use_search=False)
        return extract_json_from_text(text)

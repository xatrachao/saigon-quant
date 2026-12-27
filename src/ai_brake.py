"""Gemini AI Safety Brake with Google Search Grounding, batching, Pydantic validation, and Fail-Safe rules."""

from __future__ import annotations

import json
import logging
import re
import time
import xml.etree.ElementTree as ET
from typing import Any, Literal

import requests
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


def fetch_vn_stock_news_rss(
    ticker: str,
    max_items: int = 6,
    timeout: int = 10,
) -> list[str]:
    """Fetch recent Vietnamese stock news headlines via free Google News RSS (zero API key)."""
    url = f"https://news.google.com/rss/search?q={ticker}+chung+khoan+HOSE&hl=vi&gl=VN&ceid=VN:vi"
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/126.0.0.0"},
            timeout=timeout,
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        headlines: list[str] = []
        for item in root.findall(".//item")[:max_items]:
            title = (item.findtext("title") or "").strip()
            pub_date = (item.findtext("pubDate") or "").strip()
            if not title:
                continue
            headlines.append(f"[{pub_date}] {title}" if pub_date else title)
        return headlines
    except Exception as exc:
        logger.debug("Google News RSS fetch failed for %s: %s", ticker, exc)
        return []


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

    def _candidate_models(self) -> list[str]:
        """Return deduplicated ordered model list: configured primary then fallbacks."""
        candidates: list[str] = []
        for name in [self.model, *config.GEMINI_FALLBACK_MODELS]:
            cleaned = (name or "").strip()
            if cleaned and cleaned not in candidates:
                candidates.append(cleaned)
        return candidates

    def _build_rss_news_block(self, news_tickers: list[str]) -> str:
        """Build a Vietnamese news context block from Google News RSS for Free-Tier fallback."""
        if not news_tickers:
            return ""
        per_ticker = 6 if len(news_tickers) == 1 else 4
        sections: list[str] = []
        for t in news_tickers:
            items = fetch_vn_stock_news_rss(t, max_items=per_ticker)
            if items:
                joined = "\n".join(f"  - {line}" for line in items)
                sections.append(f"{t}:\n{joined}")
            else:
                sections.append(f"{t}: Không tìm thấy tiêu đề tin tức bất thường mới trên Google News RSS.")
        return "\n\nTin tức mới nhất từ Google News RSS:\n" + "\n".join(sections)

    def _call_gemini(
        self,
        prompt: str,
        system_instruction: str,
        use_search: bool = True,
        news_tickers: list[str] | None = None,
    ) -> str:
        from google.genai import types

        client = self._get_client()
        models = self._candidate_models()
        not_found_models: set[str] = set()
        last_exc: Exception | None = None

        # 1. If use_search=True, try Google Search Grounding first; on 429 fall back to RSS immediately.
        fallback_to_rss = False
        if use_search:
            search_cfg = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.0,
                tools=[types.Tool(google_search=types.GoogleSearch())],
            )
            for model_name in models:
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=search_cfg,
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
                    if "404" in msg or "not_found" in msg:
                        not_found_models.add(model_name)
                        logger.info("Gemini model %s not found for search grounding, trying next.", model_name)
                        continue
                    if "429" in msg or "quota" in msg or "resource_exhausted" in msg:
                        logger.info(
                            "Google Search Grounding quota exhausted (429) on %s; falling back to Google News RSS.",
                            model_name,
                        )
                        fallback_to_rss = True
                        break
                    logger.debug("Gemini search grounding call failed on %s: %s", model_name, exc)
                    fallback_to_rss = True
                    break

        # 2. Standard generate_content without search tool (direct for use_search=False, or RSS fallback).
        effective_prompt = prompt
        if use_search and fallback_to_rss:
            effective_prompt = prompt + self._build_rss_news_block(news_tickers or [])

        plain_cfg = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.0,
        )
        for model_name in [m for m in models if m not in not_found_models]:
            for attempt in range(2):
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=effective_prompt,
                        config=plain_cfg,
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
                    if "404" in msg or "not_found" in msg:
                        logger.info("Gemini model %s not found (404), trying fallback model.", model_name)
                        break
                    is_transient = (
                        "429" in msg
                        or "quota" in msg
                        or "resource_exhausted" in msg
                        or "503" in msg
                        or "unavailable" in msg
                    )
                    if attempt == 0 and is_transient:
                        time.sleep(1.5)
                        continue
                    break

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
            text = self._call_gemini(
                user_prompt,
                sys_prompt,
                use_search=True,
                news_tickers=[ticker],
            )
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
            text = self._call_gemini(
                user_prompt,
                sys_prompt,
                use_search=True,
                news_tickers=tickers,
            )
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

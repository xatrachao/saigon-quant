---
name: vn-data-ops
description: Operational playbook for vn-paper-trader data pipeline, Vietnam market data providers (DNSE, Simplize, VCI, SSI), corporate actions/splits, split-SQLite storage (portfolio.db vs market_cache.db), and Windows PowerShell 5.1 safety. Use when debugging price/BCTC fetch failures, corporate action adjustments, DB migrations, or stale market data.
---

# Vietnam Market Data & Split-DB Ops (`vn-data-ops`)

Sổ tay vận hành và xử lý sự cố tầng dữ liệu cho `c:\Financial\vn-paper-trader` (v4.1 Final).

## 1. Chuỗi nguồn dữ liệu ưu tiên (chống chặn IP GitHub Actions Mỹ)

- **OHLCV (giá & khối lượng):** `DNSE` (chính) → `VCI` → `SSI` (`config.PUBLIC_OHLCV_SOURCES`).
  - *Lưu ý thực tế:* `trading.vietcap.com.vn` (`VCI`) thường trả `400 Bad Request` từ IP cloud US của GitHub Actions. Luôn giữ `DNSE` làm nguồn chính.
- **BCTC quý (PIT 45 ngày):** `SIMPLIZE` (chính) → `VCI` (`config.FUNDAMENTAL_SOURCES`).
  - Ánh xạ Simplize: `op1 = P/E`, `op2 = P/B`, `op17 / 100 = ROE`, `op18 / 100 = ROA`, `op34 / 100 = Debt/Equity`.
  - Khi `op1` (P/E) bị `null` (thường gặp trên `ACB`, `VPB`, `CTR`, `KBC`): dùng fallback `P/E = P/B / ROE` khi `P/B > 0` và `ROE > 0`.
- **Tin tức cho Gemini AI Brake:** Khi `GoogleSearch` grounding gặp `429 RESOURCE_EXHAUSTED` ở Free Tier, tự động chuyển sang **Google News RSS** (`fetch_vn_stock_news_rss`), vẫn giữ nguyên quy tắc Fail-Safe cho lệnh `BUY` (`RED_FLAG` khi Gemini lỗi thật).

## 2. Chốt bảo vệ dữ liệu & Đồng bộ Cổ tức/Chia tách

1. **`Split/Source Mismatch Guard` (`src/data_fetcher.py`):**
   - Không bao giờ ghép nối chuỗi giá từ 2 nguồn khác nhau lên cùng 1 mã mà không kiểm tra thang giá (`check_source_scale_mismatch`).
   - Ghi nguồn đang dùng vào `cache_meta` (`price_source:<TICKER>`).
   - Quét bước nhảy bất thường `abs(Close[T] / Close[T-1] - 1) > 0.10` (`detect_price_anomalies`). Nếu phát hiện trộn nguồn/chưa điều chỉnh: xóa cache riêng mã lỗi và tải lại toàn bộ 3+ năm từ **1 nguồn đồng nhất**.
2. **`corporate_actions.py`:**
   - Khi `abs(prev_close_api / last_known_close_db - 1) > 0.015`: tải lại lịch sử điều chỉnh và quy đổi `entry_price *= ratio`, `peak_price *= ratio` trước khi chấm `Catastrophe Stop` để tuyệt đối không cắt lỗ giả.
3. **Độ tươi BCTC (`PIT 45d`):**
   - Chu kỳ tự làm mới toàn rổ 25 mã: mỗi **`30` ngày** (`config.FUNDAMENTALS_REFRESH_DAYS`).
   - Mọi truy vấn BCTC khi chấm điểm/backtest bắt buộc đi qua `db.get_latest_fundamental_pit(ticker, as_of_date)` (`available_date <= as_of_date`).
   - Cảnh báo `STALE_MARKET_DATA` khi giá trễ `>= 5` ngày (`config.STALE_DATA_ALERT_DAYS`).

## 3. Kiến trúc Split-SQLite (TUYỆT ĐỐI bảo vệ `portfolio.db`)

- **`data/portfolio.db`** (~`100 KB`, **commit lên Git**): chứa toàn bộ lịch sử live paper trading (`positions`, `pending_orders`, `trades`, `nav_history`, `lessons_learned`, `param_versions`, `system_events`, `system_state`).
  - **CẤM** reset, ghi đè hay chạy `--mode paper` thử nghiệm lên `data/portfolio.db` cục bộ khi không được yêu cầu rõ ràng.
  - Khi kiểm thử cục bộ hoặc re-render dashboard từ dữ liệu live, chỉ dùng chế độ **read-only** hoặc bản sao trong thư mục tạm (`--mode dry-run`).
- **`data/market_cache.db`** (~`3.6 MB`, **gitignore**, lưu qua `actions/cache@v4`): chứa `price_cache`, `fundamental_cache`, `cache_meta`.
- **`data/fundamentals_seed.json`** (**commit lên Git**): bản sao dự phòng BCTC 25/25 mã giúp tự hydrate `market_cache.db` ngay cả khi GitHub Actions mất cache lạnh.

## 4. Lưu ý môi trường Windows PowerShell 5.1

- Không dùng toán tử `&&` hay `||`; dùng `;` và kiểm tra `$LASTEXITCODE`.
- Khi chạy lệnh Python một dòng ngắn, tránh dấu `\"` phức tạp bên trong `-c`; dùng script tạm trong thư mục scratch nếu cần xử lý nhiều dòng.
- Trước khi push bất kỳ sửa đổi nào: chạy `pytest tests/test_core.py -v` và xác nhận `git status -s` không sửa nhầm `data/portfolio.db`.

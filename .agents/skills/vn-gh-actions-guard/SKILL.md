---
name: vn-gh-actions-guard
description: Security and reliability checklist for vn-paper-trader GitHub Actions workflows (daily_trade.yml, self_improve.yml, ci.yml). Use when editing workflow YAML files, secrets, caching, git rebase-retry loops, requirements.txt, or Telegram failure alerts.
---

# GitHub Actions & CI Security Guard (`vn-gh-actions-guard`)

Danh sách kiểm tra bắt buộc khi tạo hoặc chỉnh sửa `.github/workflows/*.yml` và `requirements.txt` trong `vn-paper-trader`.

## 1. Khóa đồng thời & Chống xung đột `portfolio.db`

- Mọi workflow ghi vào `data/portfolio.db`, `data/strategy_params.json`, hoặc `docs/` bắt buộc dùng chung:
  ```yaml
  concurrency:
    group: vn-paper-trader-state
    cancel-in-progress: false
  ```
- Trước khi `git push`, luôn chỉ `git add data/portfolio.db data/strategy_params.json docs/` (không dùng `git add -A`) và bọc vòng lặp `git pull --rebase --autostash origin main && git push origin main` tối đa 3 lần.
- Luôn gắn `[skip ci]` vào commit message tự động của bot để tránh vòng lặp kích hoạt CI vô tận.

## 2. Cache dữ liệu & Phụ thuộc sạch

- `data/market_cache.db` phải lưu/khôi phục qua `actions/cache@v4` với key có prefix ổn định (`vn-market-cache-v41-...`) và `restore-keys` phù hợp.
- `requirements.txt` chỉ dùng gói từ **PyPI chuẩn** (không phụ thuộc `--extra-index-url` riêng dễ sập trên cloud runner).
- Giữ `ci.yml` chạy `pytest tests/test_core.py` tự động trên mỗi push/PR vào `main` mà không yêu cầu API key hay Telegram secrets.

## 3. Vệ sinh bảo mật Secrets & Telegram Failure Alert

- **CẤM** in giá trị secrets (`GEMINI_API_KEY`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`) ra stdout/stderr hoặc commit `.env` lên Git.
- Biến môi trường `GEMINI_MODEL` phải có giá trị dự phòng rõ ràng:
  ```yaml
  GEMINI_MODEL: ${{ secrets.GEMINI_MODEL || 'gemini-3.1-flash-lite' }}
  ```
- Cả `daily_trade.yml` và `self_improve.yml` bắt buộc giữ bước cuối `if: failure()` gửi `[WORKFLOW FAILED]` kèm `RUN_URL` về Telegram với `-sS -o /dev/null` (không rò URL chứa token vào log) và `|| true` để không che lấp exit code gốc.
- Khi dùng `curl` với dữ liệu động (`WORKFLOW_NAME`, `RUN_URL`), luôn dùng `--data-urlencode` để không lỗi ký tự đặc biệt.

## 4. Hỗ trợ chạy kiểm tra thủ công

- Mọi workflow lịch định kỳ phải bật `workflow_dispatch` (với `inputs` rõ ràng như `review | optimize` trong `self_improve.yml`).
- Lưu ý cron GitHub Actions dùng **giờ UTC** (`VN = UTC + 7`):
  - `15:45` VN T2–T6 → `45 8 * * 1-5`
  - `20:00` VN Chủ nhật → `0 13 * * 0`
  - `09:00` VN ngày 1 hàng tháng → `0 2 1 * *`
- Độ trễ hàng đợi 15–50 phút của GitHub Actions trên lịch cron là bình thường; không coi đó là lỗi nếu vẫn hoàn thành trong ngày.

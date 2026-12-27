# vn-paper-trader (v4.1 FINAL — Q1 Skip-1M Monthly Momentum)

Hệ thống Paper Trading chứng khoán Việt Nam tự động 100%: **Động cơ Xoay vòng Tháng `Q1` (`Skip-1M Momentum` + `Close > SMA200` + `PIT_45D` trên 25 mã đầu ngành HOSE) + Lớp bảo vệ thiên nga đen (`Gemini AI Safety Brake` & `Catastrophe Stop 20%`) + Tự học có kiểm soát (`Walk-Forward`) + Bảng chấm điểm sẵn sàng tiền thật 60 phiên**.

---

## Kiến trúc v4.1 Final (Lõi Q1)

- **Danh mục theo dõi:** 25 cổ phiếu đầu ngành thanh khoản cao sàn HOSE (8 ngành, `Sector Cap <= 2` mã/ngành), vốn giả lập `100,000,000 VND`, không margin.
- **Lịch xoay vòng 2 nhịp (0% margin):** Đánh giá vào phiên đầu tiên của mỗi tháng mới (`session 1`), dùng cửa sổ 3 phiên đầu tháng để lệnh `SELL` khớp sáng `T+1` trả tiền mặt về trước khi lấp suất `BUY` mới (tối đa `4` vị thế, `25%` NAV/mã, vùng đệm `Rank Buffer Top 8`).
- **Tín hiệu chọn lọc chuẩn `PIT_45D`:**
  - Chất lượng tối thiểu (độ trễ BCTC 45 ngày): `GTGD TB 20p >= 30 tỷ`, `ROE >= 10%`, `P/E > 0`, phi tài chính `D/E <= 1.5`, ngân hàng `ROA >= 1.0%`.
  - Xu hướng & động lượng loại nhiễu 1 tháng (`Skip-1M`): `Close[T] > SMA200[T]` và `mom_score = Close[T-21] / Close[T-147] - 1 > 0`.
- **Vi cấu trúc thị trường VN (6 bất biến khóa cứng trong `.agents/skills/vn-quant-guard/SKILL.md`):** Khớp `T+1 Open` + trượt giá `0.30%/chiều`, phí `0.15%` mua / `0.25%` bán+thuế, khóa Trần (`REJECTED_CEILING`), khóa Sàn (`DEFERRED_FLOOR`), chặn Gap Up `>+3.5%`, lô `100` (`1-lot override <= 30% NAV`), chu kỳ `T+2.5`, đồng bộ cổ tức/chia tách và `Split/Source Mismatch Guard`.
- **Phòng thủ thiên nga đen không gây whipsaw:** Không bán tháo tự động theo `VNINDEX` hay `Trailing Stop` ngắn; giữ `Gemini AI Safety Brake` (Fail-Safe chặn mua `RED_FLAG`, quét khẩn danh mục bán khi `risk_score >= 8`), `Catastrophe Stop` rộng `20%`, và cảnh báo thông tin `DRAWDOWN_WARNING` khi Drawdown `>= 20%`.
- **Lưu trữ tách đôi & tự động hóa GitHub Actions:** `data/portfolio.db` (~50 KB, commit Git hằng ngày lưu vị thế, lệnh, NAV, bài học AI) tách biệt với `data/market_cache.db` (đưa vào `.gitignore`, lưu qua `actions/cache` chứa lịch sử giá + BCTC `PIT_45D` tự làm mới mỗi 30 ngày). Tích hợp báo cáo Telegram đầy đủ cho cả `paper`, `review`, `optimize` và CI `pytest` tự động (`.github/workflows/ci.yml`).
- **Tự nâng cấp Tầng 3 với Antigravity (`vn-self-upgrade`):** Hỗ trợ 2 lịch nền cục bộ (Hàng tuần Chủ nhật 20:30 VN kiểm tra sức khỏe/tự vá lỗi API trên nhánh `fix/...`; Hàng tháng ngày 2 lúc 09:30 VN nghiên cứu định lượng dựa trên `research/experiment_ledger.md` và chỉ tạo nhánh `upgrade/...` để người dùng duyệt Merge khi vượt cổng kép 3 năm + OOS Walk-Forward).
- **Tài liệu nghiên cứu định lượng:** Các script kiểm định Ablation 3 năm và nhật ký thí nghiệm được lưu tại `research/`.

---

## Tiến hóa hiệu suất qua các phiên bản (Dữ liệu thật `VCI` + `PIT_45D`)

| Phiên bản | Kiến trúc chiến lược | Backtest 1 năm (`2025-12-22 -> 2026-12-21`, VNI `-7.56%`) | Backtest 3 năm (`2023-12-22 -> 2026-12-21`, VNI `+46.74%`) | Ghi chú chính |
| :--- | :--- | :---: | :---: | :--- |
| **v3.1** | Breakout + Pullback (15 mã) | `-8.95%` (DD `-15.46%`, 16 lệnh) | — | Mốc khởi điểm |
| **v3.2** | + RS Ranking + Market Breadth + Failover | `-8.77%` (DD `-15.29%`, 18 lệnh) | `-0.53%` (DD `-15.62%`, 32 lệnh) | Kill-Switch khóa chết từ `2025-04-04` |
| **v3.3** | Bỏ Pullback + Khóa mua SIDEWAY + Gap `+1.5%` | `-4.78%` (DD `-10.32%`, 8 lệnh) | `-6.99%` (DD `-18.00%`, 24 lệnh) | Cash Drag cao trong chu kỳ tăng |
| **v4.0** | Monthly Dual Momentum (25 mã) + Daily `RISK_OFF` | **`+3.04%`** (PF `1.20`, 21 lệnh) | `-9.05%` (DD `-25.36%`, 63 lệnh) | Xả hàng `RISK_OFF` giữa tháng gây whipsaw 2025 |
| **B0 (Benchmark rổ)** | Buy & Hold đều 25 mã (lô 100) | — | `+11.67%` (DD `-27.06%`, EW `+19.86%`) | Trung vị 25 mã chỉ `+5.77%` |
| **v4.1 Final (Q1)** | **Skip-1M Monthly + `SMA200` + `PIT_45D` + CatStop `20%`** | `-15.42%` (DD `-23.81%`, 13 lệnh) | **`+32.93%`** (PF **`1.72`**, Sharpe **`0.33`**, 29 lệnh) | **Vượt rổ 25 mã `+21.26%`, Payoff `2.82`, phí `8.28M`** |

---

## Hướng dẫn thiết lập 3 bước lên GitHub

1. **Đẩy mã nguồn lên GitHub:** Tạo repository mới và push toàn bộ thư mục `vn-paper-trader` lên nhánh `main`.
2. **Cài GitHub Secrets:** Vào `Settings -> Secrets and variables -> Actions -> New repository secret` và thêm: `GEMINI_API_KEY`, `GEMINI_MODEL` (tùy chọn, mặc định `gemini-3.1-flash-lite`), `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`.
3. **Bật GitHub Pages & Actions:** Vào `Settings -> Pages`, chọn `Deploy from a branch -> main / docs` để xem Dashboard Dark Mode. Vào tab `Actions` để kích hoạt thủ công hoặc chờ lịch tự động (`15:45` T2–T6, `20:00` Chủ nhật, `09:00` ngày 1 hàng tháng).

## Lệnh chạy cục bộ

```bash
pytest tests/test_core.py
python main.py --mode backtest --days 365
python main.py --mode backtest --days 1095
python main.py --mode optimize --dry-run
python main.py --mode dry-run
python main.py --mode review
python main.py --mode paper
```

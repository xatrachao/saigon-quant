# VN Paper Trader — Quantitative Experiment Ledger (Tier-3 Memory)

> **Quy tắc bắt buộc cho Antigravity Tầng 3 (`vn-self-upgrade`):**
> Đọc tệp này TRƯỚC KHI đề xuất bất kỳ thí nghiệm mới nào. Tuyệt đối không lặp lại các giả thuyết đã bị `REJECTED` trừ khi cấu trúc thị trường hoặc nguồn dữ liệu thay đổi căn bản.

## Baseline Champion Hiện Hành
- **Version:** `v4.1 Final (Q1 Skip-1M Monthly Momentum)`
- **Watchlist:** 25 cổ phiếu đầu ngành HOSE (8 ngành, `Sector Cap <= 2`)
- **Params (`v1`):** `rank_buffer=8`, `skip_days=21`, `lookback_days=126`, `catastrophe_stop_pct=0.20`
- **Benchmark 3 năm (`2023-12-22 -> 2026-12-21`, 744 phiên, VNINDEX `+46.74%`, B0 25 mã `+11.67%` / EW `+19.86%`):**
  - Return: **`+32.93%`** | MaxDD: **`-25.97%`** | Return/MaxDD: **`1.268`** | Sharpe (5%): **`0.33`** | PF: **`1.72`** | Trades: `29` | Costs: `8,275,538 VND`
- **Benchmark 1 năm (`2025-12-22 -> 2026-12-21`, 247 phiên, VNINDEX `-7.56%`):**
  - Return: `-15.42%` | MaxDD: `-23.81%` | PF: `0.02` | Trades: `13` | Costs: `2,821,112 VND`
- **Walk-Forward OOS (3 folds, `2025-11-19 -> 2026-12-21`):**
  - Champion OOS Return: `-14.84%` | OOS MaxDD: `21.85%` | OOS PF: `0.01`

---

## Lịch sử Thí nghiệm & Quyết định

| ID | Ngày | Giả thuyết / Biến thể | 3Y Return | 3Y MaxDD | 3Y PF | Trades | Kết luận | Bài học cốt lõi (KHÔNG lặp lại lỗi) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `EXP-001` | 2026-12-22 | **v3.1 / v3.2 Breakout + Pullback (15 mã)** | `-0.53%` | `-15.62%` | `0.96` | 32 | `REJECTED` | Nhánh `Pullback` bắt dao rơi thua 11/12 lệnh (`WR 8.3%`); mua trong `SIDEWAY` thua 0/8 lệnh; `Kill-Switch` khóa vĩnh viễn từ `2025-04-04`. |
| `EXP-002` | 2026-12-22 | **v3.3 Breakout thuần + khóa `SIDEWAY` + Gap `+1.5%`** | `-6.99%` | `-18.00%` | `0.70` | 24 | `REJECTED` | Cash Drag quá nặng khi khóa mua `SIDEWAY` và yêu cầu breakout chặt; bỏ lỡ phần lớn sóng tăng 2024–2025. |
| `EXP-003` | 2026-12-22 | **v4.0 Monthly Dual Momentum (3M/6M) + Daily `RISK_OFF` (`3d` / `-3%` crash) + `Kill-Switch`** | `-9.05%` | `-25.36%` | `0.83` | 63 | `REJECTED` | Thoát `RISK_OFF_3D_EXIT` (23 lệnh, `-4.50M`) & `RISK_OFF_CRASH_EXIT` (19 lệnh, `-7.23M`) tạo 67% vòng quay, bán đúng đáy nhịp rũ chữ V năm 2025 và đội phí lên `13.59M`. (Tuy nhiên 1Y bear market đạt `+3.04%`.) |
| `EXP-004` | 2026-12-22 | **B0 — Buy & Hold đều 25 mã (lô 100)** | `+11.67%` | `-27.06%` | — | 0 | `BENCHMARK` | EW lý thuyết `+19.86%`, trung vị 25 mã chỉ `+5.77%`, chỉ 7/25 mã thắng VNINDEX (`STB +148%`, `TCB +106%`, `FRT +88%`, `MBB +85%`, `MWG +67%`; đáy `PNJ -75%`, `DGC -53%`). |
| `EXP-005` | 2026-12-22 | **B1 — Xoay vòng Tháng thuần (3M/6M, không lọc BCTC, không VNI)** | `-5.29%` | `-34.70%` | `1.09` | 35 | `REJECTED` | Động lượng 3M/6M không loại 1 tháng gần nhất bị nhiễu đảo chiều ngắn hạn trên HOSE; thiếu lọc chất lượng PIT dính nhiều mã gãy cơ bản. |
| `EXP-006` | 2026-12-22 | **B2 — B1 + lọc `VNINDEX > SMA200` ngày đầu tháng** | `-12.60%` | `-31.38%` | `0.78` | 45 | `REJECTED` | Lọc `VNI > SMA200` đầu tháng kéo tụt `-7.31%` do whipsaw bán đáy đầu tháng 2 & 5/2025 trước sóng tăng. |
| `EXP-007` | 2026-12-22 | **B3 — B2 + `Skip-1M` (`Close[T-21]/Close[T-147]-1`) + `Close > SMA200`** | `-5.30%` | `-35.95%` | `0.91` | 38 | `REJECTED` | `Skip-1M` cộng thêm `+7.30%` so với 3M/6M, nhưng vẫn bị kéo âm vì thiếu lọc BCTC `PIT_45D` và bị lọc `VNI > SMA200` cản. |
| `EXP-008` | 2026-12-22 | **B4 — B3 + Lọc BCTC `PIT_45D`** | `+15.93%` | `-23.41%` | `1.42` | 36 | `SUPERSEDED` | Lọc chất lượng `PIT_45D` cộng tới `+21.23%` và cắt sâu MaxDD `-12.54%`, chứng minh chất lượng cơ bản là lõi alpha chính. |
| `EXP-009` | 2026-12-22 | **Q2 — Xoay vòng Quý (`2,5,8,11`) + `Skip-1M` + `PIT_45D` (Top 5)** | `+24.99%` | `-26.86%` | `1.99` | 14 | `DEFERRED` | WR cao nhất (`64.3%`), PF `1.99`, phí thấp nhất (`3.41M`), nhưng Return 3Y & Sharpe (`0.23`) vẫn thấp hơn `Q1` xoay vòng tháng (`+31.15%`, Sharpe `0.31`). |
| `EXP-010` | 2026-12-22 | **Q3 / Q4 — Xoay vòng Quý `Quality+LowVol` & Soft 50% `VNI < SMA200`** | `+20.00%` / `-1.08%` | `-30.33%` / `-32.72%` | `1.72` / `1.05` | 19 / 20 | `REJECTED` | Trọng số `0.5*ROE + LowVol` giữ mã ROE quá khứ cao quá lâu khi giá sập (`PNJ/DGC/FPT`); cắt 50% theo `VNI < SMA200` tháng 2 & 5/2025 phá hủy `-21.08%`. |
| `EXP-011` | 2026-12-22 | **v4.1 Final (Q1 + `Catastrophe Stop 20%` + AI Safety Brake)** | **`+32.93%`** | **`-25.97%`** | **`1.72`** | 29 | **`CHAMPION`** | Bỏ lọc `VNI > SMA200` trả lại `+15.22%`; `Close > SMA200` từng mã tự co tiền mặt khi thị trường yếu; `Catastrophe Stop 20%` (2 lần kích hoạt) tăng thêm `+1.78%` vs Q1 thuần (`+31.15%`). |

---
name: vn-live-reconcile
description: Transition and live reconciliation playbook for vn-paper-trader after reaching 60 sessions (GREEN readiness badge). Use when preparing real-money order tickets, reconciling real fill prices/slippage vs T+1 Open paper fills, scaling capital safely, or reviewing live execution drift.
---

# VN Live Trading Transition & Reconciliation (`vn-live-reconcile`)

Quy trình chuyển tiếp an toàn từ **Paper Trading (`v4.1 Final`)** sang **tiền thật** sau khi đạt chuẩn 60 phiên (`ĐÈN XANH`).

## 1. Điều kiện tiên quyết trước khi giải ngân đồng đầu tiên

- `evaluator.py` hiển thị **`ĐÈN XANH (ĐỦ CHUẨN TIỀN THẬT)`** trên cửa sổ 60 phiên gần nhất (`>= 2` lệnh đóng hoặc `>= 3` kỳ xoay vòng tháng, `MaxDD < 15%`, `0` lỗi toàn vẹn, `0` `DRAWDOWN_WARNING`).
- `pytest tests/test_core.py` pass 100% và không có nhánh `fix/` hay lỗi dữ liệu `STALE_MARKET_DATA` chưa xử lý.
- Xác nhận tiền thật dành cho chiến lược là vốn **nhàn rỗi 100%, KHÔNG dùng margin**.

## 2. Quy chuẩn lập Phiếu lệnh sáng `T+1` (khớp đúng mô hình Paper)

Trước giờ ATO (`09:00` sáng `T+1`), đối chiếu trực tiếp bản tin Telegram `16:30` ngày `T`:
1. **Lô giao dịch:** Làm tròn xuống bội số `100` cổ phiếu (tối đa `4` vị thế đều ~`25%` vốn, `Sector Cap <= 2` mã/ngành).
2. **Giá chặn Gap cực đoan (`Max Gap +3.5%`):**
   - Đặt lệnh giới hạn (LO) mua tối đa không vượt quá `est_price * 1.035` (đúng mốc `Max Gap +3.5%` trên Telegram).
   - Nếu ATO mở cửa vượt `+3.5%` hoặc khóa trần (`REJECTED_CEILING`): **KHÔNG mua đuổi** — bỏ qua lệnh giống hệt bot.
3. **Bán ưu tiên trước, mua sau:** Khớp hết lệnh `SELL` xoay vòng/cắt lỗ (đã đủ `T+2.5`) để tiền về thật, không bao giờ vay margin ứng trước vượt quá sức mua tiền mặt an toàn.
4. **Cắt lỗ thảm họa (`20%`) & `RED_FLAG`:** Giữ kỷ luật thoát lệnh nếu vi phạm mốc `Catastrophe Stop` hoặc tin xấu trọng yếu đã được xác thực.

## 3. Lộ trình tăng vốn từng bậc (Phased Capital Ramp)

- **Giai đoạn 1 (1–2 kỳ xoay vòng đầu tiên / ~30–60 phiên thật):** Giải ngân **`25%` tổng vốn dự kiến** để đo trượt giá thực tế và kiểm tra tâm lý thực thi.
- **Giai đoạn 2 (nếu trượt giá thực tế ổn định & không vi phạm kỷ luật):** Nâng lên **`50%` vốn**.
- **Giai đoạn 3 (sau ít nhất 1 quý ổn định):** Cân nhắc nâng lên **`100%` vốn mục tiêu**.

## 4. Đối soát `Live vs Paper` sau mỗi kỳ khớp lệnh

Ghi lại bảng đối soát gồm: `ticker`, `date`, `side`, `paper_fill_price`, `live_fill_price`, `actual_slippage_pct = (live_fill / open - 1) * 100` (cho BUY; đảo dấu cho SELL), `actual_fee_tax_pct`.

**Ngưỡng cảnh báo dừng/tạm ngưng để hiệu chỉnh:**
- Trượt giá thực tế trung bình vượt **`0.60%/chiều`** (gấp đôi giả định `0.30%` trong backtest) qua `>= 5` lệnh khớp → kiểm tra lại thanh khoản mã hoặc chuyển sang lệnh LO chia nhỏ.
- Chênh lệch lợi nhuận `Live` thua `Paper` quá **`2.0%`** trong 1 quý mà không phải do thuế/phí công ty chứng khoán → rà soát ngay lỗi thao tác hoặc bỏ qua tín hiệu.
- **Rút vốn tạm dừng để đánh giá lại** nếu tài khoản thật sụt giảm `>= 15%` từ đỉnh trong khi không nắm giữ sai luật, hoặc `evaluator.py` bật `ĐÈN ĐỎ`.

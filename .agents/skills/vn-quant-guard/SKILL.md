---
name: vn-quant-guard
description: Bảo vệ 6 bất biến định lượng thị trường chứng khoán Việt Nam cho toàn bộ dự án vn-paper-trader (v4.1 Final — Q1 Skip-1M Monthly Momentum). Bắt buộc tuân thủ trong mọi phiên chỉnh sửa, tái cấu trúc hoặc tối ưu mã nguồn.
---

# Vietnam Quant Invariants Guard (`vn-quant-guard` — v4.1 Final)

Mọi thay đổi mã nguồn trong dự án `vn-paper-trader` bắt buộc tuân thủ tuyệt đối 6 bất biến sau (không có ngoại lệ):

1. **Chống Look-ahead Execution (`T+1 Open` + Trượt giá + Khóa Trần/Sàn + Gap cực đoan):**
   - Tuyệt đối **không bao giờ** khớp lệnh tại giá `Close` ngày `T`.
   - Mọi tín hiệu cuối ngày `T` phải ghi vào `pending_orders` (`created_date = T`) và chỉ khớp sáng ngày `T+1` (`created_date < trade_date`) bằng giá `Open` kèm trượt giá `0.30%` mỗi chiều (`min(Open * 1.003, prev_close * 1.07)` cho MUA; `max(Open * 0.997, prev_close * 0.93)` cho BÁN).
   - Bắt buộc giữ khóa Trần HOSE (`REJECTED_CEILING`), khóa Sàn HOSE (`DEFERRED_FLOOR`), khóa tạm ngừng giao dịch (`Vol == 0`), và chặn nhảy gap quá lớn `Open > prev_close * 1.035` (`REJECTED_GAP_UP`).

2. **Quy tắc vi cấu trúc sàn HOSE & Chi phí thực tế:**
   - Luôn làm tròn khối lượng theo bội số lô `100` cổ phiếu (giữ cơ chế 1 lô tối thiểu `<= 30%` NAV khi đủ tiền mặt), tuyệt đối **không dùng margin** (`cash >= 0`).
   - Giữ nguyên chu kỳ thanh toán `T+2.5`: cổ phiếu khớp sáng `D_fill` chỉ được sinh tín hiệu bán từ cuối phiên `D_fill + 2` trở đi và chỉ được khớp sáng `D_fill + 3` trở đi.
   - Luôn tính đủ phí mua `0.15%`, phí bán `0.15%` + thuế bán `0.10%` = `0.25%`.

3. **Kiểm soát rủi ro danh mục, Dữ liệu sạch & Đồng bộ Cổ tức:**
   - Giữ bộ lọc xu hướng từng cổ phiếu (`Close[T] > SMA200[T]` & `mom_score > 0`), `Sector Cap <= 2` mã/ngành trên rổ 25 cổ phiếu HOSE, và lớp bảo vệ thiên nga đen (`Catastrophe Stop` rộng 20% + Gemini AI Safety Brake).
   - Giữ `Split/Source Mismatch Guard` (chặn dữ liệu lệch thang giá giữa các nguồn khác nhau và bước nhảy `> 10%`) và cơ chế phát hiện/điều chỉnh giá cổ tức/chia tách (`corporate_actions.py`) để tuyệt đối không cắt lỗ giả.

4. **Phanh an toàn Gemini AI Fail-Safe:**
   - Mọi lệnh gọi Gemini API cho ứng viên `BUY` (theo thứ tự `mom_score` giảm dần trong kỳ xoay vòng tháng) phải giữ cơ chế Fail-Safe: thiếu API key, lỗi mạng, hết quota hoặc JSON hỏng -> trả về `RED_FLAG` (hủy lệnh mua để bảo toàn vốn).
   - Lỗi mạng khi quét rủi ro danh mục đang giữ không bao giờ kích hoạt bán tháo; chỉ sinh lệnh bán khẩn khi có `RED_FLAG` thật kèm `risk_score >= 8` (và đã đủ `T+2.5`).

5. **Tự học có kiểm soát (`PARAM_BOUNDS` & Point-in-Time BCTC 45 ngày):**
   - Không bao giờ cho phép tối ưu tham số vượt ra ngoài `PARAM_BOUNDS` v4.1 (`rank_buffer: [6, 10]`, `skip_days: [15, 25]`, `lookback_days: [105, 147]`, `catastrophe_stop_pct: [0.18, 0.25]`).
   - Mọi mô phỏng và Walk-Forward dùng BCTC phải áp dụng độ trễ công bố tối thiểu `45` ngày (`available_date <= trade_date`) và đánh giá theo cửa sổ trượt OOS độc lập.

6. **Cổng kiểm thử bắt buộc:**
   - Mọi chỉnh sửa mã nguồn bắt buộc chạy xanh 100% `pytest tests/test_core.py` trước khi kết thúc.

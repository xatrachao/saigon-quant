---
name: vn-self-upgrade
description: Tier-3 Autonomous Quant Researcher & Self-Healer SOP for vn-paper-trader (v4.1 Final). Supports Weekly Health & Self-Heal checks and Monthly Research & Challenger Branch upgrades under strict vn-quant-guard, quant-backtest-guard, and anti-overfitting gates.
---

# VN Paper Trader — Tier-3 Self-Upgrade & Self-Healing Skill (`vn-self-upgrade`)

Quy trình vận hành chuẩn cho **Antigravity Tầng 3** trên dự án `c:\Financial\vn-paper-trader`.

## Nguyên tắc Bất biến (Cấp 2 — Human-in-the-Loop)

1. **TUYỆT ĐỐI KHÔNG commit hay push trực tiếp lên nhánh `main`:** Mọi bản vá lỗi (`fix/YYYY-MM-DD-<slug>`) hoặc bản nâng cấp chiến lược (`upgrade/YYYY-MM-<slug>`) phải làm trên **nhánh Git riêng**, chạy xanh 100% kiểm thử, push nhánh đó lên `origin` (nếu đã cấu hình remote) rồi chuyển working tree về lại `main` sạch để con người duyệt Merge.
2. **Tuân thủ tuyệt đối 2 lớp kiểm toán:**
   - 6 bất biến sàn HOSE trong `.agents/skills/vn-quant-guard/SKILL.md`.
   - 13 luật chống rò rỉ dữ liệu & chi phí trong skill `quant-backtest-guard`.
   - Khi chẩn đoán lỗi nguồn dữ liệu/DB, sửa workflow GitHub Actions, hoặc chuẩn bị chuyển sang tiền thật sau 60 phiên, tra cứu thêm `.agents/skills/vn-data-ops/SKILL.md`, `.agents/skills/vn-gh-actions-guard/SKILL.md`, và `.agents/skills/vn-live-reconcile/SKILL.md`.
3. **Chống lặp thí nghiệm:** Luôn đọc `research/experiment_ledger.md` TRƯỚC khi đề xuất giả thuyết mới; tuyệt đối không lặp lại các hướng đã `REJECTED` trừ khi dữ liệu hoặc cấu trúc thị trường đổi căn bản.
4. **Giới hạn độ phức tạp:** Không thêm quá **1** tham số động mới; không nới hoặc xóa `PARAM_BOUNDS`, `T+1 Open`, `T+2.5`, phí/thuế/trượt giá, lô `100` hay AI Fail-Safe.

---

## Chế độ A — Nhịp Hàng Tuần: Health & Self-Heal (Chủ nhật 20:30 VN)

1. **Đồng bộ mới nhất (an toàn):**
   - Kiểm tra xem `c:\Financial\vn-paper-trader` đã là Git repo có `origin` chưa (`git status`, `git remote -v`). Nếu có `origin` và working tree sạch, chạy `git pull --rebase --autostash origin main`.
2. **Chạy chẩn đoán tự động:**
   - `python research/tier3_health_check.py --json`
   - `pytest tests/test_core.py -v`
3. **Ghi nhật ký sức khỏe:**
   - Ghi báo cáo ngắn gọn vào `research/health_reports/YYYY-MM-DD.md` (trạng thái `HEALTHY` hoặc danh sách lỗi cụ thể: API hỏng, `SPLIT_SOURCE_MISMATCH`, lỗi toàn vẹn, `pytest` fail, mã mất thanh khoản `< 30 tỷ`, `DRAWDOWN_WARNING >= 20%`, hoặc `evaluator.py` bật `ĐÈN ĐỎ`).
4. **Hành động theo kết quả:**
   - **Nếu `HEALTHY` và `pytest` pass 100%:** Kết thúc sạch, **KHÔNG gửi Telegram** để tránh spam.
   - **Nếu phát hiện lỗi kỹ thuật / API / test fail:**
     - Chẩn đoán nguyên nhân gốc bằng `systematic-debugging`.
     - Nếu có thể vá an toàn mà không thay đổi luật chiến lược: tạo nhánh `fix/YYYY-MM-DD-<slug>`, sửa code + thêm regression test, xác nhận `pytest tests/test_core.py` pass 100%, commit & `git push -u origin <branch>` (nếu có `origin`), rồi `git checkout main`.
     - Gửi cảnh báo khẩn về Telegram qua `python research/notify_tier3.py --message "<tóm tắt lỗi + tên nhánh fix nếu có>"`.
   - **Nếu chỉ có cảnh báo rủi ro (`DRAWDOWN_WARNING >= 20%` hoặc `ĐÈN ĐỎ`):** Ghi rõ trong báo cáo và gửi cảnh báo Telegram (không tự ý sửa luật chiến lược ở nhịp tuần).

---

## Chế độ B — Nhịp Hàng Tháng: Quant Researcher & Challenger Branch (Ngày 2, 09:30 VN)

1. **Đọc bộ nhớ & chuẩn bị nền:**
   - Đọc `research/experiment_ledger.md` và `.agents/skills/vn-quant-guard/SKILL.md`.
   - Nếu đã có Git `origin` và working tree sạch: `git pull --rebase --autostash origin main`.
2. **Đo mốc Champion hiện hành:**
   - Chạy:
     - `python research/tier3_health_check.py`
     - `python main.py --mode backtest --days 365`
     - `python main.py --mode backtest --days 1095`
     - `python main.py --mode optimize --dry-run`
3. **Phân tích điểm yếu thực tế & đề xuất 1–2 giả thuyết có kỷ luật:**
   - Rà soát: danh mục 25 mã (có mã nào tụt thanh khoản `< 30 tỷ` kéo dài / hủy niêm yết không?), độ lệch live paper vs backtest, nguyên nhân lệnh lỗ gần nhất, hoặc lỗi hạ tầng.
   - Chỉ chọn tối đa **1–2 giả thuyết mới** chưa nằm trong danh sách `REJECTED` của `research/experiment_ledger.md`.
   - Viết script kiểm chứng độc lập trong `research/` (KHÔNG sửa `src/` khi đang thăm dò!) dùng đúng quy tắc khớp `T+1 Open`, phí `0.15%/0.25%`, trượt giá `0.30%/chiều`, lô `100`, `T+2.5`, `PIT_45D`, không margin.
4. **Cổng kiểm định kép chống Overfitting (BẮT BUỘC đạt 5/5 mới được mở nhánh code):**
   - **Gate 1 (Guards & Tests):** 0 vi phạm `vn-quant-guard`, 0 vi phạm `quant-backtest-guard`, `pytest tests/test_core.py` pass 100%.
   - **Gate 2 (3-Year Full-Cycle):** `Return / MaxDD` 3 năm vượt Champion tối thiểu **`+10%`** (`chall_calmar_ratio >= champ_calmar_ratio * 1.10`), đồng thời `Profit Factor >= 1.5` và `MaxDD` không xấu hơn Champion quá `2.0` điểm phần trăm.
   - **Gate 3 (Walk-Forward OOS):** Lợi nhuận tổng hợp Multi-Fold OOS Walk-Forward **không kém** Champion (`chall_oos_return >= champ_oos_return`).
   - **Gate 4 (Chi phí):** Tổng chi phí + trượt giá 3 năm `<= 1.5x` Champion.
   - **Gate 5 (Kỷ luật độ phức tạp):** Không thêm quá `1` tham số động mới so với `PARAM_BOUNDS` hiện tại.
5. **Bàn giao kết quả:**
   - **Nếu Challenger ĐẠT 5/5 cổng:**
     - Tạo nhánh mới `upgrade/YYYY-MM-<slug>` từ `main` (nếu đã khởi tạo Git).
     - Triển khai sạch vào `src/` + `tests/test_core.py`, chạy xanh 100% `pytest`, `backtest --days 365`, `backtest --days 1095`, `optimize --dry-run`, `dry-run`.
     - Commit & `git push -u origin upgrade/YYYY-MM-<slug>` (nếu có `origin`), rồi `git checkout main` để giữ `main` sạch cho con người duyệt PR.
   - **Nếu KHÔNG có Challenger nào đạt 5/5 cổng:** Kết luận **`KEEP CHAMPION`**, giữ nguyên `src/` và `main`.
   - Luôn cập nhật dòng thí nghiệm mới vào `research/experiment_ledger.md`, lưu báo cáo chi tiết tại `research/upgrade_reports/YYYY-MM.md`, và **luôn gửi tóm tắt về Telegram** qua `python research/notify_tier3.py --file <file_tóm_tắt>`.

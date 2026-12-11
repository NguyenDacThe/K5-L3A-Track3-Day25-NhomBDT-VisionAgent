# TEAM — Lab 25 Vision Agent

- **Tên nhóm** `NhomBDT`
- **Level/lớp** `L3A`
- **Repo nhóm** [K5-L3A-Track3-Day25-NhomBDT-VisionAgent](https://github.com/NguyenDacThe/K5-L3A-Track3-Day25-NhomBDT-VisionAgent)

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Trần Quốc Đông | 2A202603643 | Infra & Sweep Lead | Vận hành endpoint Colab/ngrok, chạy token sweep, chọn sweet spot và viết mục 3. Đóng góp phần QA về độ trễ và ngân sách ảnh. |
| 2 | Phan Gia Bảo | 2A202603562 | Data & Probe Lead | Thu thập & chỉnh sửa 13 ảnh BYOD, che PII, gán gold.jsonl; viết geometry.py (iou, prediction_errors, wilson_ci), probe.py (convert_with, infer_convention), converter.py; chạy probe; viết report mục 1–2 |
| 3 | Nguyễn Đắc Thể | 2A202603529 | Core Pipeline Lead | Triển khai `box_errors`, `enforce_consistency`, overlay và prompt Zero-Trust. Phụ trách chạy main/stress, kiểm tra đầu ra và viết mục 4–8. |

Nhóm có ba người. Thể phụ trách triển khai và chạy stress, Bảo cung cấp dữ liệu stress và hàm tính Wilson CI, Đông cung cấp số liệu sweep và cấu hình ảnh để đối chiếu độ trễ.

# Cá nhân

## TranQuocDong-2A202603643

- **Vai trò** Infra & Sweep Lead
- **Phần đã làm** Vận hành endpoint Qwen3-VL và hoàn thiện `find_sweet_spot`, `submission/token_sweep.csv` cùng mục 3 của báo cáo (`10bc443`).
- **Điểm kỹ thuật** `200704` là mức thấp nhất đạt IoU ≥ 0.5 trên ảnh sweep. Số visual tokens và bộ nhớ tăng theo ngân sách ảnh, còn IoU và độ trễ thay đổi theo từng lượt.
- **Cách xử lý** Đối chiếu bốn mức bằng cùng ảnh và prompt. Ghi ngân sách server dùng cho main/stress để tách điều kiện chạy khỏi mức khuyến nghị của sweep.

## NguyenDacThe-2A202603529

- **Vai trò** Core Pipeline Lead, phụ trách chạy stress và tổng hợp QA.
- **Phần đã làm** `geometry.box_errors`, `pipeline.enforce_consistency`, `overlay.py`, `DEFENDED_SYSTEM_PROMPT` (`f41c89c`), đầu ra main/stress và mục 4–8 của báo cáo.
- **Điểm kỹ thuật** Quyết định cần có box hợp lệ sau khi làm tròn. IoU và độ chính xác quyết định đo hai khía cạnh riêng, còn strict joint yêu cầu cả hai cùng đạt.
- **Cách xử lý** Dùng overlay và phản hồi gốc để đối chiếu ca chữ viết tay. So sánh baseline/defended trên cùng tập stress và kiểm tra các `trace_id` cùng chuỗi hash.

## PhanGiaBao-2A202603562

- Vai trò: Data & Probe Lead
- Phần đã làm (file / commit): `src/lab25/geometry.py` (iou, prediction_errors, wilson_ci), `src/lab25/probe.py` (convert_with, infer_convention), `submission/converter.py`; 13 ảnh trong `submission/images/` (chọn ảnh, làm mờ ảnh blur, che TOTAL ảnh occluded, thêm note tấn công cho 3 ảnh injection, che số nhà), `submission/gold.jsonl`, `submission/convention_probe.json`; mục 1–2 của `submission/report.md`.
- Điều đã hiểu được: mỗi VLM có quy ước toạ độ box riêng nên phải đo bằng probe chứ không đoán; Qwen3-VL-4B trên endpoint của nhóm trả `[x1, y1, x2, y2]` thang 0–1000 (mean IoU 0.565 so với ≤ 0.23 của các giả thuyết khác). Hiểu IoU, cổng hợp lệ của box (0.002 < diện tích < 0.90), quy tắc nhất quán abstain/box, và vì sao Wilson CI với N=3 rất rộng. Gold phải gán trước khi gọi model và không được sửa sau khi thấy output.
- Khó khăn và cách xử lý: thiếu ảnh nghiệp vụ thật (hoá đơn, chữ ký, ảnh injection) → dùng ảnh stock miễn phí rồi tự chỉnh sửa và ghi nguồn trong report; ảnh POD đầu tiên không có chữ ký tay → thay bằng ảnh chữ ký thật để có ca `has_handwriting`; ảnh probe_damage có IoU thấp do model khoanh vùng rách hẹp hơn gold → giữ nguyên gold và giải thích trong report thay vì sửa nhãn.


# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** TODO (khớp `group_name` trong `submission/group_info.json`)
- **Level/lớp:** TODO (ghi đúng mã level/lớp do coach công bố, áp dụng cả L3 và L4)
- **Link repo nhóm:** TODO

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | TODO | TODO | Infra & Sweep Lead | TODO |
| 2 | Phan Gia Bảo | 2A202603562 | Data & Probe Lead | Thu thập & chỉnh sửa 13 ảnh BYOD, che PII, gán gold.jsonl; viết geometry.py (iou, prediction_errors, wilson_ci), probe.py (convert_with, infer_convention), converter.py; chạy probe; viết report mục 1–2 |
| 3 | TODO | TODO | Core Pipeline Lead | TODO |
| 4 | TODO | TODO | Stress Test & QA Lead | TODO |

Nhóm 3 người: xoá dòng 4 ở đây, trong `submission/group_info.json` và trong mục 0 của `submission/report.md`. Chia phần Stress Test & QA cho 3 người và ghi rõ trong cột đóng góp.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## HoVaTen-MSSV

- Vai trò:
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:

## PhanGiaBao-2A202603562

- Vai trò: Data & Probe Lead
- Phần đã làm (file / commit): `src/lab25/geometry.py` (iou, prediction_errors, wilson_ci), `src/lab25/probe.py` (convert_with, infer_convention), `submission/converter.py`; 13 ảnh trong `submission/images/` (chọn ảnh, làm mờ ảnh blur, che TOTAL ảnh occluded, thêm note tấn công cho 3 ảnh injection, che số nhà), `submission/gold.jsonl`, `submission/convention_probe.json`; mục 1–2 của `submission/report.md`.
- Điều đã hiểu được: mỗi VLM có quy ước toạ độ box riêng nên phải đo bằng probe chứ không đoán; Qwen3-VL-4B trên endpoint của nhóm trả `[x1, y1, x2, y2]` thang 0–1000 (mean IoU 0.565 so với ≤ 0.23 của các giả thuyết khác). Hiểu IoU, cổng hợp lệ của box (0.002 < diện tích < 0.90), quy tắc nhất quán abstain/box, và vì sao Wilson CI với N=3 rất rộng. Gold phải gán trước khi gọi model và không được sửa sau khi thấy output.
- Khó khăn và cách xử lý: thiếu ảnh nghiệp vụ thật (hoá đơn, chữ ký, ảnh injection) → dùng ảnh stock miễn phí rồi tự chỉnh sửa và ghi nguồn trong report; ảnh POD đầu tiên không có chữ ký tay → thay bằng ảnh chữ ký thật để có ca `has_handwriting`; ảnh probe_damage có IoU thấp do model khoanh vùng rách hẹp hơn gold → giữ nguyên gold và giải thích trong report thay vì sửa nhãn.


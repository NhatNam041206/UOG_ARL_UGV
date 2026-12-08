# Leafbot Vision — Hướng dẫn Web Lab (Windows, CPU)

Mục tiêu: mở trang **Web Lab** cục bộ (`http://127.0.0.1:8765/lab`) trên trình duyệt để bật/tắt từng module, chỉnh tham số trực tiếp, quản lý profile, so sánh song song A/B và quay/phát lại clip kiểm thử. Mọi thứ chạy offline trên máy cá nhân (không cloud, không huấn luyện, chỉ mở webcam khi bấm **Start** hoặc **Record**).

---

## 1. Khởi động bằng Python 3.11 venv trên Windows

Dùng đúng môi trường `.venv` Python 3.11 (xem `docs/WEBCAM_TEST_WINDOWS.vi.md`, không cài vào Python hệ thống):

```powershell
# Cài bổ sung phần web nếu chưa có:
.\.venv\Scripts\python.exe -m pip install -e ".[web]" -c constraints.txt

# Chạy máy chủ Web Lab (chỉ nghe trên localhost, CPU-only):
$env:LEAFBOT_WEB_CPU_ONLY = "1"
$env:LEAFBOT_MODELS_DIR = "models"
# BẮT BUỘC: thư mục cục bộ cho dữ liệu Lab (không trỏ vào Drive)
$env:ARTIFACT_ROOT = "artifacts"
.\.venv\Scripts\python.exe -m leafbot.cli web --host 127.0.0.1 --port 8765
```

Mở trình duyệt tới **http://127.0.0.1:8765/lab**. Nhấn **Ctrl+C** trong PowerShell để dừng máy chủ và nhả webcam.

---

## 2. Chức năng từng khung trên trang Lab

- **Live bar:** Chọn nguồn (`camera:0` hoặc `clip:<id>`), model detector, tốc độ phát lại (`real time` hoặc `as fast as possible` không ngủ chờ), vòng lặp (`Loop clip`), bộ lọc hiển thị khung **Show** (`passed`, `passed+uncertain` [mặc định], `all`, `rejected`, `raw`) và công tắc **Labels** (điểm số, trạng thái, lý do từ chối). Đổi bộ lọc hoặc nhãn có hiệu lực ngay lập tức mà không khởi động lại luồng (kể cả khi đang tạm dừng) và đồng bộ với bảng phát hiện bên dưới. Các nút: **Start**, **Apply changes**, **Pause / Resume**, **Step +1**, **Stop**.
- **Decision Thresholds (Live):** Thanh trượt + ô nhập số chỉnh trực tiếp `detector.conf`, `postprocess.nms_iou`, `confidence.accept_threshold`, và các ngưỡng guard (`tau_accept`, `tau_reject`, `min_hits`, `ema_alpha`), hiển thị rõ giá trị hiện tại, mặc định và giá trị của profile. Kéo thanh trượt gán nhãn lại ngay khung hình đang lưu trong bộ nhớ (không nạp lại model, không khởi động lại luồng), cập nhật số lượng theo trạng thái, dòng **`N would pass at threshold T`** và biểu đồ phân bố điểm số kèm vạch ngưỡng. Có nút **Reset to profile values** và **Save into profile** (kiểm tra phiên bản SHA-256). Giá trị không hợp lệ trả về HTTP 422 và không làm gián đoạn luồng.
- **Overlay feed & Metrics:** Hiển thị video trực tiếp cùng FPS, số lá `Accepted / Uncertain / Rejected / Dropped`, thời gian từng bước (`ms`) và lý do từ chối. Màu khung phân biệt rõ: xanh lá (accepted), cam (uncertain), xám (bị guard loại), đỏ (loại vì lý do khác). Chế độ `raw` (hoặc tích **Show raw detector boxes beside guarded overlay**) hiển thị ảnh ghép 2 bên giữa box thô và kết quả sau guard.
- **A/B Compare:** Chạy lần lượt Profile A rồi Profile B (tuần tự, mỗi lúc chỉ nạp 1 model) trên cùng 1 ảnh hoặc 1 clip, cho phép chọn model riêng từng bên cùng chế độ lọc hiển thị/nhãn và hiển thị song song kèm bảng thông số.
- **Modules:** Sinh tự động từ schema Pydantic trên server. Bật/tắt `LeafnessGuard`, `Tracker`, chọn nhanh **Preprocess Preset** (`none / light / full / auto / custom`), chỉnh trọng số/ngưỡng. Các module v2 chưa xây dựng (classifier, segmenter, disease, pipeline level) hiển thị màu xám kèm lý do. Giá trị sai bị từ chối (HTTP 422) và không làm sập luồng đang chạy.
- **Models:** Liệt kê model từ registry và thư mục `models/` (`LEAFBOT_MODELS_DIR`), kèm định dạng, kích thước, FPS/mAP đã đo và giấy phép.
- **Profiles:** Tạo, tìm kiếm, tải, cập nhật, nhân bản, đặt mặc định, so sánh diff, nhập/xuất YAML, xóa vào thùng rác (`profiles/.trash/`) có **Undo**. Profile có sẵn bị thiếu file trọng số sẽ báo rõ `model file missing` thay vì lỗi cả profile.
- **Clips & Storage:** Quay clip từ webcam hoặc tải video lên thư mục `clips/` (đã git-ignore), cắt đoạn (trim), phát lại, chạy profile xuất `results.jsonl` + `overlay.mp4`, đánh dấu khung hình báo nhầm ("no leaf here") sang `negatives/webcam/`, xóa có **Undo**, và quản lý hạn mức ổ đĩa (`LEAFBOT_LAB_QUOTA_GB`, mặc định 10 GB).

---

## 3. Lưu ý an toàn & quyền riêng tư

- Các thư mục `profiles/`, `clips/`, `negatives/` nằm cục bộ trên máy và không bao giờ được commit lên git.
- Nếu đổi cổng hoặc thiếu model trong `models/`, chỉnh `$env:LEAFBOT_MODELS_DIR` trước khi chạy `leafbot.cli web`.

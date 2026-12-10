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

- **Live bar:** Chọn nguồn (`camera:0` hoặc `clip:<id>`), model detector (`(from profile)`, model registry, hoặc model cục bộ trong `models/` — chọn model sẽ áp thẳng detector/trọng số/calibrator tương ứng khi **Start** hoặc **Apply changes**; chọn `(from profile)` để giữ detector riêng của profile như `classical_exg`), tốc độ phát lại (`real time` hoặc `as fast as possible`), vòng lặp (`Loop clip`), bộ lọc hiển thị khung **Box display**, tự động giữ khung **Auto-hold on event**, công tắc **Labels** và công tắc **Masks** (bật/tắt lớp tô mặt nạ + viền lá L3 ngay lập tức kể cả khi đang Hold/Pause). Dòng **Actual detector** (và tiêu đề overlay + file sidecar snapshot) luôn hiển thị đúng detector và tệp trọng số đang chạy thực tế, kèm cảnh báo nếu lệch với dropdown. Khi thư mục `models/` có sẵn model OpenVINO/cục bộ, Lab mặc định dùng cấu hình nhanh `preprocess: none` (guard tắt) thay cho `default.yaml` (`classical_exg` + `auto_gamma`), vẫn giữ `classical_exg` để chọn lại bất cứ lúc nào.
- **Decision Thresholds (Live):** Thanh trượt + ô nhập số chỉnh trực tiếp `detector.conf`, `postprocess.nms_iou`, `confidence.accept_threshold`, và các ngưỡng guard (`tau_accept`, `tau_reject`, `min_hits`, `ema_alpha`), hiển thị rõ giá trị hiện tại, mặc định và giá trị của profile. Kéo thanh trượt gán nhãn lại ngay khung hình đang giữ hoặc lưu trong bộ nhớ (không nạp lại model, không khởi động lại luồng), cập nhật số lượng theo trạng thái, dòng **`N would pass at threshold T`** và biểu đồ phân bố điểm số kèm vạch ngưỡng. Có nút **Reset to profile values** và **Save into profile** (kiểm tra phiên bản SHA-256). Giá trị không hợp lệ trả về HTTP 422 và không làm gián đoạn luồng.
- **Overlay feed, Hold actions & Metrics:** Hiển thị video trực tiếp kèm huy hiệu **`HELD`** khi đang giữ khung, FPS, số lá `Accepted / Uncertain / Rejected / Dropped`, thời gian từng bước (`ms`) và lý do từ chối. Khi đang giữ khung, dùng **Save frame** (PNG/JPG + ảnh vẽ khung tùy chọn + file JSON sidecar), **Mark as no-leaf (negative)** (xuất vào `negatives/webcam/snapshots/` + `manifest.csv`), hoặc **Mark as leaf-missed** (gắn nhãn bỏ sót lá trong sidecar, không trộn vào `negatives/`).
- **Snapshots (Held Frames):** Danh sách, tìm kiếm, xem trước (ảnh gốc / ảnh vẽ khung), đổi tên, tải ảnh hoặc JSON sidecar, bật/tắt nhãn `leaf-missed`, xuất negative và xóa vào thùng rác (`snapshots/.trash/`) có **Undo**, tính chung vào hạn mức lưu trữ Lab.
- **Phân biệt Hold (`H`) và Pause / Step:** **Hold (`H`)** dùng được cho cả webcam trực tiếp lẫn clip/video để đóng băng hiển thị và tinh chỉnh ngưỡng/lưu ảnh mà không khởi động lại camera; **Pause / Step +1** chỉ dùng cho phát lại clip/video để dừng đọc file và nhích từng khung hình. Hai chế độ hoạt động độc lập với nhau.
- **A/B Compare:** Chạy lần lượt Profile A rồi Profile B (tuần tự, mỗi lúc chỉ nạp 1 model) trên cùng 1 ảnh hoặc 1 clip, cho phép chọn model riêng từng bên cùng chế độ lọc hiển thị/nhãn và hiển thị song song kèm bảng thông số.
- **Modules:** Sinh tự động từ schema Pydantic trên server. Chọn **Pipeline Level** (`L1 / L2 / L3 / L4`), cấu hình `Classifier` (`none`, `onnx_species`, `passthrough_coffee` [DEMO]), `Segmenter` (`none`, `onnx_unet_box`, `classical_grabcut`, `sam_box`), `Health` (`none`, `onnx_disease`, `dummy_health`), lịch chạy tầng nặng `Heavy Stage Schedule` (`every_n_frames`, `on_new_track`), bật/tắt `LeafnessGuard` và `Tracker`, chọn nhanh **Preprocess Preset** (`none / light / full / auto / custom`), chỉnh trọng số/ngưỡng. Phần phân đoạn vết bệnh theo pixel (`lesion_severity` L4b) chưa huấn luyện hiển thị màu xám kèm lý do. Giá trị sai hoặc cấu hình thiếu tầng phụ thuộc bị từ chối (HTTP 422) và không làm sập luồng đang chạy.
- **Mô hình ONNX L2–L4 đã huấn luyện (`webcam_openvino_l2` / `_l3` / `_l4`):** Không chép trọng số v2 vào `models/`; chạy `scripts/install_v2_models.py --dest ..\weights_ext\v2_models` và đặt `$env:LEAFBOT_V2_MODELS_DIR = "..\weights_ext\v2_models"`. Tải `webcam_openvino_l2` (`onnx_species` I2, bỏ nhãn `[DEMO]`), `webcam_openvino_l3` (thêm `onnx_unet_box` I3) hoặc `webcam_openvino_l4` (thêm `onnx_disease` I4 đa nhãn 6 lớp). Mức độ nghiêm trọng `severity_grade` theo thang **BRACOL 0–4** (không đổi sang 0–5); khi chưa có mô hình phân đoạn vết bệnh theo pixel, hệ thống báo trung thực `sev=n/a` (`severity_grade: null`).
- **Demo phân đoạn lá L3 (`webcam_openvino_l3_demo` / `webcam_openvino_l3_mobilesam`):** Tải profile **`webcam_openvino_l3_demo`** (mặc định nhanh trên CPU dùng `classical_grabcut`) hoặc **`webcam_openvino_l3_mobilesam`** (dùng `sam_box`), hay đổi **Pipeline Level** sang `L3` trong khung **Modules**. Bộ phân loại demo `passthrough_coffee` gán nhãn `coffee` kèm đánh dấu **`DEMO`** rõ ràng trên overlay và JSONL (`schema: 2`). `classical_grabcut` chạy GrabCut kèm ưu tiên màu lá ExG/HSV hoàn toàn cục bộ không cần tải trọng số. Với `sam_box`, giữ file trọng số `mobile_sam.pt` / `sam2.1_t.pt` **ngoài** thư mục `models/` (không commit lên git), đặt biến `$env:LEAFBOT_SAM_WEIGHTS = "D:\...\mobile_sam.pt"` hoặc đặt tại `weights_ext\sam\mobile_sam.pt` (cùng cấp hoặc trong thư mục repo); hệ thống không bao giờ tự tải trọng số. Tầng nặng chạy theo track mới / mỗi 15 khung hình và lưu cache theo track. Khi để `level: L1`, đầu ra giữ nguyên byte-identical với v1 (`schema: 1`).
- **Models:** Liệt kê model từ registry và thư mục `models/` (`LEAFBOT_MODELS_DIR`), kèm định dạng, kích thước, FPS/mAP đã đo và giấy phép. Các trang cũ (`/live`, `/image`, `/video`, `/compare`, `/models`) cũng tự động liệt kê và chạy được model cục bộ trong `models/`.
- **Profiles:** Tạo, tìm kiếm, tải, cập nhật, nhân bản, đặt mặc định, so sánh diff, nhập/xuất YAML, xóa vào thùng rác (`profiles/.trash/`) có **Undo**. Profile có sẵn bị thiếu file trọng số sẽ báo rõ `model file missing` thay vì lỗi cả profile.
- **Clips & Storage:** Quay clip từ webcam hoặc tải video lên thư mục `clips/` (đã git-ignore), cắt đoạn (trim), phát lại, chạy profile xuất `results.jsonl` + `overlay.mp4`, đánh dấu khung hình báo nhầm ("no leaf here") sang `negatives/webcam/`, xóa có **Undo**, và quản lý hạn mức ổ đĩa (`LEAFBOT_LAB_QUOTA_GB`, mặc định 10 GB).

---

## 3. Lưu ý an toàn & quyền riêng tư

- Các thư mục `profiles/`, `clips/`, `snapshots/`, `negatives/` nằm cục bộ trên máy và không bao giờ được commit lên git.
- Nếu đổi cổng hoặc thiếu model trong `models/`, chỉnh `$env:LEAFBOT_MODELS_DIR` trước khi chạy `leafbot.cli web`.

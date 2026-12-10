# Test trên thiết bị (L1–L4 chạy CPU)

Mục tiêu: sau khi `git pull`, chạy toàn bộ pipeline v2 trên máy khác:
phát hiện lá (YOLO26n 512 OpenVINO INT8) → coffee / other / uncertain (I2) →
mask lá trong bbox (I3 U-Net) → nhãn bệnh (I4 ConvNeXt-Atto).

Bản tiếng Anh (đầy đủ hơn): [README.md](README.md).

## 1. Cài đặt (một lần)

Python 3.11. Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[train,web,dev]" -c constraints.txt
```

Linux: giống vậy nhưng `python3.11 -m venv .venv && . .venv/bin/activate`, bỏ `-c constraints.txt`.
`openvino>=2024.0` đã được khai báo trong extra `[web]` và `[openvino]` của `pyproject.toml`, nên
lệnh trên tự cài OpenVINO.

### Cập nhật sau mỗi lần `git pull`

```powershell
git pull
.\.venv\Scripts\Activate.ps1
pip install -e ".[train,web,dev]" -c constraints.txt
```

Model ở `../weights_ext/v2_models` vẫn giữ nguyên, không cần cài lại trừ khi có zip model mới trên Drive.

## 2. Lấy model đã train (không nằm trong git)

Tải `leafbot_v2_models.zip` (khoảng 75 MB) từ Google Drive, thư mục `leafbot/device_test/`, giải nén
(PowerShell: `Expand-Archive .\leafbot_v2_models.zip -DestinationPath .\v2_unzipped`) ra
`<unzipped>/v2_models/{i2,i3,i4}/model.onnx`, rồi chạy:

```bash
python scripts/install_v2_models.py --src <unzipped>/v2_models
```

Script chép vào `../weights_ext/v2_models` (cạnh thư mục repo) và kiểm SHA-256; pipeline tự tìm thấy.
Cài chỗ khác thì đặt biến `LEAFBOT_V2_MODELS_DIR`. Nếu quên `--src`, script sẽ báo một dòng rõ ràng
hướng dẫn truyền `--src <unzipped>/v2_models`.
SHA-256 của file zip: `4ae116076d02b05b8851941a0017e76e6bd5a6498f03430bcbd49ae5314c1099`.

## 3. Kiểm tra

```bash
python -m pytest -q tests/unit/test_v2_onnx_models.py
```

## 4. Chạy

Webcam, có cửa sổ xem trực tiếp (Ctrl+C để dừng; dùng `python -m leafbot.cli` nếu chưa kích hoạt venv):

```bash
leafbot run -c configs/pipeline/webcam_openvino_l4.yaml --show --out runs/device_cam
```

File video (ví dụ clip tải từ YouTube), ghi `results.jsonl` và `overlay.mp4`:

```bash
leafbot run -c configs/pipeline/webcam_openvino_l4.yaml --source video:<đường/dẫn/clip.mp4> --mode sync --out runs/device_video
```

Thêm `--show` nếu muốn xem trong lúc chạy. Mức thấp hơn: `webcam_openvino_l2.yaml` (chỉ phân loại),
`webcam_openvino_l3.yaml` (+ mask).

### Thanh tiến trình, nhật ký từng bước và kiểm tra lỗi sau khi chạy

Trong lúc `leafbot run` chạy, màn hình sẽ hiện **thanh tiến trình** (số khung hình đã chạy/tổng số khung, phần trăm, FPS, thời gian còn lại ETA và số lá `coffee/unc/other`) cùng các dòng log báo đang nạp model nào, mở nguồn nào và tóm tắt mỗi ~10 giây. Có thể thêm `--no-progress` để tắt thanh tiến trình, `--log-level DEBUG` để xem log chi tiết, hoặc `-q` để chỉ hiện lỗi.

Mỗi lần chạy đều tự ghi `<out>/run.log` (log chi tiết `DEBUG`) và `<out>/run_summary.json` (trạng thái `ok`/`failed`/`interrupted`, tốc độ từng tầng và danh sách lỗi/cảnh báo). Để xem nhanh lần chạy vừa rồi có lỗi gì không:

```powershell
leafbot runs check runs/device_video
leafbot runs list runs
```

Nếu lần chạy gặp lỗi (thiếu file video, thiếu model, không phát hiện lá, FPS thấp dưới 5 FPS...), `leafbot runs check` sẽ chỉ rõ mã lỗi và các dòng lỗi cuối cùng trong `run.log`.

Web Lab (giao diện trình duyệt; upload clip ở **Clips & Storage**, chọn profile `webcam_openvino_l4`):

```powershell
$env:LEAFBOT_WEB_CPU_ONLY = "1"
$env:ARTIFACT_ROOT = "artifacts"
leafbot web --host 127.0.0.1 --port 8765
# mở http://127.0.0.1:8765/lab
```

Xem thêm [docs/WEB_LAB.vi.md](../docs/WEB_LAB.vi.md) và [docs/TROUBLESHOOTING.md](../docs/TROUBLESHOOTING.md).

## 5. Số đo trên laptop dev (chỉ CPU, `bench_l2_l4.json`)

Detector 15.35 ms, I2 3.52 ms, I3 U-Net 66.69 ms, I4 19.41 ms mỗi lần gọi. Với lịch mặc định (tầng nặng
chạy khi có track mới và mỗi 15 khung) L2–L4 đạt 46–62 FPS (`L2 61.5`, `L3 51.1`, `L4 46.4`); khung
chạy đủ 4 tầng mất khoảng 106–112 ms. Thiết bị của bạn sẽ khác, nhớ ghi lại số đo.

## 6. Giới hạn

- **Mức độ bệnh luôn `n/a`** khi chạy thật: thang BRACOL `0–4` cần mask vết bệnh, chưa có model đó.
- **Chỉ đo trong miền dữ liệu train.** Video ngoài vườn chỉ là demo định tính, không phải đo độ chính xác.
- Lá không phải cà phê / không chắc rơi vào `uncertain` hoặc `other` và bỏ qua mask + bệnh: đúng thiết kế.

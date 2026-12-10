# Test trên thiết bị (L1–L4 chạy CPU)

Mục tiêu: sau khi `git pull`, chạy toàn bộ pipeline v2 trên máy khác:
phát hiện lá (YOLO26n 512 OpenVINO INT8, có sẵn trong `models/`) → coffee / other / uncertain (I2) →
mask lá trong bbox (I3 U-Net) → nhãn bệnh (I4 ConvNeXt-Atto).

Bản tiếng Anh (đầy đủ hơn): [README.md](README.md).

## 1. Cài đặt (một lần)

Python 3.11. Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[train,web,dev]" -c constraints.txt
pip install "openvino>=2024.0"
```

Linux: giống vậy nhưng `python3.11 -m venv .venv && . .venv/bin/activate`, bỏ `-c constraints.txt`.
`openvino` cần cho detector nhưng chưa có trong `pyproject.toml`.

## 2. Lấy model đã train (không nằm trong git)

Tải `leafbot_v2_models.zip` (khoảng 75 MB) từ Google Drive, thư mục `leafbot/device_test/`, giải nén
ra `<chỗ-nào-đó>/v2_models/{i2,i3,i4}/model.onnx`, rồi:

```bash
python scripts/install_v2_models.py --src <chỗ-nào-đó>/v2_models
```

Script chép vào `../weights_ext/v2_models` (cạnh thư mục repo) và kiểm SHA-256; pipeline tự tìm thấy.
Cài chỗ khác thì đặt biến `LEAFBOT_V2_MODELS_DIR`.
SHA-256 của file zip: `4ae116076d02b05b8851941a0017e76e6bd5a6498f03430bcbd49ae5314c1099`.

## 3. Kiểm tra

```bash
python -m pytest -q tests/unit/test_v2_onnx_models.py
```

## 4. Chạy

Webcam, có cửa sổ xem trực tiếp (Ctrl+C để dừng):

```bash
leafbot run -c configs/pipeline/webcam_openvino_l4.yaml --show --out runs/device_cam
```

File video (ví dụ clip tải từ YouTube), ghi `results.jsonl` và `overlay.mp4`:

```bash
leafbot run -c configs/pipeline/webcam_openvino_l4.yaml --source video:<đường/dẫn/clip.mp4> --mode sync --out runs/device_video
```

Thêm `--show` nếu muốn xem trong lúc chạy. Mức thấp hơn: `webcam_openvino_l2.yaml` (chỉ phân loại),
`webcam_openvino_l3.yaml` (+ mask).

Web Lab (giao diện trình duyệt; upload clip ở **Clips & Storage**, chọn profile `webcam_openvino_l4`):

```powershell
$env:LEAFBOT_WEB_CPU_ONLY = "1"
$env:ARTIFACT_ROOT = "artifacts"
leafbot web --host 127.0.0.1 --port 8765
# mở http://127.0.0.1:8765/lab
```

## 5. Số đo trên laptop dev (chỉ CPU)

Detector 16.1 ms, I2 3.9 ms, I3 U-Net 64.4 ms, I4 20.5 ms mỗi lần gọi. Với lịch mặc định (tầng nặng
chạy khi có track mới và mỗi 15 khung) L2–L4 trên 45 FPS; khung chạy đủ 4 tầng mất khoảng 110 ms.
Thiết bị của bạn sẽ khác, nhớ ghi lại số đo.

## 6. Giới hạn

- **Mức độ bệnh luôn `n/a`** khi chạy thật: thang 0–4 cần mask vết bệnh, chưa có model đó.
- **Chỉ đo trong miền dữ liệu train.** Video ngoài vườn chỉ là demo định tính, không phải đo độ chính xác.
- Lá không phải cà phê / không chắc rơi vào `uncertain` hoặc `other` và bỏ qua mask + bệnh: đúng thiết kế.

# Test webcam trên máy Windows mới (chỉ CPU)

Mục tiêu: xem trên webcam của bạn, mô hình có nhận ra lá không. Nhánh `wip/i1-fast-webcam` chứa bộ phát hiện I1 (OpenVINO INT8) đã qua duyệt, cùng các tài liệu nghiên cứu và thiết kế. Cần Windows 10/11, webcam và Internet. Không cần GPU.

## 1. Cài hai chương trình (một lần)

1. **Python 3.11** tại https://www.python.org/downloads/ (chọn bản 3.11.x). Ở màn hình đầu, tick **"Add python.exe to PATH"** rồi Install Now. Python 3.12 trở lên có thể không chạy.
2. **Git for Windows** tại https://git-scm.com/download/win (để mặc định). Nếu không muốn cài Git: vào GitHub, chọn nhánh `wip/i1-fast-webcam`, bấm nút xanh Code rồi Download ZIP, giải nén, và bỏ qua bước 2.

Mở cửa sổ PowerShell **mới** và kiểm tra: `py -3.11 --version` phải in ra `Python 3.11.x`.

## 2. Lấy mã nguồn

```powershell
git clone --branch wip/i1-fast-webcam https://github.com/NhatNam041206/UOG_ARL_UGV.git
cd UOG_ARL_UGV
```

## 3. Tạo môi trường và cài (khoảng 2–3 phút, khoảng 1 GB)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e . -c constraints.txt
.\.venv\Scripts\python.exe -m pip install openvino==2026.5.0 onnxruntime matplotlib pycocotools -c constraints.txt
```

Các lệnh bên dưới đều dùng `.\.venv\Scripts\python.exe`, nên không cần "activate" (tránh lỗi PowerShell chặn chạy script). Không cần cài PyTorch.

## 4. Kiểm tra nhanh bằng 6 ảnh mẫu (chưa cần webcam)

```powershell
.\.venv\Scripts\python.exe -m leafbot.cli run -c configs/pipeline/sample_openvino_cpu.yaml -s folder:samples -o out_samples
```

Cuối lệnh phải có dòng `Processed 6 frame(s) ... detector=openvino`. Mở `out_samples\overlay.mp4` để xem khung quanh lá, và `out_samples\results.jsonl` để xem số liệu.

## 5. Webcam

Bản tiêu chuẩn (chưa bật bộ lọc leaf-ness guard):

```powershell
.\.venv\Scripts\python.exe -m leafbot.cli run -c configs/pipeline/webcam_openvino.yaml
```

Bản có bật **LeafnessGuard** (không huấn luyện thêm, giảm khung nhận nhầm ngoài lá trong nhà; khung bị guard loại vẽ màu **xám** `[NON_LEAF_GUARD]`, khung không chắc / chớp nhoáng vẽ màu **cam** `[LOW_LEAFNESS]` / `[UNSTABLE_TRACK]`):

```powershell
.\.venv\Scripts\python.exe -m leafbot.cli run -c configs/pipeline/webcam_openvino_guard.yaml
```

Một cửa sổ hiện ra với hình trực tiếp. Khung xanh là lá được chấp nhận, khung cam là độ tin cậy thấp / không chắc chắn, khung xám là bị bộ lọc leaf-ness loại. Góc trên bên trái ghi FPS và số lá. Vài giây đầu có thể chậm khi camera khởi động (tối đa khoảng 30 giây). Dừng bằng **Ctrl+C** trong cửa sổ PowerShell.

Mẹo: đưa một cành lá thật hoặc ảnh lá trước camera. Khung xuất hiện quanh mặt người hay tường nghĩa là mô hình chưa chắc (mô hình chỉ biết "lá", chưa biết lá cây gì).

## 6. Nếu gặp lỗi

| Vấn đề | Cách làm |
|---|---|
| `ModuleNotFoundError: No module named 'xyz'` | `.\.venv\Scripts\python.exe -m pip install xyz -c constraints.txt`, chạy lại, và báo tôi tên gói |
| Không có cửa sổ, đen, hoặc "cannot open camera" | Trong `configs/pipeline/webcam_openvino.yaml` (hoặc `webcam_openvino_guard.yaml`) đổi `device: 0` thành `1` hoặc `2`. Kiểm tra Settings, Privacy and security, Camera, cho phép ứng dụng desktop. Tắt Teams/Zoom/tab trình duyệt đang dùng camera |
| FPS rất thấp | Tắt chương trình khác. Trong cấu hình đặt `num_threads: 4`. Hoặc thử mô hình FP32: `weights: models/yolo26n_512_ov_fp32/model.xml` và `precision: fp32` |
| OpenVINO lỗi trên CPU của bạn | Dùng bản cũ: `.\.venv\Scripts\python.exe -m leafbot.cli run -c configs/pipeline/webcam_onnx.yaml` (chậm hơn, khoảng 20 FPS) |

## 7. Gửi lại cho tôi

Ảnh chụp cửa sổ (có FPS và số lá), tên CPU của bạn (Settings, System, About), và nguyên văn dòng lỗi nếu có.

## Ghi chú

- Giấy phép: trọng số mô hình theo AGPL-3.0 (dẫn xuất từ Ultralytics YOLO). Dữ liệu là bộ dữ liệu công khai CC BY 4.0.
- Số FPS trong `models/README.md` đo trên laptop khác và chỉ cho riêng bước detect, nên số của bạn sẽ khác.
- Bộ phát hiện I1 đã qua duyệt (08/12/2026). Chưa có kết quả cuối cùng: chỉ đo trên tập val, một seed, tập test vẫn khóa.

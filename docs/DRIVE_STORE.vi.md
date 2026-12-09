# Kho Drive: chuyển dữ liệu, checkpoint và sản phẩm sang Google Drive

`scripts/drive_store.py` chuyển các tệp nặng từ ổ đĩa cục bộ sang một thư mục trên Google Drive,
và tải lại khi cần. Công cụ chỉ dùng thư viện chuẩn của Python, nên chạy giống nhau trên
Windows, trong WSL và trong ô lệnh Colab. Mỗi tệp được kiểm tra bằng sha256 khi ghi vào kho, khi
đọc lại từ kho, và khi giải nén.

Google Drive chậm khi có nhiều tệp nhỏ, nên công cụ đóng gói mỗi mục thành vài phần lớn
(tar, có thể nén gzip) thay vì sao chép từng tệp.

## Thiết lập

1. Cài Google Drive for Desktop và kiểm tra Drive đã được gắn (trên máy này là `H:`, nên thư mục
   Drive là `H:\My Drive\leafbot\`).
2. Chọn thư mục gốc của kho, ví dụ `H:\My Drive\leafbot\store`. Thư mục cha
   (`My Drive\leafbot`) phải tồn tại; công cụ tự tạo thư mục `store`. Nếu thư mục cha không có,
   công cụ dừng với thông báo "store root not found", thường là Drive đang ngoại tuyến.
3. Đặt biến kho một lần, để không phải truyền `--store` mỗi lần:

   ```powershell
   setx LEAFBOT_DRIVE_STORE "H:\My Drive\leafbot\store"
   ```

   Hoặc truyền `--store <đường dẫn>` cho mỗi lệnh. Công cụ không có đường dẫn kho cứng trong mã.

Cần Python 3.11 trở lên. Không cần bước cài đặt: chạy `python scripts/drive_store.py ...`.

## Các lệnh

Mọi lệnh đều nhận `--store <đường dẫn>` (mặc định: biến `LEAFBOT_DRIVE_STORE`).

| Lệnh | Công việc |
|---|---|
| `push <đường dẫn> --name <tên> [--kind dataset\|checkpoint\|artifact]` | Đóng gói tệp hoặc thư mục, sao chép các phần vào kho, đọc lại và kiểm tra, ghi manifest, rồi cập nhật chỉ mục. |
| `pull <tên> [--version latest] --dest <thư mục>` | Tải các phần (kiểm tra từng phần), giải nén an toàn, và kiểm tra từng tệp với manifest. `--dest` phải chưa tồn tại hoặc rỗng. |
| `list` | Liệt kê các mục trong kho, phiên bản mới nhất và tổng dung lượng. |
| `verify <tên> [--version latest]` | Băm lại mọi phần trong kho và so với manifest. |
| `du` | Dung lượng theo từng mục và tổng kho. |
| `prune-local <đường dẫn> --name <tên>` | Xóa bản sao cục bộ, chỉ sau khi `verify` lại và so sánh từng tệp cục bộ với manifest. Xem bên dưới. |

Tùy chọn:

- `--part-size` (mặc định `2GB`, đơn vị nhị phân; cũng chấp nhận `512MB`, `64K`).
- `--gzip`: nén luồng tar bằng gzip. Không dùng cho ảnh, zip và checkpoint vì chúng đã nén.
- `--version <mã>`: mã phiên bản. Mặc định là dấu thời gian UTC. Dùng lại cùng `--version` sau
  khi bị gián đoạn để tiếp tục push: các phần đã có trong kho và đã kiểm tra sẽ được bỏ qua.
- `--work-dir <thư mục>`: thư mục tạm cục bộ cho các phần (mặc định: thư mục tạm của hệ thống).
  Push cần dung lượng trống cục bộ cho các phần của một mục. Pull giữ các phần đã tải trong
  `<work-dir>/drive-store-pull-<tên>-<phiên bản>` nếu lỗi, nên chạy lại sẽ tiếp tục.
- `--dry-run`: với mọi lệnh ghi, chỉ in kế hoạch và không ghi gì.
- `--log-level`: `DEBUG`, `INFO` (mặc định) hoặc `WARNING`. Tiến trình và tốc độ được ghi log.

Ví dụ:

```powershell
python scripts/drive_store.py push data/raw/leaf_v2 --name leaf_v2 --kind dataset --part-size 2GB
python scripts/drive_store.py list
python scripts/drive_store.py verify leaf_v2
python scripts/drive_store.py pull leaf_v2 --dest data/raw/leaf_v2_restored
```

Mã thoát: `0` khi thành công, `1` khi có lỗi (kể cả kiểm tra thất bại), `2` khi dòng lệnh sai.

## Cấu trúc kho

```
<kho>/index.json                              mọi mục, các phiên bản và phiên bản mới nhất
<kho>/items/<tên>/<phiên bản>/part-0000.tar   các phần của một luồng tar
<kho>/items/<tên>/<phiên bản>/manifest.json   danh sách tệp (kích thước, sha256), danh sách phần (kích thước, sha256)
```

Một phiên bản chỉ hoàn chỉnh khi `manifest.json` tồn tại. Manifest được ghi sau khi mọi phần đã
kiểm tra xong, và chỉ mục được cập nhật cuối cùng. Hai tệp này được thay thế nguyên tử (ghi vào
`.tmp` rồi đổi tên), nên một lần push bị gián đoạn không bao giờ hiện như một bản sao hoàn chỉnh.

## Nên chuyển những gì

Chuyển những thứ lớn và không cần dùng hằng ngày:

- dữ liệu thô dưới `data/raw/` (chỉ đọc sau khi push; kiểm tra trước khi xóa cục bộ);
- checkpoint đã huấn luyện và trọng số đã xuất (`models/`, `weights/`);
- thư mục kết quả đã hoàn tất dưới `results/` và các phiên bản lưu trữ dưới `archive/`.

Giữ trên ổ cục bộ: mã nguồn, cấu hình, tập làm việc của giai đoạn hiện tại, và mọi thứ mà ứng dụng
web hoặc pipeline trên laptop nạp mỗi lần khởi động.

## Xóa bản sao cục bộ (`prune-local`)

`prune-local` là lệnh duy nhất xóa thứ gì đó, và nó chỉ xóa tệp cục bộ:

1. Chạy `verify` mới trên phiên bản trong kho. Nếu bản sao bị hỏng hoặc chưa đầy đủ, lệnh dừng.
2. Băm thư mục cục bộ từng tệp và so với manifest. Tệp thiếu, đã đổi, hoặc không có trong manifest
   (thừa) đều làm lệnh dừng.
3. Không có `--yes-delete-local` (hoặc có `--dry-run`), lệnh chỉ in danh sách sẽ bị xóa.

Hãy chạy lệnh không có cờ trước, đọc danh sách, rồi chạy lại với `--yes-delete-local`. Công cụ
không bao giờ xóa gì trong kho; không có lệnh nào xóa khỏi kho.

## Tải về trên máy mới hoặc trong Colab

Máy mới: cài Google Drive for Desktop, đăng nhập, chờ thư mục `leafbot\store` đồng bộ xong, rồi:

```powershell
python scripts/drive_store.py list --store "H:\My Drive\leafbot\store"
python scripts/drive_store.py pull leaf_v2 --dest data/raw/leaf_v2 --store "H:\My Drive\leafbot\store"
```

Colab: gắn Drive, rồi dùng đường dẫn Colab của kho (`/content/drive/MyDrive/leafbot/store`).
Colab chưa nằm trong phạm vi kiểm thử của giai đoạn này; các lệnh giống nhau nhưng chưa được chạy
thử trên Colab.

```python
!python /content/<repo>/scripts/drive_store.py pull leaf_v2 --dest /content/data/leaf_v2 \
    --store /content/drive/MyDrive/leafbot/store
```

Lưu ý `pull` cần dung lượng trống trên đĩa Colab cho các phần và cho các tệp đã giải nén.

## Giới hạn và những việc chưa làm

- Liên kết mềm (symlink) trong thư mục push sẽ bị từ chối (push dừng). Hãy giải quyết hoặc xóa trước.
- Liên kết và tệp thiết bị trong gói lưu trữ bị từ chối khi pull; đường dẫn vượt thư mục đích
  (`..`, đường dẫn tuyệt đối, ký tự ổ đĩa) cũng bị từ chối.
- Công cụ không mã hóa nội dung. Google Drive lưu nội dung như các tệp Drive của bạn.
- Một tệp thay đổi trong lúc đóng gói chỉ được phát hiện nếu kích thước đổi; hãy push lại mục sau khi sửa.
- Tốc độ truyền phụ thuộc Google Drive for Desktop (bộ nhớ đệm cục bộ hoặc đám mây). Tốc độ trong log
  là số đo của lần chạy đó, không phải con số chung.
- Kiểm thử chạy trên kho giả trong thư mục tạm (`tests/unit/test_drive_store.py`). Drive thật chỉ được
  dùng cho lần push/pull thử nghiệm 10 MB được ghi trong báo cáo triển khai.

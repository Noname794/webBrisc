# BRISC MRI Brain Tumor Segmentation — Web Demo

Ứng dụng web Flask phân đoạn khối u não đa lớp trên ảnh MRI bằng mô hình **MiT-B4–U-Net (`V56Cascade`)** tổ hợp 5-fold, hỗ trợ đối chiếu mask chuẩn (**IoU, Dice, Precision, Recall**) và hiển thị bản đồ độ bất định **Entropy**.

## Tính năng chính

- **Phân đoạn 3 loại u não**: U thần kinh đệm (*Glioma*), U màng não (*Meningioma*), U tuyến yên (*Pituitary*).
- **Chế độ xem trực quan**: Ảnh gốc, Lớp phủ (*Overlay*), Mặt nạ (*Mask*), và bản đồ **Entropy** (đo mức độ bất định giữa các lớp).
- **Đối chiếu mask chuẩn**: Tự động khớp mask trong `mau_test_segmentation/masks/` hoặc cho phép tải lên mask thủ công để tính `IoU`, `Dice`, `Precision`, `Recall`.
- **Bộ ảnh kiểm thử đi kèm**: Ảnh mẫu mặc định (`static/mri-mau.jpg`) cùng 18 ảnh & mask trong `mau_test_segmentation/`.
- **Tự động nhận GPU/CPU**: Ưu tiên CUDA nếu có GPU NVIDIA, tự động dự phòng sang CPU khi thiếu VRAM hoặc không có GPU.

## Cấu trúc thư mục

```text
.
├── app.py                      # Ứng dụng web Flask (API /predict, /lookup-mask)
├── inference.py                # Nạp 5-fold ensemble, TTA đa tỉ lệ và tính Entropy
├── model.py                    # Kiến trúc V56Cascade (MiT-B4–U-Net + Asymmetry + HRDetailStem + Refiner)
├── templates/
│   └── index.html              # Giao diện web
├── static/
│   ├── app.js                  # Xử lý tải ảnh, hiển thị kết quả & chuyển chế độ xem
│   ├── style.css               # Giao diện CSS
│   ├── mri-mau.jpg             # Ảnh MRI mẫu mặc định
│   └── mri-mau-mask.png        # Mask chuẩn của ảnh mẫu
├── mau_test_segmentation/
│   ├── images/                 # 18 ảnh MRI mẫu để kiểm thử
│   ├── masks/                  # 18 mask chuẩn tương ứng
│   └── xem_nhanh.jpg           # Ảnh xem nhanh bộ mẫu
├── weights/
│   └── ensemble.json           # Cấu hình 5 fold, trọng số và mã kiểm tra SHA-256
└── requirements.txt            # Danh sách thư viện Python
```

## Cài đặt

Yêu cầu **Python >= 3.11 (64-bit)**.

1. Tạo và kích hoạt môi trường ảo (khuyến nghị):

```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate
```

2. Cài đặt PyTorch (chọn bản CUDA nếu có GPU NVIDIA, ví dụ CUDA 12.4) và các thư viện còn lại:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

*(Nếu chạy bằng CPU, chỉ cần chạy `pip install -r requirements.txt`.)*

## Bổ sung tệp trọng số (Weights)

Do mỗi tệp checkpoint có dung lượng ~248,8 MB (vượt giới hạn 100 MB/tệp của Git thường trên GitHub), các tệp `weights/*.pth` không được đẩy trực tiếp trong mã nguồn.

Trước khi chạy suy luận, hãy đặt đủ **5 tệp checkpoint** sau vào thư mục `weights/` (tên tệp và mã SHA-256 được kiểm tra tự động theo `weights/ensemble.json`):

- `weights/soup5_1795104537792491945.pth` (Fold 1)
- `weights/epoch_018_1795098953318409521.pth` (Fold 2)
- `weights/epoch_010_1795109699464777412.pth` (Fold 3)
- `weights/soup5_1795120014705210540.pth` (Fold 4)
- `weights/soup5_1795151112120313125.pth` (Fold 5)

## Chạy ứng dụng

```bash
python app.py
```

Mở trình duyệt tại địa chỉ `http://127.0.0.1:5000`.

### Biến môi trường tùy chọn

| Biến môi trường | Mặc định | Mô tả |
| --- | --- | --- |
| `PORT` | `5000` | Cổng chạy máy chủ Flask |
| `BRISC_DEVICE` | Tự động (`cuda` nếu có, ngược lại `cpu`) | Ép thiết bị suy luận (`cpu`, `cuda`, `gpu`) |
| `BRISC_MASK_DIR` | *(trống)* | Đường dẫn bổ sung để tự động tìm mask chuẩn theo tên ảnh |

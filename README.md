# BRISC MRI Brain Tumor Segmentation — Web Demo

Ứng dụng web Flask phân đoạn khối u não đa lớp trên ảnh MRI bằng mô hình **MiT-B4–U-Net** tổ hợp 5-fold, hỗ trợ đối chiếu mask chuẩn (**IoU, Dice, Precision, Recall**) và hiển thị bản đồ độ bất định **Entropy**.

## Tính năng chính

- **Phân đoạn u não**: U thần kinh đệm (*Glioma*), U màng não (*Meningioma*), U tuyến yên (*Pituitary*).
- **Chế độ xem trực quan**: Ảnh gốc, Lớp phủ (*Overlay*), Mặt nạ (*Mask*), và bản đồ **Entropy** (đo mức độ bất định giữa các lớp).
- **Đối chiếu mask chuẩn**: Tự động khớp mask trong `mau_test_segmentation/masks/` hoặc cho phép tải lên mask thủ công để tính `IoU`, `Dice`, `Precision`, `Recall`.
- **Bộ ảnh kiểm thử đi kèm**: Ảnh mẫu mặc định (`static/mri-mau.jpg`) cùng 18 ảnh & mask trong `mau_test_segmentation/`.
- **Tự động nhận GPU/CPU**: Ưu tiên CUDA nếu có GPU NVIDIA, tự động dự phòng sang CPU khi thiếu VRAM hoặc không có GPU.

## Cấu trúc thư mục

```text
.
├── app.py                      # Ứng dụng web
├── inference.py                # Nạp 5-fold ensemble, TTA đa tỉ lệ và tính Entropy
├── model.py                    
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

Yêu cầu **Python >= 3.11**.

1. Tạo và kích hoạt môi trường ảo:

```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate
```

2. Cài đặt PyTorch và các thư viện còn lại:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

*(Nếu chạy bằng CPU, chỉ cần chạy `pip install -r requirements.txt`.)*

## Chạy ứng dụng

```bash
python app.py
```

Mở trình duyệt tại địa chỉ `http://127.0.0.1:5000`.

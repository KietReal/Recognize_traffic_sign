# 🚦 Traffic Sign Recognition via Metric Learning (Siamese Network + KNN)

Dự án này áp dụng phương pháp **Metric Learning** để giải quyết bài toán nhận diện 43 loại biển báo giao thông (tương đương với bộ dữ liệu GTSRB). 

Thay vì sử dụng một mạng CNN truyền thống với lớp Softmax ở cuối để phân loại trực tiếp, dự án kết hợp **Siamese Network** để học không gian vector đặc trưng (embedding space) và thuật toán **K-Nearest Neighbors (KNN)** để phân loại.

## ✨ Điểm nổi bật của dự án
* **Kiến trúc mạng tùy chỉnh:** Xây dựng mạng Siamese từ đầu (from scratch) với các khối Conv2D, BatchNorm, và AdaptiveAvgPool2d.
* **Contrastive Loss:** Áp dụng hàm mất mát Contrastive để tối ưu hóa khoảng cách không gian: kéo các ảnh cùng loại biển báo lại gần nhau và đẩy các ảnh khác loại ra xa nhau.
* **Phân loại bằng KNN:** Trích xuất vector đặc trưng (300 chiều) từ mạng Siamese và sử dụng KNN (k=5) để phân loại nhãn cuối cùng.
* **Trực quan hóa mạnh mẽ (Visualization):**
  * Tích hợp **TensorBoard** để theo dõi biểu đồ Loss và Accuracy theo thời gian thực.
  * Sử dụng **PCA (Principal Component Analysis)** để giảm chiều dữ liệu và vẽ biểu đồ phân tán (scatter plot) 2D, giúp quan sát cách mạng nơ-ron phân cụm 43 loại biển báo (mỗi 50 epoch).

## 🛠️ Công nghệ & Thư viện
* **Deep Learning:** PyTorch, Torchvision
* **Machine Learning & Metric:** Scikit-learn (KNN, PCA, F1-score, Confusion Matrix)
* **Xử lý ảnh:** OpenCV (cv2), PIL
* **Trực quan hóa:** Matplotlib, Seaborn, TensorBoard
* **Khác:** Tqdm (Hiển thị thanh tiến trình)

## 📁 Cấu trúc thư mục (Đề xuất)

```text
Recognize_traffic_sign/
│
├── models/
│   ├── __init__.py
│   └── SiameseNetwork_scratch.py  # Định nghĩa kiến trúc mạng CNN trích xuất đặc trưng
│
├── utils/
│   ├── __init__.py
│   ├── ContrastiveLoss.py         # Hàm tính toán khoảng cách (Margin = 1.0)
│   ├── DatasetTrafficSign.py      # DataLoader tạo cặp ảnh (Anchor-Positive / Anchor-Negative)
│   └── Data4Knn.py                # DataLoader cung cấp ảnh đơn và nhãn cho mô hình KNN
│
├── train_script.py                # Pipeline huấn luyện chính (Train Siamese -> Train KNN -> Đánh giá)
└── README.md
"""Boston House Price Prediction – so sánh MLP (PyTorch) với các mô hình hồi quy truyền thống.

Các gói con:
    data           đọc, kiểm tra chất lượng, làm sạch, chia và tiền xử lý dữ liệu
    models         MLP PyTorch (bọc theo API scikit-learn) và các mô hình truyền thống
    training       tinh chỉnh siêu tham số (GridSearchCV) và huấn luyện
    evaluation     độ đo hồi quy, đánh giá trên tập test, kiểm định chéo, độ quan trọng đặc trưng
    visualization  biểu đồ EDA và biểu đồ đánh giá
"""

__version__ = "1.0.0"

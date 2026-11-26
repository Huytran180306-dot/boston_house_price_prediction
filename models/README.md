# Mô hình đã huấn luyện

Thư mục này được tạo nội dung khi chạy `python main.py` và **không đưa lên git** (file Random Forest
khoảng 10 MB; mọi mô hình tái tạo được từ mã nguồn + seed cố định).

| File | Nội dung |
|---|---|
| `mlp.joblib`, `linear_regression.joblib`, `decision_tree.joblib`, `random_forest.joblib` | Pipeline scikit-learn hoàn chỉnh (tiền xử lý + mô hình) – dùng trực tiếp `model.predict(df)` |
| `mlp_checkpoint.pt` | Checkpoint PyTorch của MLP: `state_dict`, siêu tham số, thông số chuẩn hoá target, lịch sử huấn luyện |
| `mlp_preprocessor.joblib` | Bộ tiền xử lý đi kèm checkpoint MLP (đầu vào của mạng phải qua bộ này) |
| `metadata.json` | Danh sách đặc trưng, mô hình tốt nhất, siêu tham số, độ đo, phiên bản thư viện |

Dùng lại mô hình:

```python
import joblib
import pandas as pd

from src.models import TorchMLPRegressor

X_new = pd.read_csv("data/sample/sample_houses.csv").drop(columns="MEDV")

# Pipeline scikit-learn (đã gồm bước tiền xử lý)
model = joblib.load("models/random_forest.joblib")
print(model.predict(X_new))

# Hoặc nạp MLP theo chuẩn PyTorch: checkpoint + bộ tiền xử lý đi kèm
mlp = TorchMLPRegressor.load_checkpoint("models/mlp_checkpoint.pt")
prep = joblib.load("models/mlp_preprocessor.joblib")
print(mlp.predict(prep.transform(X_new)))
```

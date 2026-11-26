# Dữ liệu – Boston Housing

| Thư mục | Nội dung | Đưa lên git? |
|---|---|---|
| `raw/BostonHousing.csv` | Dữ liệu gốc, **không chỉnh sửa** (506 dòng × 14 cột) | Có |
| `processed/` | `train.csv`, `test.csv` sau khi chia (tạo khi chạy `python main.py`) | Không (tái tạo được) |
| `sample/sample_houses.csv` | 5 căn nhà lấy từ tập test (kèm `MEDV` thật) để demo bước dự đoán | Có |

## Nguồn gốc

Bộ dữ liệu do Harrison & Rubinfeld công bố năm 1978 (*Hedonic prices and the demand for clean air*,
Journal of Environmental Economics and Management), gồm thông tin về 506 khu dân cư (census tract)
vùng Boston, Massachusetts, Hoa Kỳ.

## Từ điển dữ liệu

| Cột | Ý nghĩa | Kiểu |
|---|---|---|
| `CRIM` | Tỉ lệ tội phạm bình quân đầu người theo thị trấn | số thực |
| `ZN` | Tỉ lệ đất ở được quy hoạch cho lô > 25.000 ft² | số thực |
| `INDUS` | Tỉ lệ diện tích kinh doanh phi bán lẻ (công nghiệp) | số thực |
| `CHAS` | Giáp sông Charles (1 = có, 0 = không) | nhị phân |
| `NOX` | Nồng độ khí NO (phần mười triệu) | số thực |
| `RM` | Số phòng trung bình mỗi căn nhà | số thực |
| `AGE` | Tỉ lệ nhà có chủ xây trước năm 1940 | số thực |
| `DIS` | Khoảng cách có trọng số tới 5 trung tâm việc làm | số thực |
| `RAD` | Chỉ số khả năng tiếp cận đường cao tốc hướng tâm | số nguyên |
| `TAX` | Thuế tài sản trên mỗi 10.000 USD | số thực |
| `PTRATIO` | Tỉ lệ học sinh / giáo viên | số thực |
| `B` | 1000(Bk − 0.63)², Bk là tỉ lệ cư dân da đen | số thực |
| `LSTAT` | Tỉ lệ (%) dân số thu nhập thấp | số thực |
| **`MEDV`** | **Giá trị trung vị nhà có chủ ở (nghìn USD) – biến mục tiêu** | số thực |

## Lưu ý chất lượng dữ liệu (kết quả `reports/metrics/data_quality.json`)

- Không có giá trị thiếu, không có dòng trùng lặp.
- **16 dòng có `MEDV = 50.0`**: giá trị bị *chặn trên* khi thu thập (giá thật có thể cao hơn 50). Các điểm
  này khiến mọi mô hình bị sai số lớn – được phân tích riêng trong `notebooks/02_modeling.ipynb`.
  Có thể loại chúng bằng `data.remove_censored_target: true` trong `configs/config.yaml`.
- `CRIM` lệch phải rất mạnh (skew ≈ 5.2) → áp dụng `log1p` ở bước tiền xử lý.

## Lưu ý về đạo đức

Cột `B` được xây dựng từ tỉ lệ cư dân da đen dựa trên giả định có tính phân biệt chủng tộc; vì lý do này
scikit-learn đã gỡ hàm `load_boston` từ phiên bản 1.2. Project giữ nguyên 13 đặc trưng để bám sát đề bài và
so sánh được với các nghiên cứu trước, nhưng **không nên dùng dữ liệu/mô hình này cho quyết định thực tế**.
Có thể bỏ cột bằng `data.drop_features: [B]` trong `configs/config.yaml`.

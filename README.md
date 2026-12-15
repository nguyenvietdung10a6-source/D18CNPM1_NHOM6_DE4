# Đề 4: Phát hiện giao dịch gian lận trên ví điện tử (PaySim)

**Học phần:** Phân tích và trực quan hóa dữ liệu (`004759`) — Trường Đại học Điện lực, Khoa Công nghệ thông tin (Học kỳ I, năm học 2026–2027).

## 1. Cấu trúc thư mục nộp bài (`Lop_Nhom_De4.zip`)

```text
Lop_Nhom_De4/
├── 01_BaoCao/
│   ├── BaoCaoChuyenDe_De4_PhatHienGianLanViDienTu.docx
│   └── BaoCaoChuyenDe_De4_PhatHienGianLanViDienTu.pdf
├── 02_MaNguon/
│   ├── fraud_detection_paysim.py        # Pipeline Python chạy trọn gói (EDA -> Luật kết hợp -> Phân lớp -> Đồ thị)
│   ├── fraud_detection_paysim.ipynb     # Jupyter Notebook tương ứng từng khối phân tích
│   ├── app_dashboard.py                 # Giao diện Web Dashboard UI (Khối G) & mô phỏng kiểm soát 3 tầng
│   └── requirements.txt                 # Danh sách thư viện Python cần cài đặt
├── 03_DuLieu/
│   └── data_dictionary.csv              # Từ điển dữ liệu (11 cột gốc PaySim + các đặc trưng mới & đồ thị)
├── 04_SlideBaoVe/
│   ├── SlideBaoVe_De4_PhatHienGianLanViDienTu.pptx
│   └── SlideBaoVe_De4_PhatHienGianLanViDienTu.pdf
├── outputs_paysim/                      # Kết quả thực nghiệm (8 biểu đồ PNG, 10 bảng CSV/JSON, best_model.joblib)
└── README.md
```

## 2. Hướng dẫn tải bộ dữ liệu PaySim

Do tệp dữ liệu gốc PaySim có dung lượng khoảng **493.53 MB** (`6,362,620` giao dịch, `11` cột), tệp CSV không được đóng gói trực tiếp trong file nén. Nhóm vui lòng tải dữ liệu chính thức tại:

- **Kaggle PaySim Dataset:** https://www.kaggle.com/datasets/ealaxi/paysim1/data
- Sau khi giải nén, đặt tệp `PS_20174392719_1491204439457_log.csv` vào thư mục `03_DuLieu/` (hoặc truyền đường dẫn qua tham số `--data`).

## 3. Cài đặt môi trường và thực thi

```bash
# 1. Tạo môi trường ảo (khuyến nghị Python 3.10+)
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

# 2. Cài đặt thư viện
pip install -r 02_MaNguon/requirements.txt

# 3. Chạy toàn bộ pipeline phân tích và xuất biểu đồ + bảng chỉ số
python 02_MaNguon/fraud_detection_paysim.py \
  --data 03_DuLieu/PS_20174392719_1491204439457_log.csv \
  --outdir outputs_paysim
```

Hoặc mở trực tiếp notebook bằng Jupyter:

```bash
jupyter notebook 02_MaNguon/fraud_detection_paysim.ipynb
```

## 4. Khởi chạy Giao diện Dashboard UI (Khối G)

Sau khi có kết quả trong `outputs_paysim/`, chạy giao diện web trực quan hóa 4 tab (EDA & FP-Growth, Tinh chỉnh ngưỡng phân lớp, Đồ thị Money Mule, Mô phỏng chấm điểm 3 tầng):

```bash
python 02_MaNguon/app_dashboard.py --outdir outputs_paysim --port 8501
```

Trình duyệt sẽ mở tại `http://127.0.0.1:8501` (không cần đọc lại tệp CSV 493.53 MB khi thuyết trình).

## 5. Kết quả đầu ra sau khi chạy mã nguồn

Thư mục `outputs_paysim/` sẽ tự động sinh:
1. `eda_summary.json`, `eda_by_type.csv`, `eda_by_hour.csv`, `00_eda_overview.png`: Thống kê mô tả, phân bố theo loại, khung giờ và `log1p(amount)`.
2. `split_and_pca_summary.json`: Thống kê chia tập theo thời gian (`step <= 594`) và phương sai tích lũy PCA.
3. `association_rules.csv`: Các luật kết hợp (`Support`, `Confidence`, `Lift`) khai phá bằng FP-Growth trên nhóm giao dịch rủi ro.
4. `model_comparison.csv`, `threshold_tuning.csv`, `best_model.joblib`: So sánh 4 mô hình phân lớp mất cân bằng, tinh chỉnh 19 ngưỡng và mô hình tối ưu phục vụ suy luận trên Dashboard UI.
5. **6 biểu đồ đánh giá phân lớp (Chương 4):** `01_confusion_matrix.png`, `02_roc_curve.png`, `03_pr_curve.png`, `04_threshold_tradeoff.png`, `05_feature_importance.png`, `06_probability_calibration.png`.
6. `graph_metrics_summary.json`, `top_suspicious_accounts.csv`, `bridge_accounts.csv`, `07_fraud_network_subgraph.png`: Phân tích đồ thị giao dịch có hướng (`Degree`, `Closeness`, `Betweenness Centrality`, `PageRank`, danh sách nút cầu nối, cộng đồng Louvain và chỉ số `Modularity Q`).

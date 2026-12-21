# Đề bài tập

Đề bài tập bốn tầng của sách *Phân tích dữ liệu và triển khai mô hình AI với Python*, một tệp mỗi chương (Chương 2 tới Chương 10, mỗi chương 6 tới 8 bài, tổng 58 bài). Đáp án và hướng dẫn chấm phát hành riêng cho giảng viên, không có trong kho này.

Mã nguồn chạy được và dữ liệu mẫu nằm ở [`du-an-ptdl/`](https://github.com/FITHOUVN/Data-Analysis-and-AI-by-Python/tree/main/du-an-ptdl).

## Đọc đầu đề một bài

```
**Bài 7.1** (★ · ~20 phút · Kiến thức: mục 7.1.4, 7.2.4, 7.3.2 · dạng: trắc nghiệm, đúng hoặc sai, ghép đôi)
```

Số dấu sao trong đầu đề cho biết mức độ của bài: ★ củng cố kiến thức của chương; ★★ vận dụng, phần lớn là viết mã theo các quy trình của chương; ★★★ thực tế và liên ngành, phần lớn làm theo nhóm ba người; ★★★★ thử thách có AI, làm cá nhân, phải nộp nhật ký prompt và phần tự kiểm chứng.

Số phút trong đầu đề là thời gian ước tính để một sinh viên đã đọc chương tự làm xong cả bài, gồm cả viết mã và gỡ lỗi. Bài nhóm ghi thời gian của mỗi người và thời gian của cả nhóm ba người. Con số này dùng để lập kế hoạch học, không phải giới hạn khi nộp bài.

Mục **Kiến thức** cho biết cần đọc mục nào của sách trước khi làm; mục **dạng** cho biết hình thức bài làm.

## Mục tiêu của sách

Bài tập và mã nguồn trong tập này phục vụ các mục tiêu chung của sách. Bảy mục tiêu của sách là:

- Thiết lập được môi trường làm việc Python cho phân tích dữ liệu và tổ chức dự án theo cấu trúc dùng lại được.

- Đọc, khám phá và đánh giá được chất lượng của một tập dữ liệu dạng bảng bằng pandas và biểu đồ.

- Làm sạch, chuyển đổi và chuẩn bị được dữ liệu thành đầu vào hợp lệ cho huấn luyện mô hình.

- Xây dựng, đánh giá và so sánh được mô hình hồi quy và mô hình phân loại bằng scikit-learn, với độ đo phù hợp cho từng bài toán.

- Cải thiện được hiệu năng mô hình bằng lựa chọn đặc trưng, tinh chỉnh siêu tham số, đánh giá chéo và xử lý dữ liệu mất cân bằng.

- Triển khai được mô hình đã huấn luyện thành chương trình dự đoán và API phục vụ ứng dụng khác.

- Nhận biết và xử lý được lỗi thường gặp, thiên lệch dữ liệu và vấn đề đạo đức khi đưa mô hình AI vào sử dụng.

A. Thư viện và môi trường

Toàn bộ mã trong tài liệu này chạy trên Python 3.11.9 với đúng các phiên bản sau. Cú pháp của các thư viện này đổi theo phiên bản, nên dùng phiên bản khác có thể cho kết quả khác.

**Bảng A.1.** Thư viện và phiên bản đã ghim.

| Thư viện           | Phiên bản ghim |
|:-------------------|----------------|
| `pandas`           | 3.0.3          |
| `numpy`            | 2.4.6          |
| `matplotlib`       | 3.11.0         |
| `seaborn`          | 0.13.2         |
| `scikit-learn`     | 1.9.0          |
| `imbalanced-learn` | 0.14.2         |
| `joblib`           | 1.5.3          |
| `pyarrow`          | 25.0.1         |
| `openpyxl`         | 3.1.5          |
| `fastapi`          | 0.138.1        |
| `uvicorn`          | 0.49.0         |
| `pydantic`         | 2.13.4         |
| `httpx`            | 0.28.1         |

Cài đặt bằng một lệnh, đứng trong thư mục của dự án:

    pip install -r requirements.txt

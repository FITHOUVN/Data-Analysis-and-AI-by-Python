# Bài tập – Chương 4

Đề bài tập bốn tầng của chương. Đáp án và hướng dẫn chấm phát hành riêng cho giảng viên, không có trong kho này.

Tài liệu này đi kèm sách *Phân tích dữ liệu và triển khai mô hình AI với Python*. Mã nguồn chạy được và dữ liệu mẫu nằm ở [`du-an-ptdl/`](https://github.com/FITHOUVN/Data-Analysis-and-AI-by-Python/tree/main/du-an-ptdl).

Thang `★` và số phút ở đầu đề mỗi bài giải thích ở [`bai-tap/README.md`](https://github.com/FITHOUVN/Data-Analysis-and-AI-by-Python/blob/main/bai-tap/README.md).

---

Trừ khi đề nêu nguồn khác, mọi bài làm trên `data/processed/du-lieu-sach.csv`, giải bằng năm quy trình của chương; từ tầng hai trở lên nộp mã và kết quả in ra.

### Củng cố

**Bài 4.1** (★ · ~20 phút · Kiến thức: mục 4.1.2, 4.1.3, 4.1.4, 4.2.1, 4.2.2, 4.2.4, 4.3.2, 4.3.3, 4.3.4 · dạng: trắc nghiệm, đúng hoặc sai, ghép đôi)

(a) Chọn một phương án đúng cho mỗi câu.

1)  Một cột chi phí vận chuyển còn vài hóa đơn rất lớn đã quyết định giữ lại. Sau khi đưa về khoảng $`\lbrack 0,1\rbrack`$, phân vị 75% của cột bằng 0.0162. Mô hình sắp dùng là k láng giềng gần nhất và không đòi miền chặn. Theo bước 3 Quy trình 4.1, việc nên làm tiếp là: A. giữ `MinMaxScaler`, vì mọi giá trị đã nằm trong $`\lbrack 0,1\rbrack`$; B. bỏ bước chuẩn hóa, vì cột đã nằm trong $`\lbrack 0,1\rbrack`$; C. thử `RobustScaler`, rồi so hai bộ trên validation set; D. khai `clip=True` cho `MinMaxScaler`.

2)  Một dịch vụ dự đoán nhận từng dòng mới, trong đó có thể có mức phân loại chưa từng thấy. Gọi thẳng `pd.get_dummies` trên dòng mới rồi đưa kết quả vào mô hình là sai, vì hàm này: A. trả cột kiểu `bool`; B. không giữ danh sách mức giữa các lần gọi, nên số cột của dòng mới khác số cột lúc huấn luyện; C. chỉ chạy trên bảng nhỏ; D. không có tham số nào để bỏ bớt một cột.

(b) Mỗi phát biểu đúng hay sai, kèm một câu giải thích có số. (1) Sau khi chuẩn hóa z, một cột lệch mạnh về bên phải trở thành cột có phân bố hình chuông. (2) Rừng ngẫu nhiên và cây quyết định không cần chuẩn hóa thang đo. (3) Khai `stratify=y` làm tỉ lệ lớp thiểu số của tập kiểm thử bằng đúng tỉ lệ của cả bảng. (4) Rò rỉ dữ liệu luôn làm con số đánh giá cao hơn thật.

(c) Ghép mỗi triệu chứng với một nguyên nhân, kèm một phép kiểm phát hiện được nó.

Triệu chứng: (1) tập kiểm thử sau chuẩn hóa có hai ô lớn hơn 1, miền tới 1.1379; (2) tương quan giữa cột mã và biến mục tiêu đổi dấu, từ +0.5428 thành −0.2172; (3) một dòng mới cho tổng theo nhóm cột một nóng bằng 0 thay vì 1; (4) accuracy bằng 1.0000, ma trận nhầm lẫn không có ô sai nào.

Nguyên nhân: A. thư viện tự sắp thứ tự các mức theo bảng chữ cái; B. bộ chuẩn hóa khớp đúng trên tập huấn luyện, hai giá trị lớn nhất lại rơi vào tập kiểm thử; C. một đặc trưng suy ra từ biến mục tiêu; D. `handle_unknown="ignore"` gặp một mức chưa từng thấy.

(d) Phát biểu (4) ở phần (b) và một triệu chứng ở phần (c) cùng nói về rò rỉ dữ liệu. Chỉ ra triệu chứng đó. Số liệu của Bảng 4.5 và triệu chứng vừa chọn thuộc hai dạng rò rỉ khác nhau nêu ở mục 4.3.3. Nêu dạng của từng bên, rồi cho biết theo số đo của chương, dạng nào làm con số đánh giá lệch nhiều hơn.

**Bài 4.2** (★ · ~35 phút · Kiến thức: mục 4.1.2, 4.1.3, 4.1.4, 4.2.2, 4.3.1, 4.3.3, 4.3.4 · dạng: tính toán, đọc bảng tham số, giải thích có căn cứ số)

(a) Cột `so_ngay_cham_giao` của sáu đơn hàng nhận giá trị 0, 2, 3, 5, 8, 42. Trung bình là 10.0000, độ lệch chuẩn trên cả sáu giá trị là 14.5258, ba phân vị 25%, 50%, 75% là 2.2500, 4.0000, 7.2500. (1) Biến đổi cả sáu giá trị bằng ba cách: về khoảng $`\lbrack 0,1\rbrack`$, chuẩn hóa z, và `RobustScaler` (trừ trung vị rồi chia cho khoảng tứ phân vị). (2) Tính phân vị 75% sau mỗi cách. Với cách về khoảng $`\lbrack 0,1\rbrack`$, cho biết dấu hiệu thăm dò ở bước 3 Quy trình 4.1 có xuất hiện hay không. (3) Sau mỗi cách, năm đơn hàng đầu trải trên một đoạn dài bao nhiêu? Nêu đoạn dài nhất và giải thích vì sao đơn hàng 42 ngày không làm đoạn đó co lại.

**Bảng cho Bài 4.2.** Sáu dãy tham số của ba bộ chuẩn hóa, khớp trên tập huấn luyện 2,409 dòng.

| Cột                | (I) | (II) | (III) | (IV)  | (V)  | (VI) |
|:-------------------|-------|--------|---------|---------|--------|--------|
| `so_lan_dang_nhap` | 1.0   | 88.0   | 37.4259 | 15.1902 | 38.000 | 21.0   |
| `nop_tre_tb_gio`   | 0.0   | 644.0  | 15.1895 | 21.2820 | 11.200 | 14.2   |

(b) Bảng trên đo trên lần chia `test_size=0.2`, `random_state=42` của chương. (1) Gán mỗi dãy từ (I) tới (VI) cho một thuộc tính trong `data_min_`, `data_max_`, `mean_`, `scale_` của `StandardScaler`, `center_` và `scale_` của `RobustScaler`. (2) Tính giá trị mà `nop_tre_tb_gio = 644` nhận được sau mỗi phép biến đổi. (3) Chỉ ra một ô cho thấy ba bộ này không khớp trên cả 3,012 dòng, kèm giá trị của ô đó khi khớp sai chỗ, tra ở Mã 4.4 hoặc Mã 4.9.

(c) Sáu cột phân loại làm đặc trưng có số mức như sau: `nganh` 7, `gioi_tinh` 3, `nhom_tuoi` 4, `vua_lam_vua_hoc` 2, `hinh_thuc_hoc` 2, `thiet_bi_chinh` 4. (1) Tính số cột khi mã hóa một nóng cả sáu cột, khi khai thêm `drop="first"`, và khi chỉ riêng `nhom_tuoi` chuyển sang mã hóa thứ tự. (2) Cộng thêm tám cột số để ra tổng số đặc trưng của phương án ở mục 4.4.1, rồi cho biết `drop="first"` làm giảm bao nhiêu phần trăm tổng đó.

(d) Ba sai sót sau đều không sinh thông báo lỗi. (1) Khớp `MinMaxScaler` trên cả bảng rồi mới chia tập. (2) Giữ `diem_cuoi_ky` làm đặc trưng khi dự đoán `ket_qua`. (3) Chọn mô hình bằng chính con số đo trên tập kiểm thử, qua 40 lượt thử. Với mỗi sai sót, xếp nó vào một trong hai dạng rò rỉ ở mục 4.3.3 hoặc nêu rõ nó nằm ngoài hai dạng đó. Nêu một con số của chương đo hậu quả, hoặc ghi rõ chương chưa đo. Nêu một phép kiểm phát hiện được sai sót. Cuối cùng, trong các sai sót đã có số đo, cho biết sai sót nào làm con số đánh giá lệch nhiều hơn.

### Vận dụng

**Bài 4.3** (★★ · ~30 phút · Kiến thức: mục 4.1, 4.3.1, 4.3.2 · dạng: viết mã)

Phần (a) tới (c) đi Quy trình 4.1 tới bước 5 cho tám cột số với k láng giềng gần nhất, nhưng so ba bộ chuẩn hóa thay vì một. (a) Chia `test_size=0.2`, `random_state=42`, khớp lần lượt `MinMaxScaler`, `StandardScaler`, `RobustScaler` chỉ trên tập huấn luyện. Lập bảng bốn cột đo: phân vị 75% của `nop_tre_tb_gio` sau biến đổi; miền giá trị chung của tám cột trên tập huấn luyện; số ô của tập kiểm thử nằm ngoài miền mà chính cột đó có trên tập huấn luyện; hệ số xác định của `KNeighborsRegressor(n_neighbors=10)`. (b) Nêu bộ có phân vị 75% dưới mốc thăm dò 0.05 ở bước 3, và giải thích vì sao bảng ở phần (a) chưa đủ để loại bộ đó. (c) Chỉ ra cột sinh ra hai ô vượt 1 ở phương án min–max, và vì sao không được sửa bằng cách gọi lại `fit_transform` trên tập kiểm thử.

Phần (d) tới (g) chia lại từ đầu thành ba tập, độc lập với lần chia ở phần (a). (d) Đi Quy trình 4.3 chia 3,012 dòng thành 70/15/15 bằng hai lần gọi `train_test_split`: lần thứ nhất tách 15% làm tập kiểm thử, lần thứ hai tách validation set từ phần còn lại. Cả hai lần đều phân tầng theo `ket_qua` và khai `random_state=42`. In cho mỗi tập số dòng, tỉ lệ trên tổng, số dòng và tỉ lệ lớp “Không đạt”. (e) Làm lại lần chia thứ nhất mười lần với `random_state` từ 0 tới 9, một lượt có phân tầng và một lượt không. In độ rộng dao động của tỉ lệ lớp “Không đạt” trong tập kiểm thử. (f) Vì sao bỏ `stratify` ở lần chia thứ hai vẫn có thể làm sai việc chọn mô hình? (g) Chạy phép tự kiểm ở bước 5 Quy trình 4.3 và ghi kết quả. Sau đó cho biết trong ba tập vừa chia, tập nào được dùng để chọn giữa ba bộ chuẩn hóa ở phần (a).

Tự kiểm: phần (a) cho ba phân vị 75% là 0.0307, 0.2166, 0.6056, và miền tập kiểm thử sau min–max tới 1.1379. Phần (d) cho ba tập 2,108, 452, 452 dòng, tỉ lệ lớp “Không đạt” 17.93%, 17.92%, 17.92%. Phần (e) cho dải rộng 5.31 điểm phần trăm khi không phân tầng.

**Bài 4.4** (★★ · ~35 phút · Kiến thức: mục 4.2, 4.3, 4.4 · dạng: viết mã)

Phần (a) tới (c) mã hóa hai cột phân loại, khớp trên cả 3,012 dòng như Mã 4.16 vì chỉ đếm cột và đo tương quan. (a) Đi Quy trình 4.2 cho cột `tinh_thanh` tới bước 5. Ở bước 5, chạy `OneHotEncoder(sparse_output=False, min_frequency=...)` với ba ngưỡng 50, 80, 120, rồi lập bảng gồm ngưỡng, số cột sinh ra và `infrequent_categories_`. Ngưỡng 80 gộp đúng một mức mà số cột không đổi: giải thích vì sao. (b) Dựng cột thứ bậc `muc_bai_tap` từ `diem_tb_bai_tap` bằng `pd.cut`, mốc cắt 5.0; 6.5; 8.0 và bốn nhãn “Yếu”, “Trung bình”, “Khá”, “Tốt”. Giá trị đúng bằng mốc thuộc mức thấp hơn, và ô 0.0 phải rơi vào mức “Yếu”. Mã hóa cột này hai lần theo bước 3 Quy trình 4.2, một lần khai thứ tự bằng tay, một lần để thư viện tự sắp. In tương quan của mỗi cột mã với `diem_cuoi_ky`. (c) Nêu thứ tự thư viện tự sắp và mức bị lệch vị trí nhiều nhất so với thứ tự đúng. Giải thích vì sao tương quan âm ở lần mã hóa thứ hai không có nghĩa là điểm bài tập cao thì điểm cuối kỳ thấp.

Phần (d) tới (g) làm gói dữ liệu cho bài toán phân loại `ket_qua`, tương ứng với gói của bài toán hồi quy ở mục 4.4.1, và ghi vào một thư mục riêng để không đè file của chương. (d) Đi Quy trình 4.4 chọn tập đặc trưng, rồi đi Quy trình 4.3 chia `test_size=0.2`, `random_state=42`, `stratify=y`, trong đó `y` là cột `ket_qua` giữ nguyên hai nhãn chữ. (e) Đi Quy trình 4.5: dựng `ColumnTransformer` gồm `StandardScaler` cho tám cột số và `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` cho sáu cột phân loại, khớp trên tập huấn luyện, rồi ghi bốn file Parquet, một file `.joblib` và bản ghi các bước dạng JSON. (f) Viết hàm kiểm tra kết quả cuối cùng, in ba phép kiểm: bộ nạp lại cho kết quả trùng khít bộ trong bộ nhớ; số đặc trưng sau biến đổi; trị tuyệt đối lớn nhất trong tám trung bình của tập kiểm thử. (g) Đếm số dòng mức `"Khác"` của `gioi_tinh` trong tập huấn luyện. Giải thích vì sao con số này khác 46 ở Mã 4.17, và nêu điều phải báo cáo kèm hệ số của mức này theo khối Ghi nhớ của mục 4.2.3.

(h) Đưa giá trị mới “Xuất sắc” qua bộ mã hóa thứ tự ở phần (b), và đưa một dòng mới có `nganh` là “Y khoa” qua bộ tiền xử lý ở phần (e). Ghi lại điều xảy ra trong từng trường hợp. Khai thứ tự bằng `categories` và khai `handle_unknown` giải quyết hai việc khác nhau nào?

Tự kiểm: ngưỡng 50 không gộp mức nào, ngưỡng 120 gộp 6 mức còn 11 cột. Bốn mức ở phần (b) có 559, 855, 934, 664 dòng; hai hệ số tương quan là +0.5428 và −0.2172. Phần (d) cho 2,409 và 603 dòng. Phần (f) cho 30 đặc trưng và trung bình lớn nhất theo trị tuyệt đối 0.0424. Phần (g) cho 42 dòng. Nếu đổi nhãn thành 0 và 1 trước khi phân tầng, thư viện chia ra hai tập khác nên hai con số 0.0424 và 42 cũng đổi.

### Thực tế và liên ngành

**Bài 4.5** (★★★ · ~70 phút mỗi người, 210 phút cho cả nhóm ba người · Kiến thức: toàn chương · dạng: làm nhóm ba người, có trình bày, Kế toán, Du lịch và Công nghệ sinh học)

Ba tình huống dưới đây chia cho ba thành viên, mỗi người một tình huống. Cả nhóm nộp chung mã nguồn chạy lại được, một báo cáo và một bài trình bày 7 phút. Trong buổi trình bày, mỗi người nói phần của mình và trả lời một câu hỏi về phần của người khác.

Tình huống 1 – kế toán.

(a) Đi Quy trình 4.4 cho bài toán hồi quy `diem_cuoi_ky` trên cả 19 cột. Bước 1 in tỉ lệ giá trị khác nhau của từng cột. Bước 3 lập bảng chéo giữa `ket_qua` và phép so `diem_cuoi_ky >= 4.0`. Bước 4 khớp `LinearRegression` sau bộ tiền xử lý của mục 4.4.1, chia `test_size=0.2`, `random_state=42`, rồi đo hệ số xác định trên cả hai tập ở ba phương án đặc trưng: 14 cột của chương, 14 cột thêm `ket_qua`, 14 cột thêm `ma_sv`. (b) Cột `ket_qua` chỉ mang hai mức, nhưng thêm nó vào làm hệ số xác định trên tập kiểm thử tăng 0.0600. Giải thích mức tăng bằng quan hệ giữa hai cột, và cho biết vì sao đó là dấu hiệu lỗi.

(c) Một công ty giao bảng 42,000 chứng từ kế toán, mục tiêu dự đoán `tong_tien_sau_thue`. Các cột gồm: `ma_chung_tu` 42,000 mức; `ma_khach_hang` 5,800 mức; `tong_tien_truoc_thue` từ 0 tới 3.2 tỉ đồng; `thue_suat` nhận 0, 0.05 hoặc 0.08; `so_dong_hang` từ 1 tới 240; `da_thanh_toan` chỉ được ghi sau khi chứng từ đã tất toán. Đi Quy trình 4.4 cho bảng này, mỗi cột bị bỏ kèm một dòng lý do, có con số khi đề cho. Đi bước 1 tới bước 3 Quy trình 4.1 cho hai cột `tong_tien_truoc_thue` và `so_dong_hang`. Kiểm xem các cột giữ lại có xác định trực tiếp mục tiêu hay không, rồi cho biết bài toán này còn cần học máy hay không.

(d) Trưởng phòng kế toán đề nghị thêm cột `so_tien_da_thu`, vì trên các chứng từ đã tất toán cột này có tương quan 1.00 với mục tiêu. Viết ba câu trả lời, mỗi câu một luận điểm, trong đó có một câu dùng số liệu của phần (a).

Tình huống 2 – du lịch.

(a) Mục 4.2.3 bỏ cột `tinh_thanh` 16 mức. Thử cách gộp theo nghĩa nghiệp vụ: dùng bảng tra `data/raw/tinh-thanh.csv` đổi tỉnh thành sang cột `vung`, mức không có trong bảng tra đặt tên `"Không rõ"`. In số mức và số dòng mỗi vùng. Đo hệ số xác định của hồi quy tuyến tính trên cùng lần chia của Mã 4.15 ở ba phương án: không có cột nơi học, có `tinh_thanh`, có `vung`. Kết luận một câu, đúng phạm vi của một lần chia. (b) Nêu một điều mà cách gộp theo nghĩa làm được và `min_frequency` ở Mã 4.16 không làm được.

(c) Một công ty du lịch giao bảng 56,000 lượt đặt tour, mục tiêu dự đoán khách có hủy tour hay không. Bốn cột phân loại gồm: `diem_den` 180 mức, trong đó 96 mức có dưới 50 lượt; `hang_khach_san` năm mức từ 1 tới 5 sao; `kenh_dat` 6 mức; `quoc_tich` 71 mức. Mỗi tháng công ty mở thêm 3 tới 5 điểm đến mới. Với từng cột, đi Quy trình 4.2 và nêu loại biến, cách mã hóa, giá trị `handle_unknown`, số cột sinh ra; rồi tính tổng số cột phân loại. (d) Hệ thống trả dự đoán cho một điểm đến mới mở. Nêu dấu hiệu quan sát được trên dòng dữ liệu sau biến đổi, và một phép kiểm đặt trước lời gọi `transform`.

Tình huống 3 – công nghệ sinh học.

(a) Mã 4.25 đo được 6 trong 12 mã sinh viên còn trùng bị chia sang hai tập với `random_state=42`. Đo lại với sáu giá trị khởi tạo từ 0 tới 5, rồi với `GroupShuffleSplit(test_size=0.2, random_state=42)` dùng `groups=d["ma_sv"]`. Lập bảng kết quả và cho biết con số 6 có phải đặc tính của tập dữ liệu hay không.

(b) Một phòng xét nghiệm giao 18,600 bản ghi sinh hóa của 4,200 bệnh nhân, mục tiêu là phân loại nguy cơ. Có 1,200 bệnh nhân đo 1 lần, 1,800 bệnh nhân đo 3 lần và 1,200 bệnh nhân đo 10 lần. Mỗi bản ghi được đưa vào tập kiểm thử với xác suất 0.2, độc lập với các bản ghi khác. Tính kỳ vọng số bệnh nhân có bản ghi ở cả hai tập, theo từng nhóm rồi cộng lại. Gợi ý: bệnh nhân có $`k`$ bản ghi chỉ nằm trọn trong một tập khi cả $`k`$ bản ghi cùng vào tập huấn luyện hoặc cùng vào tập kiểm thử. Nêu cách chia đúng và một phép tự kiểm sau khi chia.

(c) Ba chỉ số sinh hóa có miền 0.2 tới 8.0; 30 tới 420; và 0.001 tới 0.049. Mô hình dự kiến là k láng giềng gần nhất. Đi bước 1 và bước 3 Quy trình 4.1: nêu tỉ số độ rộng miền, bộ chuẩn hóa chọn, và chi phí khi đưa bộ chuẩn hóa vào quy trình xét nghiệm hằng ngày.

Bài trình bày của cả nhóm trả lời hai câu hỏi. (1) Báo cáo ở tình huống 3 ghi độ chính xác 96% trên tập kiểm thử chia theo dòng. Con số đó đáng tin ở mức nào? (2) Tình huống 1 cũng có một con số trên tập kiểm thử cao hơn mức đáng tin. Chỉ ra con số đó và nêu cơ chế chung của hai trường hợp. Vì sao phép so ba phương án ở tình huống 2 không mắc cơ chế này?

Tự kiểm: tình huống 1 cho hệ số xác định trên tập kiểm thử 0.7589 khi dùng 14 cột của chương. Tình huống 2 cho 8 vùng, cộng lại đúng 3,012 dòng. Tình huống 3 cho 1, 3, 7, 1, 8 và 4 mã bị chia hai tập, và nhóm đo 10 lần góp khoảng 1,071 bệnh nhân.

### Thử thách có AI

**Bài 4.6** (★★★★ · ~90 phút · Kiến thức: toàn chương · dạng: phát hiện lỗi trong mã do AI sinh và đặt lại đề bài cho AI)

**Bài toán.** Một trợ lý AI được yêu cầu “chuẩn bị dữ liệu và đo nhanh xem có dự đoán được `ket_qua` hay không”. Mã dưới đây là kết quả, chạy trên bảng đã nạp vào biến `d`. Mã chạy hết, không dừng, không in cảnh báo, và in ra `accuracy = 1.0` cùng một ma trận nhầm lẫn không có ô sai nào. Người viết kết luận rằng bài toán đã giải xong.

    COT_PL = ["nganh", "gioi_tinh", "nhom_tuoi", "vua_lam_vua_hoc",
              "hinh_thuc_hoc", "thiet_bi_chinh"]
    X = pd.concat([d[COT_SO + ["diem_cuoi_ky"]],
                   pd.get_dummies(d[COT_PL])], axis=1)
    y = (d["ket_qua"] == "Không đạt").astype("int64")
    X = StandardScaler().fit_transform(X)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2)
    cay = DecisionTreeClassifier(max_depth=3).fit(X_tr, y_tr)
    print("accuracy =", accuracy_score(y_te, cay.predict(X_te)))
    print(confusion_matrix(y_te, cay.predict(X_te)))

**Nhiệm vụ với AI.** Hai vòng. Vòng một: đưa đoạn mã trên cho một công cụ AI tạo sinh, yêu cầu nó liệt kê mọi lỗi phương pháp, không chỉ lỗi cú pháp. Vòng hai: chỉ đưa mô tả tập dữ liệu, tên biến mục tiêu và các điều kiện kiểm tra kết quả cuối cùng do sinh viên tự viết, rồi yêu cầu nó sinh lại chương trình từ đầu.

**Nhật ký prompt.** Nộp toàn văn các prompt của cả hai vòng, tên và phiên bản công cụ, ngày dùng, trích đoạn phản hồi ứng với từng lỗi. Chỉ dán tên cột, kiểu cột và số mức, không dán dữ liệu thật.

**Kiểm chứng.** Tìm **bốn** lỗi, cả bốn thuộc loại chạy không báo lỗi mà kết quả sai. Mỗi lỗi nộp: dòng mã sai, một phép kiểm phát hiện được nó, số đo trước và sau khi sửa, bản sửa theo quy trình của chương. Riêng với `accuracy = 1.0`, nộp thêm bằng chứng cho biết cây đã học quy tắc nào: in đặc trưng ở nút gốc và ngưỡng của nó, đổi ngưỡng về thang đo gốc, rồi đối chiếu định nghĩa cột `ket_qua`. So với danh sách của vòng một: lỗi nào trợ lý AI tìm được, bỏ sót, báo oan. Hai bẫy phiên bản phải kiểm riêng ở vòng hai: tham số bật mảng thường của `OneHotEncoder`, và kiểu dữ liệu `pd.get_dummies` trả về.

**Phản tư** (100 tới 200 từ). Trợ lý AI giúp được gì và không giúp được gì khi chuẩn bị dữ liệu; vì sao một con số đánh giá cao là lý do để soát mã thay vì lý do kết thúc công việc; rủi ro khi một mô hình dự đoán nguy cơ không đạt được coi là đạt yêu cầu nhờ một con số sai, xét từ phía sinh viên bị đánh giá.

**Rubric.** Bốn tiêu chí, mỗi tiêu chí 25%, theo thang năm mức của trường: Đúng đắn kỹ thuật; Chất lượng kiểm chứng phần trợ lý AI tạo ra; Vận dụng kiến thức của chương; Phản tư và đạo đức. Bảng chi tiết ở tài liệu hướng dẫn chấm đi kèm sách.

# Bài tập – Chương 5

Đề bài tập bốn tầng của chương. Đáp án và hướng dẫn chấm phát hành riêng cho giảng viên, không có trong kho này.

Tài liệu này đi kèm sách *Phân tích dữ liệu và triển khai mô hình AI với Python*. Mã nguồn chạy được và dữ liệu mẫu nằm ở [`du-an-ptdl/`](https://github.com/FITHOUVN/Data-Analysis-and-AI-by-Python/tree/main/du-an-ptdl).

Thang `★` và số phút ở đầu đề mỗi bài giải thích ở [`bai-tap/README.md`](https://github.com/FITHOUVN/Data-Analysis-and-AI-by-Python/blob/main/bai-tap/README.md).

---

Trừ khi đề nêu nguồn khác, mọi bài làm trên gói dữ liệu Chương 4 bàn giao và giải bằng tám quy trình của chương; từ tầng hai trở lên nộp mã nguồn và kết quả in ra. Mọi so sánh dạng “có đổi hay không” phải in đủ **ba con số**: số dự đoán đổi giá trị trên tổng, lệch lớn nhất, lệch của độ đo tổng hợp.

### Củng cố

**Bài 5.1** (★ · ~20 phút · Kiến thức: mục 5.1.3, 5.2.3, 5.2.4, 5.3.1, 5.3.3, 5.3.4, 5.4.1, 5.4.3 · dạng: trắc nghiệm, đúng hoặc sai, ghép đôi)

(a) Chọn một phương án đúng cho mỗi câu.

1)  Một cây hồi quy cho R² bằng 1.0000 trên tập huấn luyện và 0.5910 trên tập kiểm thử. Kết luận hợp lý nhất: A. mô hình đủ tốt để dùng vì khớp hoàn hảo dữ liệu đã có; B. mô hình học thuộc tập huấn luyện, phải chặn độ phức tạp trước khi đọc tiếp; C. có một đặc trưng suy ra từ biến mục tiêu; D. chưa khóa giá trị khởi tạo ngẫu nhiên.

2)  Dòng `rmse = mean_squared_error(y_te, d, squared=False)` dừng với `TypeError`. Dòng viết lại đúng theo phiên bản thư viện mà chương khai báo: A. `mean_squared_error(y_te, d, squared=True)`; B. `root_mean_squared_error(y_te, d)`; C. `mean_absolute_error(y_te, d) ** 0.5`; D. `r2_score(y_te, d) ** 0.5`.

3)  Cần một con số nói được thành câu cho giảng viên không làm kỹ thuật, thang điểm 0 tới 10, khi dữ liệu còn vài ca ngoại lai chưa xử lý. Theo Bảng 5.6, độ đo nên chọn: A. R²; B. MSE; C. MAE; D. RMSE.

(b) Cho biết mỗi phát biểu đúng hay sai, kèm một câu giải thích có số. (1) R² bằng −0.05 trên tập kiểm thử chứng tỏ chương trình có lỗi. (2) Thêm một dòng mang giá trị đánh dấu vào tập huấn luyện chỉ làm R² trên tập kiểm thử lệch 0.0058, nên mô hình trước và sau khi thêm coi như giống nhau. (3) Cây hồi quy không bao giờ cho dự đoán nằm ngoài miền giá trị của biến mục tiêu trên tập huấn luyện. (4) Tăng siêu tham số `min_samples_leaf` luôn làm R² trên tập kiểm thử tăng.

(c) Ghép mỗi dấu hiệu với một nguyên nhân, kèm một phép kiểm phát hiện được nó.

Dấu hiệu: (1) R² huấn luyện 1.0000 và R² kiểm thử 0.5910; (2) R² huấn luyện 0.4687 và R² kiểm thử 0.4385; (3) R² của mốc trung bình bằng −0.0019 chứ không đúng bằng 0; (4) bỏ bước chuẩn hóa khỏi `Pipeline` làm bảng hệ số đổi hoàn toàn mà R² không đổi chút nào.

Nguyên nhân: A. mốc học trung bình trên tập huấn luyện, còn R² tính theo trung bình của tập đang đo; B. phép chuẩn hóa chỉ dịch và co giãn trục số nên không đổi dự đoán của hồi quy tuyến tính, chỉ đổi đơn vị của hệ số; C. các dòng huấn luyện trong mỗi lá có cùng giá trị mục tiêu nên dự đoán của lá bằng đúng giá trị thật của từng dòng; D. họ mô hình quá hẹp so với quy luật có trong dữ liệu.

(d) Câu (1) ở phần (a) và dấu hiệu (1) ở phần (c) dùng cùng một cặp số. Nêu cặp số đó. Một báo cáo chỉ in con số thứ nhất, một báo cáo khác chỉ in con số thứ hai: người đọc mỗi báo cáo thiếu thông tin gì và dễ kết luận sai thế nào?

**Bài 5.2** (★ · ~40 phút · Kiến thức: mục 5.2.2, 5.2.3, 5.3.1, 5.3.2, 5.4.1, 5.4.2 · dạng: tính toán, đọc bảng hệ số, đọc cây đã in ra)

(a) Tám sinh viên có số bài tập đã nộp 1 · 2 · 3 · 5 · 6 · 7 · 9 · 10 và điểm cuối kỳ tương ứng 2 · 2 · 4 · 5 · 6 · 8 · 8 · 9. (1) Tính độ không thuần khiết của nút gốc. (2) Tính độ lợi thông tin của ba điểm phân chia `so_bai_tap_nop <= 3`, `<= 5` và `<= 7`, rồi cho biết trong ba điểm này thuật toán chọn điểm nào. (3) Nêu giá trị hai lá của cây một tầng. Nêu phép tự kiểm cho ba con số độ lợi vừa tính, và cho biết phép đó có bắt được mọi lỗi tính hay không.

(b) Sáu sinh viên có điểm cuối kỳ thực tế 1.0 · 2.0 · 3.5 · 4.0 · 6.0 · 8.5 và được một mô hình đoán 2.2 · 2.0 · 3.0 · 5.5 · 5.8 · 7.0. (1) Lập dãy phần dư, rồi tính MAE, MSE, RMSE và tỉ số RMSE trên MAE. (2) Tính $`SSE`$, $`SST`$ và R² theo Định nghĩa 5.7. (3) Kiểm lại RMSE bằng bước 4 Quy trình 5.6, và cho biết phép tự kiểm ở bước 4 Quy trình 5.2 có được thỏa hay không.

(c) Một cửa hàng cà phê khớp một mô hình hồi quy tuyến tính dự đoán doanh thu một ngày, đơn vị triệu đồng. Các cột số chưa qua chuẩn hóa. Biến `ngay_le` có hai mức, mã hóa một nóng đầy đủ, cho hai hệ số +0.4150 và −0.4150. Hệ số chặn là 8.6200.

**Bảng cho Bài 5.2.** Hệ số theo đơn vị gốc và độ lệch chuẩn của bốn cột số.

| Đặc trưng                      | Hệ số theo đơn vị gốc | Độ lệch chuẩn |
|:-------------------------------|-----------------------|---------------|
| `so_luot_khach`                | +0.0180               | 62.5          |
| `nhiet_do_cao_nhat_C`          | −0.0450               | 4.0           |
| `so_nhan_vien_truc`            | +0.2500               | 0.8           |
| `chi_phi_quang_cao_nghin_dong` | +0.0008               | 450.0         |

(1) Theo bước 1 Quy trình 5.3, cho biết bảng này có so được độ lớn giữa các hệ số hay không, và nêu thứ tự bốn cột theo trị tuyệt đối của hệ số đơn vị gốc. (2) Tính hệ số theo thang chuẩn hóa, nêu lại thứ tự rồi so hai thứ tự. (3) Áp bước 4 Quy trình 5.3 cho cặp hệ số của `ngay_le`. (4) Hệ số của nhiệt độ mang dấu âm. Theo bước 2 Quy trình 5.3, nêu hai việc cần làm trước khi coi đó là một phát hiện.

(d) Một cây hồi quy ba tầng khớp trên **bốn** cột số thang gốc là `ty_le_hoan_thanh_video`, `so_bai_tap_nop`, `diem_tb_bai_tap` và `so_lan_dang_nhap`, bỏ hẳn `diem_giua_ky` khỏi tập đặc trưng. Số lá 8; trên tập kiểm thử cho MAE 1.346 · RMSE 1.683 · R² 0.4632.

    |--- ty_le_hoan_thanh_video <= 0.52
    |   |--- ty_le_hoan_thanh_video <= 0.40
    |   |   |--- diem_tb_bai_tap <= 6.15        -> value: [2.93]
    |   |   |--- diem_tb_bai_tap >  6.15        -> value: [4.60]
    |   |--- ty_le_hoan_thanh_video >  0.40
    |   |   |--- so_bai_tap_nop <= 4.50         -> value: [3.97]
    |   |   |--- so_bai_tap_nop >  4.50         -> value: [5.88]
    |--- ty_le_hoan_thanh_video >  0.52
    |   |--- diem_tb_bai_tap <= 6.85
    |   |   |--- so_bai_tap_nop <= 4.50         -> value: [4.38]
    |   |   |--- so_bai_tap_nop >  4.50         -> value: [6.41]
    |   |--- diem_tb_bai_tap >  6.85
    |   |   |--- ty_le_hoan_thanh_video <= 0.74 -> value: [6.96]
    |   |   |--- ty_le_hoan_thanh_video >  0.74 -> value: [8.20]

Áp Quy trình 5.4 cho cây vừa in. (1) Bước 1: nêu cột ở nút gốc, đối chiếu Bảng 5.2, cho biết phép tự kiểm có báo lỗi hay không. (2) Bước 2: nêu dự đoán cho một sinh viên có tỉ lệ hoàn thành video 0.85 · 9 bài tập đã nộp · điểm trung bình bài tập 7.2, và viết nhánh đó thành một câu điều kiện. (3) Bước 3: kiểm miền hợp lệ của dãy tám lá. Đọc từ trên xuống, dãy này có hai chỗ giảm: chỉ ra hai chỗ đó và giải thích vì sao chúng chưa phải dấu hiệu lỗi. (4) Bước 4: tính tỉ số dòng huấn luyện trên lá; nêu một lý do khiến R² 0.4632 thấp hơn hẳn 0.5396 của cây ở Mã 5.10.

### Vận dụng

**Bài 5.3** (★★ · ~45 phút · Kiến thức: mục 5.1.2, 5.1.3, 5.2.2, 5.2.3, 5.4.3 · dạng: viết mã)

Phần (a) tới (d) đo xem sáu cột phân loại có đáng giữ trong tập đặc trưng hay không. (a) Dựng `ColumnTransformer` chỉ gồm `StandardScaler` cho tám cột số, `remainder="drop"`, rồi đi trọn Quy trình 5.2 cho `LinearRegression`. In số đặc trưng và bảng hai dòng ba độ đo. (b) In dòng mốc trung bình trên cùng tập kiểm thử và tỉ lệ phần trăm MAE của mốc mà mô hình cắt được. (c) So bản rút gọn với bản 30 đặc trưng bằng ba con số. Sau đó đo hiệu R² của bản rút gọn trừ bản 30 đặc trưng trên năm lần chia tập với `random_state` từ 0 tới 4, mỗi lần khớp lại cả bộ tiền xử lý. In trung bình, dải của hiệu và số lần hiệu âm, rồi viết một kết luận đúng phạm vi mà bước 6 Quy trình 5.7 cho phép. (d) In hệ số chặn và tám hệ số. Chỉ ra cột duy nhất đổi dấu so với Bảng 5.2 và nêu việc cần làm theo bước 2 Quy trình 5.3.

Phần (e) tới (h) xét trường hợp chỉ bỏ một mức của mỗi cột phân loại. Mục 5.2.3 cho thấy cặp hệ số một nóng của biến hai mức đối xứng quanh 0 vì cộng tuyến. (e) Dựng bộ tiền xử lý như Mã 4.28 nhưng khai thêm `drop="first"` cho `OneHotEncoder`, khớp `LinearRegression`, in số đặc trưng, hệ số chặn và R² hai tập. (f) In ba con số so với bản mã hóa đầy đủ và kết luận một câu về việc dự đoán có đổi hay không. In lệch lớn nhất theo cả hai cách `%.4f` và `%.4e`, rồi cho biết hai cách in dẫn tới hai cách đọc khác nhau thế nào. (g) Lập bảng so hệ số hai bản cho ba biến `hinh_thuc_hoc`, `vua_lam_vua_hoc`, `thiet_bi_chinh`. Phát biểu quy tắc nối hệ số hai bản rồi kiểm trên cả ba biến. (h) Cho biết tám hệ số của các cột số có đổi hay không, kèm một lý do.

(i) Phần (a) bỏ hẳn sáu cột phân loại, phần (e) chỉ bỏ một mức của mỗi cột đó. Nêu điểm khác nhau giữa hai phép bỏ bằng một câu về dự đoán và một câu về hệ số.

Tự kiểm: phần (a) cho 8 đặc trưng, R² hai tập 0.6832 và 0.6985. Phần (c) cho hiệu âm ở cả năm lần chia. Phần (d) cho hệ số chặn 6.1016. Phần (e) cho 24 đặc trưng, hệ số chặn 5.1654. Phần (f) cho lệch lớn nhất dưới 10⁻¹²; con số cụ thể đổi theo máy. Phần (g) cho hệ số của `hinh_thuc_hoc_Trực tuyến` bằng 1.1555.

**Bài 5.4** (★★ · ~50 phút · Kiến thức: mục 5.4.1, 5.4.2, 5.4.3, 5.5.1 · dạng: viết mã)

Phần (a) tới (d) làm trọn bộ đo cho cấu hình chốt của chương, `max_depth=8`, `min_samples_leaf=20`. (a) In ba độ đo trên cả hai tập, khoảng cách tổng quát hóa, số lá và số giá trị dự đoán khác nhau trên tập kiểm thử. (b) Tính $`SSE`$, $`SST`$, R² bằng tay rồi đối chiếu `r2_score`; kiểm lại RMSE bằng bước 4 Quy trình 5.6. (c) In trung vị, phân vị 90, giá trị lớn nhất của sai số tuyệt đối, số ca sai quá 2 và quá 3 điểm. So từng con số với kết quả của mô hình tuyến tính ở Mã 5.14. (d) Đếm số dự đoán rơi ngoài thang điểm 0 tới 10, so với 18 trên 603 của mô hình tuyến tính, rồi giải thích bằng cách cây sinh ra dự đoán.

Phần (e) tới (h) làm lại Ví dụ 5.5 cho cặp mô hình tuyến tính và cây chặn quá khớp. Cây lấy lại từ phần (a), chỉ khớp thêm mô hình tuyến tính. (e) Đi đủ sáu bước Quy trình 5.7, lấy hiệu là R² của cây trừ R² của mô hình tuyến tính; bước 6 dùng mười lần chia với `random_state` từ 0 tới 9. In kết quả và phép tự kiểm của từng bước. (f) Thêm hai con số nghiệp vụ: số cặp dự đoán lệch quá 1 điểm, và số sinh viên bị hai mô hình xếp về hai phía ngưỡng đạt 4.0. (g) Áp bước 1 và 2 Quy trình 5.8 cho cả hai mô hình: in phần dư trung bình toàn tập, rồi hai bảng phần dư trung bình, một chia theo năm khoảng điểm thực như Bảng 5.9 và một chia theo năm khoảng dự đoán như Bảng 5.10. Bảng thứ nhất có thêm cột MAE. Cho biết bảng nào chẩn đoán được dạng mô hình và vì sao bảng kia không. (h) Kết luận chọn một mô hình với đủ ba loại căn cứ gồm hiệu năng, mức thay đổi ở từng cá nhân và chi phí. Chỉ rõ khoảng điểm thực mà MAE của cây tệ hơn mô hình tuyến tính nhiều nhất.

Tự kiểm: phần (a) cho R² hai tập 0.7802 và 0.6938; phần (b) cho $`SSE`$ 974.49; phần (c) cho trung vị sai số 0.867. Phần (e) cho lệch R² −0.0652 trên lần chia của chương và hiệu âm ở cả mười lần chia của bước 6. Phần (f) có 63 sinh viên bị xếp hai phía ngưỡng 4.0.

### Thực tế và liên ngành

**Bài 5.5** (★★★ · ~70 phút mỗi người, 210 phút cho cả nhóm ba người · Kiến thức: toàn chương · dạng: làm nhóm ba người, có trình bày, Tài chính và Ngân hàng, Điện tử và Viễn thông, Kiến trúc)

Ba tình huống dưới đây chia cho ba thành viên, mỗi người một tình huống. Cả nhóm nộp chung mã nguồn chạy lại được, một báo cáo và một bài trình bày 7 phút. Trong buổi trình bày, mỗi người nói phần của mình và trả lời một câu hỏi về phần của người khác.

Tình huống 1 – ngân hàng.

(a) Khớp sáu mô hình của Bảng 5.7, lập bảng gồm R² hai tập, MAE hai tập và thứ hạng theo từng cột R². Chỉ ra mô hình giảm nhiều hạng nhất khi chuyển từ cách xếp theo tập huấn luyện sang cách xếp theo tập kiểm thử, kèm con số chứng minh.

(b) Phòng quản lý rủi ro của một ngân hàng nhận một báo cáo thực tập: “cây quyết định dự đoán số tiền khách trả nợ tháng tới, R² đạt 0.998, mô hình đã đạt yêu cầu triển khai”. Báo cáo không có dòng mốc, không nêu đo trên tập nào, không khai `max_depth`. Viết ba câu hỏi, mỗi câu chỉ ra một chỗ thiếu khiến kết luận chưa có căn cứ, kèm một con số của chương.

(c) Đi bước 1 và bước 3 Quy trình 5.1 cho bài toán của ngân hàng. Chốt biến mục tiêu, miền giá trị hợp lệ, một độ đo chính và một độ đo phụ kèm lý do nghiệp vụ. Nêu mốc hợp lý nhất và giá trị R² mà mốc trung bình cho. (d) Báo cáo vẽ biểu đồ cột R² với trục dọc cắt từ 0.95 tới 1.00. Với hai mô hình chênh nhau 0.005 điểm R², biểu đồ đó làm hội đồng hiểu sai thế nào, và theo mục 5.5.2 phải vẽ lại ra sao?

Tình huống 2 – viễn thông.

(a) Mã 5.8 chép dòng đầu của tập huấn luyện, đổi ô `tong_thoi_luong_phut` thành 99999 rồi gán điểm cuối kỳ 0.0 cho dòng thêm vào. Làm lại phép thử đó hai lần, mỗi lần với một cột khác: `nop_tre_tb_gio` và điểm 10.0; rồi `ty_le_hoan_thanh_video` và điểm 0.0. Mỗi lần in hệ số của chính cột đó trước và sau, cùng ba con số so với mô hình gốc. (b) So hai mức lệch R² vừa đo với chênh 0.0234 giữa rừng ngẫu nhiên và mô hình tuyến tính ở Bảng 5.8. Nêu hệ quả thực hành cho người chỉ theo dõi bảng hiệu năng. Viết thành lời quan hệ sai giữa số giờ nộp trễ và điểm cuối kỳ mà bảng hệ số của lần thứ nhất gợi ra.

(c) Một công ty viễn thông dự đoán lưu lượng ngày hôm sau của một trạm phát, đơn vị gigabyte, từ sáu cột số đọc tự động từ thiết bị và cột `loai_tram` ba mức đã mã hóa một nóng. Cột `nhiet_do_thiet_bi_C` nhận −273 khi cảm biến mất kết nối, cột `luu_luong_hom_truoc_GB` nhận 99999 khi bộ đếm tràn, và các cột số chưa được chuẩn hóa. Chỉ ra ba kết luận sai nhóm có thể rút ra từ bảng hệ số, mỗi kết luận gắn với một bước khác nhau của Quy trình 5.3. (d) Nhóm đề nghị bỏ qua việc làm sạch vì “R² vẫn trên 0.95”. Nêu ba con số phải đo thêm kèm phép đo.

Tình huống 3 – kiến trúc.

(a) Lập lại bảng ba con số của mục 5.4.3 nhưng lấy cây chặn quá khớp làm mô hình chuẩn. Một dòng có số dự đoán đổi nhỏ hơn 603: chỉ ra dòng đó và giải thích vì sao riêng nó khác các dòng còn lại. (b) Vẽ lại biểu đồ cột R² của Hình 5.6 theo mục 5.5.2, kèm khoảng của hiệu R² giữa rừng ngẫu nhiên và cây chặn quá khớp, đo ghép cặp trên năm lần chia với `random_state` từ 0 tới 4. Nêu điều đọc được từ khoảng này mà Bảng 5.7 chưa cho biết. Giả sử người vẽ thay khoảng đó bằng dải R² của riêng cây chặn quá khớp qua mười lần chia với `random_state` từ 0 tới 9: nêu một kết luận sai về cây sâu 5 mà người xem dễ rút ra.

(c) Một văn phòng kiến trúc dự đoán giá thuê một tháng của căn hộ tại Hà Nội, đơn vị triệu đồng, đạt MAE 1.45 trên thang giá từ 4 tới 48. Một nhóm khác báo cáo MAE 0.92 cho bài toán dự đoán điểm cuối kỳ và kết luận mô hình của họ tốt hơn. Nêu lý do kết luận đó không có căn cứ, kèm một con số của mục 5.4.1. Theo khối Chú ý cuối mục 5.4.2, thay MAE bằng R² thì có so được hai mô hình này hay không? Nêu cách đánh giá từng mô hình so với mốc của chính bài toán đó, và số liệu mà văn phòng còn thiếu.

(d) Mô hình giá thuê trả về 37 giá trị âm trên 1,200 căn. Nêu phép xử lý của Mã 5.9 và hai con số phải báo cùng kết quả. Nếu chặn dự đoán về thang giá đã gặp, từ 4 tới 48 triệu đồng, nêu một tình huống khiến MAE xấu đi. Muốn biết mô hình phục vụ khoảng giá thấp, giữa hay cao kém nhất thì phải lập cột số liệu nào, và vì sao không dùng cột phần dư trung bình theo nhóm giá thực? Minh họa bằng Bảng 5.9.

Bài trình bày của cả nhóm trả lời một câu hỏi. Ba tình huống đều có một con số tổng hợp dễ dẫn tới kết luận sai: R² 0.998, lệch R² −0.0137 và MAE 0.92. Với mỗi con số, nêu kết luận sai mà người nghe dễ rút ra và phép đo phải đặt cạnh nó.

Tự kiểm: tình huống 1 cho cây không giới hạn MAE huấn luyện 0.000 và R² kiểm thử 0.5910. Tình huống 2 cho hệ số `nop_tre_tb_gio` đi từ −0.2079 sang +0.0490, lệch R² hai lần là −0.0137 và −0.0483. Tình huống 3 có một dòng với 574 trên 603 dự đoán đổi; rừng hơn cây chặn quá khớp 0.0885 điểm R² trên lần chia của chương, và hiệu ở năm lần chia đều dương, từ +0.0800 tới +0.0957.

### Thử thách có AI

**Bài 5.6** (★★★★ · ~90 phút · Kiến thức: toàn chương · dạng: giải tay trước rồi phát hiện lỗi trong báo cáo của AI)

**Bài toán.** Một nhóm nhờ trợ lý AI tạo sinh viết chương trình so hai mô hình hồi quy trên gói dữ liệu Chương 4 bàn giao, rồi nhận về đoạn mã dưới đây cùng báo cáo hai câu: “cây quyết định không giới hạn độ sâu là mô hình tốt nhất, R² đạt 1.0000” và “một dòng mang giá trị đánh dấu 99999 không ảnh hưởng tới mô hình, vì lệch R² chỉ −0.0058”.

    mo_tt = Pipeline([("tien", clone(tien)),
                      ("mo", LinearRegression(normalize=True))])
    mo_tt.fit(X_tr, y_tr)
    cay = Pipeline([("tien", clone(tien)),
                    ("cay", DecisionTreeRegressor(criterion="mse",
                                                  random_state=42))])
    cay.fit(X_tr, y_tr)
    for ten, mo in (("tuyến tính", mo_tt), ("cây", cay)):
        d = mo.predict(X_tr)
        print("%s: RMSE %.4f | R2 %.4f"
              % (ten, mean_squared_error(y_tr, d, squared=False),
                 r2_score(y_tr, d)))

    X2 = pd.concat([X_tr, X_tr.iloc[[0]]], ignore_index=True)
    X2.loc[len(X2) - 1, "tong_thoi_luong_phut"] = 99999
    y2 = pd.concat([y_tr, pd.Series([0.0])], ignore_index=True)
    mo2 = Pipeline([("tien", clone(tien)),
                    ("mo", LinearRegression())]).fit(X2, y2)
    print("lệch R2 sau khi thêm một dòng: %+.4f"
          % (r2_score(y_te, mo2.predict(X_te))
             - r2_score(y_te, mo_tt.predict(X_te))))

**Nhiệm vụ với AI.** Ba bước theo đúng thứ tự. Bước một: **chưa** dùng công cụ AI, tự đọc đoạn mã rồi viết và niêm phong danh sách lỗi dự đoán kèm lý do. Bước hai: đưa đoạn mã và hai câu kết luận cho một công cụ AI tạo sinh, yêu cầu nó liệt kê mọi lỗi phương pháp và mọi lỗi phiên bản thư viện. Bước ba: chạy thật để xác định danh sách đúng.

**Nhật ký prompt.** Nộp toàn văn các prompt, tên và phiên bản công cụ, ngày dùng, trích đoạn phản hồi ứng với từng lỗi, cùng bản niêm phong của bước một. Chỉ dán tên cột, kiểu cột và số mức.

**Kiểm chứng.** Đoạn mã chứa **năm** lỗi thuộc hai loại. Ba lỗi làm chương trình dừng: nộp thông báo lỗi nguyên văn, tên hàm hoặc tham số thay thế trong phiên bản thư viện mà chương khai báo, và dòng đã sửa. Với thông báo lỗi có liệt kê một tập giá trị hợp lệ, thứ tự các giá trị trong tập **đổi theo từng lần chạy** vì nó là `set` của Python; bài chấm theo tên lớp, tên tham số và giá trị sai, không theo thứ tự. Hai lỗi còn lại không sinh thông báo nào mà làm kết luận sai. Với lỗi thứ nhất, nộp cặp số đo trên hai tập cho cả hai mô hình và cho biết con số 1.0000 nói gì theo mục 5.3.3. Với lỗi thứ hai, nộp đủ ba con số của mục 5.4.3 cộng bảng hệ số trước và sau, rồi viết thành lời phát biểu sai mà mô hình thứ hai đưa ra về cột `tong_thoi_luong_phut`. Cuối cùng so ba danh sách: lỗi nào tự tìm được mà công cụ bỏ sót, lỗi nào ngược lại, lỗi nào công cụ báo oan.

**Phản tư** (100 tới 200 từ). Công cụ AI giúp được gì và không giúp được gì khi soát một chương trình học máy; vì sao tự viết danh sách trước khi hỏi công cụ có thể thay đổi hẳn chất lượng kết quả; rủi ro khi một mô hình xếp hạng sinh viên theo điểm dự kiến được kết luận đạt yêu cầu bằng con số đo trên tập huấn luyện.

**Rubric.** Bốn tiêu chí, mỗi tiêu chí 25%, theo thang năm mức của trường: Đúng đắn kỹ thuật; Chất lượng kiểm chứng phần công cụ AI tạo ra; Vận dụng kiến thức của chương; Phản tư và đạo đức. Bảng chi tiết ở tài liệu hướng dẫn chấm đi kèm sách.

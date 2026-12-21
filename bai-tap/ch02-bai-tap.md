# Bài tập – Chương 2

Đề bài tập bốn tầng của chương. Đáp án và hướng dẫn chấm phát hành riêng cho giảng viên, không có trong kho này.

Tài liệu này đi kèm sách *Phân tích dữ liệu và triển khai mô hình AI với Python*. Mã nguồn chạy được và dữ liệu mẫu nằm ở [`du-an-ptdl/`](https://github.com/FITHOUVN/Data-Analysis-and-AI-by-Python/tree/main/du-an-ptdl).

Thang `★` và số phút ở đầu đề mỗi bài giải thích ở [`bai-tap/README.md`](https://github.com/FITHOUVN/Data-Analysis-and-AI-by-Python/blob/main/bai-tap/README.md).

---

Trừ khi đề nêu nguồn khác, mọi bài làm trên `data/raw/sinhvien-truc-tuyen.csv` và giải được bằng năm quy trình của chương. Chương dừng ở việc **phát hiện** vấn đề: không bài nào yêu cầu sửa dữ liệu.

### Củng cố

**Bài 2.1** (★ · ~20 phút · Kiến thức: mục 2.2, 2.4, 2.5, 2.6 · dạng: trắc nghiệm, đúng hoặc sai, ghép đôi)

(a) Chọn một phương án đúng cho mỗi câu.

1)  `pd.read_csv(f)` cho bảng `(1200, 1)`, tên cột duy nhất là chuỗi `ma_kh;ten_kh;tong_tien`: A. thiếu dòng tiêu đề; B. sai bảng mã; C. sai dấu phân tách cột; D. có dòng nhiều trường hơn tiêu đề.

2)  Cột `gio_lam` của bảng 5,000 dòng có `count` 5000, `mean` 180.4, `50%` 38.0, `std` 1,420.6, `max` 99999: A. không có vấn đề vì không thiếu ô; B. có giá trị đánh dấu, phải đếm số dòng mang 99999 trước khi dùng; C. lệch phải, cần lấy logarit; D. phải bỏ cột vì `std` lớn hơn `mean`.

3)  Câu hỏi “phân bố thời lượng học khác nhau thế nào giữa ba loại thiết bị” ứng với: A. ba histogram chồng lên nhau; B. biểu đồ hộp xếp cạnh nhau; C. biểu đồ cột thời lượng trung bình; D. biểu đồ phân tán thời lượng theo thiết bị.

(b) Cho biết mỗi phát biểu đúng hay sai, kèm một câu giải thích. (1) `df.isna().sum().sum()` cho số dòng có ô thiếu. (2) Ô chứa đúng một dấu cách được `isna()` tính là giá trị thiếu. (3) Cột số bị đọc thành chuỗi thì vắng mặt khỏi bảng `describe()` mặc định, không có thông báo. (4) Mọi giá trị vượt ngưỡng 1.5 lần khoảng tứ phân vị đều phải bị loại trước khi dùng.

(c) Ghép mỗi dấu hiệu với một nguyên nhân, kèm cách sửa. Dấu hiệu: (1) `AttributeError: 'DataFrame' object has no attribute 'str'`; (2) tên tỉnh in ra là `HÃ\xa0 Ná»\x99i` trong khi bảng đủ dòng và cột; (3) `KeyError: 0` khi lấy dòng đầu của bảng đã lọc; (4) một dòng kết quả của phép tổng là các tên mức dính liền nhau. Nguyên nhân: A. bảng còn cột chữ; B. thừa một cặp ngoặc vuông khi chọn cột; C. chỉ mục giữ nhãn gốc sau khi lọc; D. sai bảng mã, không sinh thông báo.

(d) Câu (2) của phần (a) và phát biểu (1) của phần (b) nói về hai loại ô đều mang nghĩa “không có số đo”. Cho biết mỗi chỗ nói về loại nào và vì sao `isna()` chỉ đếm được một trong hai loại. Viết cho cột `gio_lam` một lệnh đếm mỗi loại.

**Bài 2.2** (★ · ~30 phút · Kiến thức: mục 2.4.1, 2.5.4, 2.6.1, 2.6.2 · dạng: đọc bảng kết quả, tính toán, chọn và giải thích)

**Bảng cho Bài 2.2.** Thống kê mô tả ba cột của một bảng đơn hàng 2,400 dòng.

| Cột           | count | mean    | std     | min   | 25%    | 50%    | 75%     | max       |
|:--------------|-------|---------|---------|-------|--------|--------|---------|-----------|
| `so_luong`    | 2400  | 3.18    | 2.04    | 0     | 2      | 3      | 4       | 25        |
| `don_gia`     | 2400  | 182,450 | 931,220 | 1,000 | 35,000 | 62,000 | 120,000 | 9,999,999 |
| `giam_gia_pt` | 2185  | 7.42    | 9.15    | −1    | 0      | 5      | 10      | 90        |

(a) Đi Quy trình 2.2 trên bảng trên. Nộp ba nghi vấn, mỗi nghi vấn kèm một dòng lệnh kiểm được nó.

(b) Một bảng khác, cũng 2,400 dòng, có cột `so_don_hang` với $`Q_{1} = 12`$, $`Q_{3} = 40`$, và 196 dòng vượt ngưỡng trên. Tính $`IQR`$, hai ngưỡng, tỉ lệ dòng vượt ngưỡng; nêu kết luận bước 3 Quy trình 2.4; giải thích vì sao ngưỡng dưới âm trong khi số đơn hàng không thể âm.

(c) Chọn loại biểu đồ, kèm một lưu ý khi vẽ. (1) Mỗi mức `nhom_tuoi` có bao nhiêu sinh viên? (2) `so_bai_tap_nop` và `diem_cuoi_ky` quan hệ hình dạng thế nào? (3) `nop_tre_tb_gio` có đuôi dài về một phía không? (4) Trong từng mức `hinh_thuc_hoc`, tỉ lệ Đạt và Không đạt chia thế nào?

(d) Cột `so_lan_dang_nhap` có 10 dòng mang −1; `tong_thoi_luong_phut` có 14 dòng mang 99999. Cột nào bị lệch trung bình và lệch hệ số tương quan nhiều hơn, giải thích theo cách giá trị đánh dấu tham gia công thức trung bình. Nêu hai phép đo kiểm được dự đoán đó, mỗi phép một dòng lệnh.

### Vận dụng

**Bài 2.3** (★★ · ~30 phút · Kiến thức: mục 2.2.2, 2.3.1, 2.3.4, 2.4.3 · dạng: viết mã)

(a) Đọc file chỉ với năm cột, liệt kê trong lệnh theo đúng thứ tự ket_qua, diem_giua_ky, so_lan_dien_dan, nhom_tuoi, ma_sv,`````````` bằng tham số thu hẹp phạm vi đọc ở Bảng 2.3. Viết trước danh sách cột lẽ ra là số, rồi đi Quy trình 2.1 từ bước 2 tới bước 5. Nộp mã, kích thước bảng, số ô thiếu theo cột, và một câu giải thích vì sao thứ tự cột nhận được khác thứ tự liệt kê trong lệnh.

(b) Đọc lại file với đủ cột, rồi lập bảng thống kê điểm cuối kỳ theo `nganh` bằng tổng hợp có đặt tên: số sinh viên, điểm trung bình, độ lệch chuẩn. Bảng có bao nhiêu dòng, vì sao khác số mức ở Bảng 2.2? Nêu tổng số dòng thuộc các mức sai. Mức nào đứng đầu về điểm trung bình, với bao nhiêu sinh viên? Vì sao kết luận “ngành đứng đầu bảng học tốt nhất” sai?

Tự kiểm: phần (a) cho tổng ô thiếu bằng 189; phần (b) cho tổng cột số sinh viên bằng 3,050, với điều kiện cột nganh không có ô thiếu.

**Bài 2.4** (★★ · ~35 phút · Kiến thức: mục 2.4.3, 2.5, 2.6.2, 2.6.3 · dạng: viết mã và vẽ hình)

Cột `diem_tb_bai_tap` vắng mặt khỏi mọi bảng thống kê của chương vì mang kiểu chuỗi. Khôi phục nó về dạng số **trong bộ nhớ**, không sửa `df` và không ghi file. (a) Đếm số ô dùng dấu phẩy thập phân, rồi tạo `Series` số theo hai cách, đổi kiểu thẳng và thay dấu trước khi đổi kiểu; so về số ô thiếu và trung bình. (b) Đi Quy trình 2.4 cho `Series` đúng: $`Q_{1}`$, $`Q_{3}`$, $`IQR`$, hai ngưỡng, số dòng vượt ngưỡng, kết luận bước 5. (c) Tính Pearson và Spearman với `diem_cuoi_ky`; cột này đứng thứ mấy khi chen vào bảng xếp hạng ở Mã 2.11? (d) Viết một dòng bổ sung cho Bảng 2.13, đúng sáu cột, ghi rõ hậu quả đo được ở câu (c).

Hai câu hỏi cuối, mỗi câu một hình, mỗi hình đi đủ năm bước Quy trình 2.3 và lưu vào `output/`. (e) Tỉ lệ không đạt khác nhau thế nào giữa hai hình thức học? Ghi cỡ nhóm lên hình, trục tung từ 0. (f) Điểm giữa kỳ có bị chặn ở 10.0 như điểm cuối kỳ không? Vẽ histogram 20 khoảng, in chiều cao hai khoảng cuối, đếm số ô mang đúng 10.0.

Tự kiểm: cách đúng ở phần (a) cho 0 ô thiếu; trung bình hai tỉ lệ ở phần (e), lấy trọng số theo cỡ nhóm, cho lại 17.9%, với điều kiện hai mức của hinh_thuc_hoc phủ hết các dòng và cột này không có ô thiếu.

### Thực tế và liên ngành

**Bài 2.5** (★★★ · ~70 phút mỗi người, 210 phút cho cả nhóm ba người · Kiến thức: toàn chương · dạng: làm nhóm ba người, có trình bày, Kế toán, Du lịch và Công nghệ sinh học)

Ba tình huống dưới đây chia cho ba thành viên, mỗi người một tình huống; cả nhóm nộp chung một báo cáo và một buổi trình bày, trong đó mỗi người trình bày phần của mình và trả lời một câu hỏi về phần của người khác.

Tình huống 1 – kế toán.

Phòng kế toán của một công ty xuất bảng công nợ từ phần mềm kế toán trên máy đặt vùng miền Việt Nam. File `congno-thang9.csv` có 412 dòng; đọc với tham số mặc định cho bảng `(412, 1)`. Ba dòng đầu:

    ma_kh;ten_kh;ngay_hd;so_hd;tien_truoc_vat;thue_suat;tong_tien
    0045;Nhà sách Fithou 1;15/09/2026;HD-0912;12500000,00;8;13500000,00
    0102;Nhà sách Fithou 2;2026-09-18;HD-0915;;10;0,00

1)  Đi Quy trình 2.1 bước 1: số cột mong đợi và căn cứ đếm. (b) Viết lệnh đọc đúng, giải thích từng tham số theo Bảng 2.3 kèm triệu chứng nó xử lý; mã khách hàng có chữ số 0 ở đầu. (c) Lập miền giá trị hợp lý cho `thue_suat` và `tong_tien`, viết trước khi xem dữ liệu, kèm căn cứ nghiệp vụ. (d) Lập danh sách vấn đề sơ bộ theo mẫu Bảng 2.13 cho ba dòng đầu, kèm phép kiểm trên cả 412 dòng. Tự kiểm: bảng có 7 cột, hai cột tiền mang kiểu số, mã khách giữ chữ số 0 ở đầu.

Tình huống 2 – du lịch.

Một khách sạn ở Đà Nẵng giao bảng đặt phòng một quý, 9,800 dòng, bảy cột: `ma_dat_phong`, `ngay_nhan`, `ngay_tra`, `so_dem`, `so_khach`, `gia_phong_dem` (đồng), `kenh_dat` (Trực tiếp, Đại lý trực tuyến, Công ty). Hệ thống cũ ghi `gia_phong_dem` bằng 0 cho đơn thuộc hợp đồng chưa xác định giá.

1)  Lập bảng miền giá trị hợp lý cho sáu cột không phải mã, mỗi cột một câu căn cứ nghiệp vụ.
2)  Thiết kế năm phép kiểm, mỗi phép một dòng lệnh, phủ năm bước đầu Quy trình 2.5; ghi rõ kết quả thế nào thì coi là có vấn đề. (c) Vì sao `isna()` không tìm ra các đơn giá 0, và hậu quả với giá phòng trung bình dùng để báo cáo?

Tình huống 3 – công nghệ sinh học.

Một phòng thí nghiệm nuôi cấy tế bào ghi quan trắc buồng nuôi mỗi 15 phút một dòng trong 60 ngày: `thoi_diem`, `ma_buong` (12 buồng), `nhiet_do_C`, `do_am_pt`, `co2_ppm`, `trang_thai_cua`. Cảm biến ghi −999 khi mất kết nối, và một trong 12 buồng từng được thay cảm biến độ ẩm giữa kỳ bằng loại báo theo tỉ lệ 0 tới 1 thay vì theo phần trăm.

Không có file dữ liệu kèm theo. Làm lần lượt ba cụm của Quy trình 2.5: bước 1 và 2, bước 3 và 4, bước 5 kèm bước 6; nộp mã của từng cụm và nói rõ kết quả thế nào thì coi là có vấn đề. Sản phẩm: (a) danh sách vấn đề theo đúng sáu cột Bảng 2.13; (b) một biểu đồ, phác bằng tay hoặc vẽ trên dữ liệu tự sinh, cho thấy dấu hiệu của buồng bị thay cảm biến, kèm lý do chọn loại đó; (c) phần trình bày bảo vệ thứ tự ưu tiên, trả lời được: nếu chỉ còn một ngày trước hạn giao báo cáo thì xử lý vấn đề nào trước, vì sao.

Câu hỏi chung cho cả nhóm. Ba tình huống đều ghi danh sách vấn đề theo sáu cột của Bảng 2.13, nhưng câu trả lời cho “kiểm thế nào để biết đã xử lý xong” ở bước 6 Quy trình 2.5 thì khác nhau. Ở mỗi tình huống, chọn một vấn đề, nêu phép kiểm của vấn đề đó và điều kiện nghiệp vụ quyết định phép kiểm. Trả lời trong bài trình bày 5 phút của cả nhóm.

Đánh giá. Danh sách vấn đề của tình huống 3 phủ đủ bốn loại lỗi; mỗi vấn đề nêu được cách kiểm đã xử lý xong; phân biệt rõ giá trị thiếu với giá trị đánh dấu; mỗi thành viên trả lời được một câu hỏi về phần của hai người kia.

### Thử thách có AI

**Bài 2.6** (★★★★ · ~90 phút · Kiến thức: toàn chương · dạng: phát hiện lỗi trong mã do AI sinh)

**Bài toán.** Trợ lý AI viết đoạn mã khám phá nhanh dưới đây; mã chạy hết, không dừng. Từ kết quả in ra, nó kết luận ba điều: điểm giữa kỳ không còn ô thiếu; cột `tinh_thanh` đủ dữ liệu ở mọi dòng; độ phân tán điểm cuối kỳ giữa các nhóm giới tính gần như bằng nhau.

    df = pd.read_csv("data/raw/sinhvien-truc-tuyen.csv",
                     encoding="utf-8")
    COT_SO = ["so_lan_dang_nhap", "tong_thoi_luong_phut",
              "ty_le_hoan_thanh_video",
              "so_bai_tap_nop", "diem_tb_bai_tap", "so_lan_dien_dan",
              "nop_tre_tb_gio", "diem_giua_ky", "diem_cuoi_ky"]

    print("1 | Tổng từng cột số:")
    print(df[COT_SO].sum())

    print("2 | Điền giá trị thiếu của điểm giữa kỳ bằng 0:")
    df["diem_giua_ky"].fillna(0, inplace=True)
    print("Số ô thiếu còn lại:", df["diem_giua_ky"].isna().sum())

    print("3 | Phân bố tỉnh thành:")
    dem = df["tinh_thanh"].value_counts()
    print("Đã đếm", dem.sum(), "dòng, cột này không có ô thiếu")

    print("4 | Độ phân tán điểm cuối kỳ theo giới tính:")
    print(df.groupby("gioi_tinh")["diem_cuoi_ky"].agg(np.std).round(4))

**Nhiệm vụ với AI.** Dùng một công cụ AI tạo sinh theo hai hướng: yêu cầu nó rà soát đoạn mã trên và liệt kê lỗi; yêu cầu nó sinh một đoạn mã khám phá tương đương chỉ từ mô tả bài toán.

**Nhật ký prompt.** Nộp toàn văn các prompt, tên và phiên bản công cụ, ngày dùng, kèm trích đoạn phản hồi ứng với từng lỗi. Không dán dữ liệu thật vào prompt, chỉ dán tên cột.

**Kiểm chứng.** Tìm **bốn** lỗi; mỗi lỗi nộp dòng mã sai, triệu chứng khi chạy, minh chứng bằng số từ lần chạy của chính sinh viên, bản sửa và kết quả sau khi sửa. So với phần trợ lý AI tìm ra: lỗi nào nó bỏ sót, lỗi nào nó báo oan. Cuối cùng chỉ ra ba kết luận của nó sai ở đâu.

**Phản tư** (100 tới 200 từ). Trợ lý AI giúp được gì và không giúp được gì ở bước khám phá dữ liệu; vì sao lỗi chạy êm mà kết quả sai khó phát hiện hơn lỗi làm chương trình dừng; rủi ro khi để trợ lý AI tự quyết cách xử lý giá trị thiếu trên dữ liệu học tập của người thật.

**Rubric.** Bốn tiêu chí, mỗi tiêu chí 25%, theo thang năm mức của trường: Đúng đắn kỹ thuật; Chất lượng kiểm chứng phần trợ lý AI tạo ra; Vận dụng kiến thức của chương; Phản tư và đạo đức. Bảng năm mức chi tiết nằm trong tài liệu hướng dẫn chấm đi kèm sách.

# Bài tập – Chương 8

Đề bài tập bốn tầng của chương. Đáp án và hướng dẫn chấm phát hành riêng cho giảng viên, không có trong kho này.

Tài liệu này đi kèm sách *Phân tích dữ liệu và triển khai mô hình AI với Python*. Mã nguồn chạy được và dữ liệu mẫu nằm ở [`du-an-ptdl/`](https://github.com/FITHOUVN/Data-Analysis-and-AI-by-Python/tree/main/du-an-ptdl).

Thang `★` và số phút ở đầu đề mỗi bài giải thích ở [`bai-tap/README.md`](https://github.com/FITHOUVN/Data-Analysis-and-AI-by-Python/blob/main/bai-tap/README.md).

---

Mọi bài làm trên bảng 3,012 dòng của Chương 4, chia `test_size=0.2, random_state=42, stratify=y`, lớp dương là “Không đạt”. Mô hình xuất phát là `models/ch08-mo-hinh-trien-khai.joblib` với ngưỡng 0.2727104755205902 đọc từ `models/ch08-ho-so-trien-khai.json`; dữ liệu mới luôn đưa vào dưới dạng `DataFrame`. Từ bài ★★ trở lên, nộp mã nguồn và kết quả in ra.

Câu hỏi “thay đổi này có ảnh hưởng không” phải in đủ **ba con số**: số ca đổi nhãn trên tổng số ca, mức lệch xác suất lớn nhất, lệch của độ đo tổng hợp. Chương này có nhiều ca mà số nhãn đổi và lệch F1 đều bằng 0 trong khi dữ liệu vào đã sai, nên bài nào kiểm hợp đồng dữ liệu vào còn phải in **ba phép đếm** của Quy trình 8.2: phần lệch giữa hai tập tên cột, số ô ngoài miền theo từng cột số, số dòng mang mức phân loại chưa có trong `categories_` theo từng cột phân loại.

### Củng cố

**Bài 8.1** (★ · ~20 phút · Kiến thức: mục 8.1.1, 8.1.2, 8.1.3, 8.2.2, 8.2.3, 8.3.2, 8.3.3 · dạng: trắc nghiệm, đúng hoặc sai, ghép đôi)

(a) Chọn một phương án đúng cho mỗi câu.

1)  Một nhóm muốn xác nhận số dòng đã dùng để huấn luyện mô hình. Cách phù hợp nhất: A. nhân n_features_in\_ với số nhánh; B. lấy len(statistics\_) của bộ điền; C. đọc hồ sơ huấn luyện và đối chiếu trạng thái như n_samples_seen\_ nếu có, sau khi xét cách dùng trọng số và giá trị thiếu; D. lấy n_iter\_ của LogisticRegression.

2)  Lưu `Pipeline` bên trong thay vì lưu đối tượng có ngưỡng làm đổi 53 trên 603 nhãn, lệch xác suất 0.0000 và lệch F1 **dương** 0.0025. Con số nên dùng làm phép kiểm cho lỗi này: A. lệch F1, vì nó là độ đo tổng hợp của bài toán; B. lệch xác suất, vì nó bằng 0 nên chứng tỏ mô hình không đổi; C. số sinh viên bị bỏ sót, vì nó đi từ 15 lên 34; D. dung lượng file, vì bản thiếu ngưỡng nhỏ hơn 2.1 KB.

3)  Chương trình nạp một file mô hình nhận từ đối tác và in ra `InconsistentVersionWarning`. Hậu quả nếu không xử lý gì: A. `joblib.load` trả về `None`; B. không có bảo đảm tương thích; tệp có thể nạp kèm cảnh báo nhưng vẫn cần dừng để xác minh đúng môi trường trước khi sử dụng; C. mọi lời gọi `predict` sau đó dừng với `ValueError`; D. thư viện tự chuyển đối tượng sang phiên bản đang cài.

(b) Cho biết mỗi phát biểu đúng hay sai, kèm một câu giải thích có số. Nếu phát biểu chỉ đúng trong một phạm vi, nêu rõ điều kiện áp dụng.

1)  Đảo thứ tự các cột của bảng dữ liệu mới không đổi kết quả dự đoán.

2)  Khai `handle_unknown="ignore"` làm mức phân loại lạ được xử lý an toàn, vì lệnh gọi không báo lỗi và độ đo không đổi.

3)  Mã băm SHA-256 của file mô hình trùng với mã băm do bên gửi công bố thì nạp file đó là an toàn.

4)  Một bản ghi khuyết ô `diem_giua_ky` và ô `thiet_bi_chinh` làm chương trình dự đoán dừng với `ValueError: Input X contains NaN.`

(c) Ghép mỗi dấu hiệu với một nguyên nhân, rồi nêu bước nào của Quy trình 8.2 phát hiện được nó trước khi chương trình chạy tới lệnh `predict`. Với dấu hiệu (4), cho biết thêm vì sao phép tự kiểm của bước 5 vẫn đạt.

Dấu hiệu: (1) `ValueError: columns are missing: {'diem_giua_ky'}`; (2) `ValueError: Specifying the columns using strings is only supported for dataframes.`; (3) `ValueError: Cannot use median strategy with non-numeric data: could not convert string to float: '6,7'`; (4) `ValueError: Found array with 0 sample(s) (shape=(0, 8)) while a minimum of 1 is required by SimpleImputer.`; (5) `AttributeError: 'Pipeline' object has no attribute 'best_threshold_'`; (6) không có thông báo nào, 0 trên 150 nhãn đổi, lệch F1 đúng 0.0000, lệch xác suất lớn nhất 0.0518.

Nguyên nhân: A. lô mới đọc xong bị chuyển sang mảng bằng `.to_numpy()`; B. cột `diem_giua_ky` bị đổi tên thành `diemgiuaky` khi xuất file; C. bộ lọc điều kiện ở đầu chương trình không giữ lại dòng nào; D. 45 dòng mang một mức phân loại chưa có trong `categories_`; E. chương trình nạp `ch08-pipeline-khong-nguong.joblib` thay cho đối tượng có ngưỡng; F. cột `diem_tb_bai_tap` dùng dấu phẩy thập phân nên cả cột bị đọc thành chuỗi.

(d) Xét các lời gọi trên mô hình triển khai của Chương 8. Trong phần (b) và phần (c) có ba chỗ mà lệnh gọi chạy xong, không sinh cảnh báo, trong khi xác suất nhận được đã lệch so với bản ghi đúng. Chỉ ra ba chỗ đó và nêu phép đếm phát hiện được từng chỗ.

**Bài 8.2** (★ · ~35 phút · Kiến thức: mục 8.1.2, 8.2.1, 8.2.2, 8.2.3, 8.3.1, 8.3.2, 8.3.4 · dạng: tính toán, đọc bảng, đọc hồ sơ và đọc mã)

(a) Mã 8.13 đếm được 92 giá trị phải khớp giữa chương trình huấn luyện và chương trình dự đoán khi hai chương trình gọi rời từng bước, thuộc 6 hạng mục. Tính lại con số này cho hai cấu hình dưới đây, lập bảng 6 hạng mục cho từng cấu hình, và nêu số đặc trưng ra.

Cấu hình thứ nhất: giữ 8 cột số, thêm `tinh_thanh` vào nhánh phân loại thành 7 cột phân loại. Sau bước làm sạch của Chương 3, `tinh_thanh` có 16 mức.

Cấu hình thứ hai: giữ nguyên 14 cột vào nhưng khai `OneHotEncoder(handle_unknown="ignore", drop="first")`.

Bước 4 Quy trình 8.3 có phép tự kiểm “số đặc trưng ra bằng số cột số cộng tổng số mức của các cột phân loại”. Cho biết phép tự kiểm này đạt hay trượt ở từng cấu hình, rồi viết lại nó thành một công thức đúng cho cả hai.

(b) Năm lô dưới đây dựng từ chính 603 dòng kiểm thử, mỗi lô đổi đúng một thứ. Lô mốc so sánh cho F1 0.7266 với 148 dòng vượt ngưỡng; ba cột cuối chỉ đếm phần tăng thêm so với lô mốc.

**Bảng cho Bài 8.2.** Năm lô dữ liệu mới, ba con số và ba phép đếm.

| Lô | Đổi nhãn | Lệch xác suất | Lệch F1 | Cột thiếu | Ô ngoài miền | Dòng mức lạ |
|:---|----|----|----|----|----|----|
| 1\. `nop_tre_tb_gio` bằng 99999 ở 20 dòng đầu | 16/603 | 0.9999 | −0.0427 | 0 | 20 | 0 |
| 2\. `diem_tb_bai_tap` nhân 10 cho cả cột | 144/603 | 0.9943 | −0.6551 | 0 | 599 | 0 |
| 3\. `nhom_tuoi` viết `23–30` bằng gạch ngang dài | 10/603 | 0.0453 | −0.0030 | 0 | 0 | 577 |
| 4\. `vua_lam_vua_hoc` đổi sang `Yes` và `No` | 40/603 | 0.1515 | −0.0336 | 0 | 0 | 603 |
| 5\. `hinh_thuc_hoc` bằng `Từ xa` ở 15 dòng cuối | 2/603 | 0.1605 | **+0.0057** | 0 | 0 | 15 |

(1) Xếp năm lô vào ba nhóm **dấu hiệu để lại** của Bảng 8.3, và cho biết nhóm nào không có lô nào.

(2) Lô 5 cho lệch F1 dương. Nêu lý do con số dương này không phải bằng chứng rằng lô 5 vô hại, và chỉ ra con số nào trong bảng mới là bằng chứng. Lô 3 và lô 4 đổi mức của cả cột mà chỉ đổi 10 và 40 nhãn: giải thích chênh lệch giữa số dòng mang mức lạ và số nhãn đổi.

(3) Ở chính lô mốc, hai cột số có một ô vượt miền quan sát trên tập huấn luyện: `tong_thoi_luong_phut` đạt 2,198 trong khi miền là từ 20 tới 2,151, và `nop_tre_tb_gio` đạt 644 trong khi miền là từ 0 tới 420. Nêu yêu cầu của bước 3 Quy trình 8.2 ở đây, rồi dùng ba dấu hiệu của mục 3.2.1 để phân biệt hai ô này với 20 ô của lô 1.

(c) Một nhóm nộp hai sản phẩm kèm `ch08-mo-hinh-trien-khai.joblib`: một hồ sơ mô hình và một chương trình dự đoán. Hồ sơ dưới đây đã lược các khóa không có lỗi; khóa `cot_vao_theo_thu_tu` của nó là 14 tên cột xếp theo đúng thứ tự của `bo-tien-xu-ly.joblib`, tức tám cột số trước, sáu cột phân loại sau.

>     {
>       "so_dong_huan_luyen": 3012,
>       "cach_chia":
>         "train_test_split(test_size=0.2, random_state=0, stratify=y)",
>       "nguong_quyet_dinh": 0.2727,
>       "do_do_tren_tap_kiem_tra": {"f1": 0.7266, "recall": 0.6852}
>     }

Chương trình dự đoán, phần nhập thư viện và phần dựng đường dẫn giữ nguyên như các chương trình của chương, không chứa lỗi nào:

>     mo_hinh = joblib.load(THU_MUC_MO_HINH
>                           / "ch08-mo-hinh-trien-khai.joblib")
>     ong = mo_hinh.estimator.estimator
>     lo = pd.read_csv(VAO / "lo-moi.csv")
>     tien = clone(ong.named_steps["tien"]).fit(lo)
>     A = tien.transform(lo)
>     ps = ong.named_steps["mo_hinh"].predict_proba(A.to_numpy())[:, 1]
>     nhan = (ps > 0.2727).astype(int)
>     pd.DataFrame({"nhan": nhan}).to_csv(RA / "ket-qua.csv", index=False)

(1) Hồ sơ có **năm** chỗ sai. Nêu từng chỗ, xếp nó vào một trong bốn loại khóa ở bước 3 của Ví dụ 8.1 và cho biết phép kiểm tương ứng. Chỉ ra chỗ sai **không** phát hiện được bằng bất kỳ phép so nào với đối tượng mô hình, và nói rõ phải đối chiếu với cái gì.

(2) Chương trình có **bốn** lỗi. Với mỗi lỗi, nêu quy tắc của chương mà nó vi phạm (một bước của Quy trình 8.2 hoặc Ghi nhớ của một mục) và dấu hiệu nó để lại: dừng chương trình, chỉ sinh cảnh báo, hay không để lại gì.

(3) Lỗi nằm ở phép áp ngưỡng không đổi một nhãn nào trên 603 dòng kiểm thử. Nêu phép đếm phát hiện được lỗi này, nói rõ phép đếm đó đếm cái gì, và cho biết vì sao 0 nhãn đổi chưa đủ để kết luận lỗi vô hại.

### Vận dụng

**Bài 8.3** (★★ · ~55 phút · Kiến thức: mục 8.1.1, 8.1.2, 8.1.3 · dạng: viết mã)

Đi trọn Quy trình 8.1 cho mô hình cuối Chương 7, rồi đo hậu quả của việc lưu sai tầng đối tượng trên nhiều lần chia.

1)  Nạp `ch07-mo-hinh-chot.joblib`, xếp các đại lượng mà `fit` đã ghi vào đối tượng theo năm nhóm đầu của Bảng 8.1. Đi bước 1 và bước 2, in các con số của phép tự kiểm từng bước, trong đó có mức dung lượng suy từ số tham số đã học.

2)  Đi bước 3: ghi hồ sơ mô hình thành JSON, in kèm **nguồn của từng khóa** theo bốn loại ở bước 3 của Ví dụ 8.1: đọc từ đối tượng, đọc từ dữ liệu trong cùng lần chạy, gọi hàm đo trong cùng lần chạy, hay mô tả bằng lời. Không gõ tay giá trị nào thuộc ba loại đầu.

3)  Đi bước 4 và bước 5: ghi mã băm SHA-256 ra file cùng tên rồi tính lại để so; sao file sang một **bản sao**, đảo một bit ở giữa bản sao rồi in dung lượng, mã băm và kết quả lệnh nạp của cả hai file. Nạp lại trong một tiến trình mới, so tên cột **từng phần tử theo thứ tự**, so ngưỡng, so nhãn từng dòng. Thêm một phép so cố tình làm sai: so hai danh sách tên cột bằng `len`, một bên lấy từ `bo-tien-xu-ly.joblib`.

4)  Lưu sai tầng, tức lưu `mo_hinh.estimator_` thay cho `mo_hinh`. Lặp phép so trên **sáu** lần chia phân tầng với `random_state` lần lượt 42, 0, 1, 2, 3, 4; mỗi lần khớp lại cả chuỗi xử lý và chọn lại ngưỡng bằng `TunedThresholdClassifierCV(ong, scoring="f1", cv=StratifiedKFold(5, shuffle=True, random_state=42), refit=True, random_state=42)`. In bảng sáu dòng gồm ngưỡng, ba con số, số sinh viên bị bỏ sót trước và sau; đếm số lần hiệu F1 dương, số lần hiệu F1 âm, số lần lệch xác suất khác 0, số lần số bị bỏ sót tăng. Kết luận: trong ba con số, con số nào dùng được làm phép kiểm cho lỗi này và con số nào không, lý do đọc từ chính bảng.

Tự kiểm: (a) ma trận `[[440, 55], [15, 93]]`, và file ghi lại ở bước 2 nặng khoảng 9.7 KB; (c) mã băm tham chiếu của lần chạy tác giả bắt đầu bằng 962f51ff92158a65; không yêu cầu khớp chuỗi này khi khác môi trường hoặc cách tuần tự hóa; bản sao đảo một bit cho một mã băm khác hẳn mà **dung lượng không đổi**, nên phép so dung lượng không phân biệt được hai file. Giá trị cụ thể của mã băm thứ hai phụ thuộc vào bit nào bị đảo, nên chỉ cần nêu hai điều: hai mã băm khác nhau và hai dung lượng bằng nhau. (d) lần chia 42 cho lệch F1 `+0.0025`, năm lần còn lại cho hiệu âm, lệch xác suất bằng 0.0000 ở cả sáu lần.

**Bài 8.4** (★★ · ~65 phút · Kiến thức: mục 8.2.1, 8.2.2, 8.2.3 · dạng: viết mã)

Cả bài dùng một hợp đồng dữ liệu vào, lập một lần ở phần (a) rồi dùng lại ở các phần sau. Vị trí dòng trong bài đếm từ 0 và lấy bằng `iloc`.

(a) Mục 8.2.1 nêu bốn phần của hợp đồng dữ liệu vào và cho biết hai phần cuối không được mô hình kiểm. Viết hai hàm để các chương trình dự đoán sau này gọi lại được.

(1) Hàm `doc_hop_dong(mo_hinh, ho_so)` đọc tên cột và tập mức phân loại từ mô hình; đọc kiểu dữ liệu, khoảng quan sát khi huấn luyện và miền nghiệp vụ từ hồ sơ. Tệp `ch08-ho-so-trien-khai.json` chưa có ba khóa sau, nên trước hết ghi chúng vào một bản sao của hồ sơ: kiểu và khoảng quan sát tính từ `X_tr`, miền nghiệp vụ khai theo Bảng 2.2. Không suy các giới hạn này từ `mean_` hoặc `scale_`. Khi hồ sơ thiếu khóa, hàm phải dừng và nêu tên khóa còn thiếu, không tự gán giá trị.

(2) Hàm `kiem_hop_dong(bang, hop_dong)` trả về ba phép đếm: cột thiếu và cột thừa; số ô ngoài khoảng quan sát theo từng cột số; số dòng mang mức chưa có trong `categories_` theo từng cột phân loại. Hàm chạy trước mọi lời gọi `predict`, và dừng với một thông báo của chính nó khi bảng vào có 0 dòng.

(b) Phòng đào tạo gửi một lô 40 sinh viên mới. Dựng lại lô theo đúng thứ tự sau rồi đi trọn Quy trình 8.2: lấy `lo = X_te.iloc[:40].copy()` làm lô mốc so sánh; đặt `thiet_bi_chinh` bằng `"May tinh"` ở 5 dòng đầu; đặt `tong_thoi_luong_phut` bằng 99999 ở dòng 5; đặt `diem_giua_ky` bằng `np.nan` ở ba dòng 10, 11, 12; thêm cột `tinh_thanh` bằng `"Hà Nội"` cho cả lô.

(1) Đi bước 1 tới bước 4, trong đó ba phép đếm lấy từ `kiem_hop_dong`; đếm thêm số ô thiếu theo cột. In kèm giá trị vi phạm của mỗi ô ngoài khoảng quan sát và giá trị lạ của mỗi mức lạ. Mỗi con số khác 0 kèm **một dòng quyết định xử lý**.

(2) Đi bước 5 tới bước 7: gọi `predict_proba` một lần cho cả lô, áp ngưỡng, ghi file có cột xác suất và cột nhãn xếp giảm dần theo xác suất. In ba con số của lô có lỗi so với lô mốc và tỉ lệ dòng vượt ngưỡng của cả hai lô; kiểm lại file đã ghi theo phép tự kiểm của bước 6.

(3) Ba con số ở yêu cầu (2) không cho biết lô mang mấy lỗi và lỗi nào. In ba con số của **từng lỗi một**, mỗi lần chỉ đổi một thứ so với lô mốc, rồi lập bảng bốn dòng. Cho biết lỗi nào đổi xác suất nhiều nhất, và vì sao không lỗi nào đổi nhãn.

(4) Giữ nguyên giá trị 99999 nhưng chuyển nó sang dòng có xác suất **cao nhất** của lô mốc. In vị trí dòng, xác suất trước và sau, ba con số, recall và F1 của cả lô trước và sau. Viết hai câu kết luận: một câu về điều kiện làm cho cùng một lỗi dữ liệu đổi được nhãn, một câu về phép kiểm nên dùng khi điều kiện này không thỏa mãn.

(5) Chạy `kiem_hop_dong` trên toàn bộ 603 dòng kiểm thử và trên một lô rỗng dựng bằng `X_te.iloc[:0]`, rồi in kết quả của cả hai.

(c) Kết quả in dưới Mã 8.8 chỉ có năm trong tám ca của Bảng 8.3. Dùng `ch08-mo-hinh-kem-nguong.joblib`, mô hình của Chương 7 **chưa có** bộ điền giá trị thiếu, dựng lại đủ tám ca rồi phân loại dấu hiệu.

(1) Viết hàm `thu_mot_ca(mo_hinh, ten, bang)` phân biệt được ba trường hợp: lệnh gọi dừng với `ValueError`, in dòng đầu của thông báo; lệnh gọi chạy xong và sinh cảnh báo, in tên lớp cảnh báo; lệnh gọi chạy xong và không sinh cảnh báo nào. Dùng `warnings.catch_warnings(record=True)` để giữ lại cảnh báo.

(2) Chạy hàm này trên chín bảng dựng từ `X_te.iloc[[0]]`: bản đúng hợp đồng làm mốc so sánh; thiếu cột `diem_giua_ky`; đảo thứ tự cả 14 cột; thêm một cột không có trong hợp đồng; `nganh` bằng `"Trí tuệ nhân tạo"`; `thiet_bi_chinh` để trống; `diem_giua_ky` để trống; đưa vào mảng NumPy thay cho `DataFrame`; `diem_giua_ky` bằng chuỗi `'3,6'`.

(3) Lập bảng ba nhóm theo đúng cách chia của Bảng 8.3, mỗi dòng ghi ca, dấu hiệu, xác suất nhận được và cách xử lý; đếm số ca của từng nhóm. Cho biết nhóm nào đáng ngại nhất với một chương trình chạy theo lịch mà không ai xem kết quả, và vì sao số ca của một nhóm không nói gì về mức nguy hiểm của nó.

(4) Hai ca cho **đúng** xác suất của mốc so sánh tới chữ số cuối. Nêu hai ca và điều kiện làm cho chúng vô hại. Sau đó khai hai nhánh của `ColumnTransformer` trong Mã 8.14 bằng chỉ số cột thay cho tên cột, bỏ dòng `set_output`, khớp trên `X_tr.to_numpy()`, rồi dự đoán cho cùng bản ghi dưới dạng mảng NumPy trước và sau khi đổi chỗ `diem_tb_bai_tap` với `diem_giua_ky`. In hai xác suất và cho biết có dấu hiệu nào để lại hay không.

(d) Hàm ở phần (a) lấy khoảng quan sát của tập huấn luyện làm mốc, nên nó báo hai ô ngoài khoảng ngay trên chính tập kiểm thử. Cho biết đây là lỗi của hàm, lỗi của dữ liệu hay kết quả đúng. Sửa phần in của hàm để người xem phân biệt được “ngoài khoảng và phải xử lý” với “ngoài khoảng và đã có quyết định”, dựa vào ba dấu hiệu của mục 3.2.1, rồi áp phần in mới cho hai ô này và cho ô 99999 của lô ở phần (b).

Tự kiểm: (a) 14 cột, gồm 8 cột số và 6 cột phân loại với tổng 22 mức; khi nhận hồ sơ gốc, `doc_hop_dong` dừng và nêu ba khóa còn thiếu. (b) lô 40 dòng có 1 cột thừa, 1 ô ngoài khoảng, 5 dòng mức lạ và 3 ô thiếu; lô mốc có 7 dòng vượt ngưỡng với F1 0.9231; ba con số là 0 trên 40 nhãn, 0.0493 và +0.0000; ở yêu cầu (4), dòng 22 đi từ 0.9587 về 0.0000 và recall từ 1.0000 xuống 0.8333; 603 dòng kiểm thử cho 2 ô ngoài khoảng và 0 dòng mức lạ; lô rỗng dừng với thông báo của chính hàm, không để `SimpleImputer` báo thay. (c) mốc so sánh, ca đảo thứ tự và ca thêm cột đều cho 0.0369; mức lạ ở `nganh` cho 0.0456; `thiet_bi_chinh` để trống cho 0.0395; bốn ca còn lại dừng với `ValueError`; ở yêu cầu (4), hai xác suất là 0.0369 và 0.0299.

**Bài 8.5** (★★ · ~60 phút · Kiến thức: mục 8.2.2, 8.3.1, 8.3.2, 8.3.3, 8.3.4 · dạng: viết mã)

(a) Mục 4.2.3 đã loại tinh_thanh`` khỏi danh sách đặc trưng. Một nhóm của phòng đào tạo đề nghị đưa cột này trở lại, vì “nơi học ảnh hưởng tới điều kiện đường truyền”. Dựng mô hình triển khai 15 cột theo Quy trình 8.3 rồi tính chi phí của đề nghị đó.

(1) Đi bước 1 tới bước 5, in các con số của phép tự kiểm từng bước. Riêng bước 2 làm trên bản dữ liệu 3,012 dòng còn 313 ô thiếu, dựng bằng hàm `bang_co_o_thieu` của `code/67_pipeline_chong_ro_ri.py`: in độ lệch chuẩn của 8 cột số sau biến đổi với thứ tự đúng và với thứ tự đảo, **nêu rõ** `ddof` **đang dùng**, và cho biết phép so này mất hiệu lực ở những cột nào.

(2) Chọn ngưỡng bằng `TunedThresholdClassifierCV(ong, scoring="f1", cv=StratifiedKFold(5, shuffle=True, random_state=42), refit=True, random_state=42)`, in ngưỡng và `best_score_`, rồi đo **đúng một lần** trên 603 dòng kiểm thử: F1, recall, precision, ma trận nhầm lẫn, số dòng vượt ngưỡng.

(3) Đi bước 6: in ba con số của mô hình 15 cột so với mô hình 14 cột, kèm recall và số sinh viên bị bỏ sót của cả hai; đếm lại số giá trị phải khớp theo Mã 8.13 cho cấu hình 15 cột. Viết đoạn kết luận trả lời đề nghị của nhóm, nêu cả **cái mất**: độ đo đổi bao nhiêu, con số nghiệp vụ có đổi hay không, và số hạng mục phải bảo trì thêm.

(4) Gắn ngưỡng vào đối tượng theo Mã 8.15, lưu một file, nạp lại trong một tiến trình mới rồi dự đoán cho một bản ghi dựng bằng `pd.DataFrame([tu_dien])` với 15 khóa, gồm 14 khóa của Mã 8.11 và `tinh_thanh` bằng `"Hà Nội"`. In dung lượng file, ngưỡng sau khi nạp lại, kết quả so nhãn từng dòng với bản trong bộ nhớ, rồi dự đoán lại cùng bản ghi sau khi bỏ khóa `tinh_thanh` và cho biết điều gì xảy ra.

(b) Phần này và phần (c) trở lại mô hình 14 cột. Khớp lại bộ tiền xử lý trong chương trình dự đoán là lỗi triển khai hay gặp nhất. Đo nó trên bốn cỡ lô, rồi dựng một phép kiểm chạy được khi chưa có nhãn thật.

(1) Với cỡ lô lần lượt 50, 100, 250 và 500 dòng đầu của tập kiểm thử: tính bản đúng bằng `tien.transform(lo)`, bản sai bằng `clone(tien).fit(lo).transform(lo)`. So danh sách tên đặc trưng của hai bản **trước** khi gọi mô hình. Nếu hai danh sách lệch nhau, in số đặc trưng của cả hai bản cùng tên đặc trưng bị mất rồi dừng lô đó; nếu khớp, in ba con số kèm recall trước và sau.

(2) Hai lô nhỏ dừng vì cùng một lý do. Nêu lý do, rồi cho biết điều kiện phân biệt lô dừng với lô chạy sạch có phải là cỡ lô hay không. Dựng hai ca để bảo vệ câu trả lời, một lô **nhỏ** chạy sạch và một lô **lớn** vẫn dừng, bằng cách chọn dòng theo các cột phân loại thay vì lấy theo thứ tự.

(3) Dựng phép kiểm **không cần nhãn thật**: so `mean_` và `scale_` của bộ tiền xử lý đang dùng với giá trị trong file mô hình, từng phần tử. In mức lệch tương đối lớn nhất của từng đại lượng cho hai lô còn chạy được ở yêu cầu (1) và cho lô nhỏ chạy sạch ở yêu cầu (2), rồi cho biết phép kiểm này phát hiện được lô nào mà số nhãn đổi và lệch F1 không phát hiện được.

(c) Mục 8.3.4 đo mức lạm phát của kết quả báo cáo khi bước tiền xử lý nằm ngoài đánh giá chéo, trên hai cấu hình. Thêm cấu hình thứ ba rồi giải thích chênh lệch giữa ba cấu hình.

(1) Dùng `skf = StratifiedKFold(5, shuffle=True, random_state=42)` và lại bản dữ liệu còn 313 ô thiếu của phần (a), đo F1 theo hai cách cho ba cấu hình tiền xử lý: điền trung vị cộng chuẩn hóa z; cấu hình này thêm `SelectKBest(f_classif, k=5)`; điền và chuẩn hóa z thêm `SMOTE(random_state=42)`. Cách thứ nhất đặt bước tiền xử lý trong pipeline đưa vào `cross_val_score`. Cách thứ hai học tiền xử lý trên toàn bảng rồi mới đánh giá chéo. Với SMOTE, cách thứ nhất dùng `Pipeline` của `imblearn`, cách thứ hai gọi `fit_resample` để `X` và `y` đồng bộ.

(2) Với mỗi cấu hình, in trung bình và độ lệch chuẩn (`ddof=1`) của từng cách, mức lạm phát, số phần có hiệu dương trên 5, và mức lệch lớn nhất ở một phần. Lập bảng ba dòng.

(3) Hai cấu hình đầu cho chênh lệch rất nhỏ. Cho biết vì sao chênh lệch nhỏ trong một lần đo không chứng minh được rằng đặt bước tiền xử lý ngoài đánh giá chéo là an toàn. Sau đó nêu lý do dùng pipeline ở bài toán này, kèm một con số của phần (b) làm căn cứ.

(4) Giải thích vì sao cấu hình SMOTE cho chênh lệch lớn hơn hẳn hai cấu hình đầu. Câu trả lời nêu **tính chất** của bước tiền xử lý chứ không nêu tên bước, giải thích được cả ba dòng của bảng, đối chiếu với con số 0.1809 của mục 7.4.3, và ghi rõ phạm vi của quan sát.

Tự kiểm: (a) 15 cột vào, 46 đặc trưng ra, `tinh_thanh` 16 mức; ngưỡng 0.2525, `best_score_` 0.7142, F1 0.7209 với ma trận `[[438, 57], [15, 93]]`; ba con số là 8 trên 603 nhãn, 0.1601 và −0.0056, số bị bỏ sót giữ nguyên 15, và 125 giá trị phải khớp. (b) lô 50 và lô 100 đều cho 29 đặc trưng thay vì 30 và mất `pl__nhom_tuoi_Trên 40`; lô 250 cho 3 trên 250 nhãn, 0.1377 và −0.0319; lô 500 cho 10 trên 500 nhãn, 0.1894 và −0.0208; lô 250 có mức lệch tương đối lớn nhất 0.1753 ở `mean_` và 1.1986 ở `scale_`. (c) điền cộng chuẩn hóa cho 0.6949 ± 0.0451 trong pipeline và 0.6936 ± 0.0459 ngoài pipeline; thêm chọn 5 đặc trưng cho 0.6530 ± 0.0288 và 0.6579 ± 0.0349; thêm SMOTE cho 0.7026 ± 0.0291 và 0.8870 ± 0.0073.

**Bài 8.6** (★★ · ~30 phút · Kiến thức: mục 8.1.1, 8.1.2, 8.2.3 · dạng: viết mã)

Cả bài đo chi phí của một đối tượng mô hình: dung lượng, thời gian ghi, thời gian nạp và thời gian gọi. Thời gian đổi theo máy, số byte có thể đổi theo phiên bản thư viện, nên khi đối chiếu chỉ so cấu trúc đối tượng, mức nén, phương pháp đo và bậc độ lớn.

(a) Dựng lại Bảng 8.2 từ đúng chuỗi đối tượng của Chương 7, tức `ch07-mo-hinh-chot.joblib` và các tầng nằm trong nó, **không** dùng mô hình triển khai của Chương 8. Sau đó thêm hai cột thời gian mà bảng trong sách không có.

(1) Từ `mo_hinh = joblib.load("models/ch07-mo-hinh-chot.joblib")`, lấy năm đối tượng: `mo_hinh.estimator_.named_steps["mo_hinh"]` (chỉ `LogisticRegression`); `mo_hinh.estimator_.named_steps["tien"]` (chỉ bộ tiền xử lý); `mo_hinh.estimator_` (pipeline, không ngưỡng); `mo_hinh` (đối tượng có ngưỡng); và một pipeline gồm `clone` của bộ tiền xử lý với `RandomForestClassifier(n_estimators=200, random_state=42)`, khớp trên cùng tập huấn luyện. Lưu từng đối tượng hai lần, `compress=0` và `compress=3`, rồi in bảng mười dòng gồm tên đối tượng, mức nén, dung lượng theo kilobyte.

(2) Thêm hai cột thời gian ghi và thời gian nạp, mỗi con số là **trung vị của năm lần** đo bằng `time.perf_counter`. Nêu rõ vì sao lấy trung vị của nhiều lần chứ không lấy một lần đo.

(3) Với mỗi đối tượng, tính tỉ lệ dung lượng giảm được và mức tăng thời gian ghi, rồi cho biết từ ngưỡng dung lượng nào thì nên nén. Câu trả lời phải là một ngưỡng có số, kèm điều kiện sử dụng: file được tải qua mạng hay được nạp lại nhiều lần trên cùng máy.

(4) Đối tượng có ngưỡng nặng hơn pipeline không ngưỡng khoảng 2.1 KB, trong khi mục 8.1.2 đo được rằng mất ngưỡng đổi 53 trên 603 nhãn. Dùng hai con số này để viết một câu cho biết dung lượng file có dùng làm phép kiểm cho lỗi mất ngưỡng được hay không.

(b) Với ba cỡ lô 40, 150 và 603 dòng đầu của tập kiểm thử, dựng lại phép đo của Mã 8.12 trên mô hình triển khai.

(1) Đo thời gian gọi `predict_proba` **một lần cho cả lô**, và thời gian gọi **một lần cho mỗi dòng** trong một vòng lặp. Mỗi cấu hình đo tám lần, báo cáo trung vị cùng giá trị nhỏ nhất và lớn nhất, tính cả thời gian mỗi dòng.

(2) In mức lệch lớn nhất giữa hai mảng xác suất của hai cách gọi. Cho biết con số này có nghĩa hai cách cho cùng kết quả hay không, và căn cứ là gì.

(3) Tỉ lệ chậm hơn có giữ nguyên qua ba cỡ lô hay không? Giải thích bằng chỗ phát sinh chi phí: lớp kiểm dữ liệu vào chạy một lần cho cả bảng, hoặc $`n`$ lần cho $`n`$ bảng một dòng.

(4) Một dịch vụ nhận 1,200 bản ghi mỗi phút. Dùng dải đo ở yêu cầu (1) tính thời gian hai cách cho 1,200 bản ghi, rồi nêu điều kiện nghiệp vụ mà dưới nó vẫn phải gọi lẻ dù chậm hơn.

(c) Phần (a) cho năm tỉ lệ giữa dung lượng sau khi nén và dung lượng trước khi nén; phần (b) cho ba tỉ lệ chậm hơn. Chạy lại cả chương trình một lần nữa. Cho biết loại tỉ lệ nào lặp lại y nguyên giữa hai lần chạy, mỗi loại thay đổi theo yếu tố nào, và con số nào nên ghi vào tài liệu vận hành, kèm những điều kiện phải ghi cùng nó.

Tự kiểm: (a) dung lượng tham chiếu của Bảng 8.2 lần lượt là 2.1; 5.6; 7.6; 9.7; 7,321.2 KB khi không nén và 1.3; 1.9; 2.7; 3.5; 1,482.4 KB khi nén mức 3. Nếu ra 8.7 KB và 10.0 KB ở hai dòng pipeline và đối tượng có ngưỡng thì bài đang dùng chuỗi của Chương 8. (b) trên 603 dòng, lần đo của sách cho 0.015 tới 0.035 ms mỗi dòng khi gọi theo lô và 8.1 tới 11.2 ms mỗi dòng khi gọi lẻ, tức chậm hơn 245 tới 667 lần; lệch lớn nhất $`4.44 \times 10^{- 16}`$. Thời gian trên máy khác sẽ khác; phần phải khớp là bậc độ lớn của tỉ lệ chậm hơn và mức lệch xác suất.

### Thực tế và liên ngành

**Bài 8.7** (★★★ · ~70 phút mỗi người, 210 phút cho cả nhóm ba người · Kiến thức: toàn chương · dạng: làm nhóm ba người, có trình bày, Điện tử, Ngôn ngữ Trung và Kinh tế)

Ba tình huống dưới đây chia cho ba thành viên, mỗi người một tình huống. Riêng ba phép kiểm ở yêu cầu (c) của tình huống 3 chia đều, mỗi người dựng một phép. Cả nhóm nộp chung một báo cáo và một buổi trình bày, trong đó mỗi người trình bày phần của mình và trả lời một câu hỏi về phần của người khác.

Tình huống 1 – điện tử.

Một công ty điện tử đặt bộ thu dữ liệu trên 1,200 tủ thiết bị và muốn chạy một mô hình cảnh báo hỏng hóc ngay trên bộ thu. Bộ thu viết bằng C: nó đọc 30 giá trị cảm biến ra một mảng số thực rồi truyền mảng này sang một hàm Python. Nhóm phần mềm đề nghị giữ cách truyền mảng, vì “mảng nhanh hơn bảng và tiết kiệm bộ nhớ của bộ thu”. Dùng mô hình trần của dự án, tức bước `LogisticRegression` lấy từ bên trong pipeline với 30 đặc trưng sau biến đổi, để thay cho mô hình trên bộ thu. Cấu hình mô hình trần với ngưỡng áp bằng tay chỉ dùng ở đây để đo hậu quả của việc xếp sai thứ tự cột; nó không phải cách triển khai được khuyến nghị, vì mục 8.3.3 đã nêu đối tượng đem triển khai phải mang sẵn ngưỡng.

1)  Tính mốc so sánh bằng cách đưa `DataFrame` 30 đặc trưng vào mô hình trần: F1, recall, số dòng vượt ngưỡng ở ngưỡng 0.2727104755205902. Đưa cùng bảng đó vào sau khi đảo thứ tự cột và in thông báo nhận được, **nguyên văn cả hai dòng**.

2)  Chuyển bảng sang mảng NumPy rồi thử bốn cách xếp sai thứ tự: dịch vòng toàn bộ cột một vị trí; đổi chỗ hai cột đầu; đổi chỗ `so__diem_tb_bai_tap` với `so__diem_giua_ky`; đảo thứ tự 8 cột số và giữ nguyên 22 cột một nóng. Mỗi cách in ba con số, recall và loại cảnh báo nhận được, rồi xếp bốn cách theo mức dễ phát hiện khi chỉ xem báo cáo độ đo hằng tháng.

3)  Bảo vệ phương án 5 phút trước hội đồng kỹ thuật. Trả lời đề nghị của nhóm phần mềm bằng ba căn cứ, mỗi căn cứ kèm một con số của phần (a) hoặc (b), và nêu rõ chi phí của phương án đã chọn: bộ thu phải thêm những gì, và những gì không còn phải nêu lại ở hai chương trình.

4)  Hội đồng hỏi: “Mỗi tủ gửi 30 giá trị mỗi phút, tổng 1,200 tủ. Gọi một lần cho mỗi tủ hay gộp lại gọi một lần cho cả đợt?” Dựa vào dải đo in dưới Mã 8.12, tính số tủ lớn nhất mà cách gọi lẻ còn kịp trong chu kỳ một phút, đối chiếu với 1,200 tủ, rồi trả lời hội đồng kèm điều kiện nghiệp vụ buộc phải gọi lẻ dù chậm hơn.

Tình huống 2 – ngôn ngữ Trung.

Một trung tâm Hán ngữ nhận file mô hình cảnh báo sớm của phòng đào tạo và muốn dùng cho học viên của mình. Học viên của trung tâm theo ngành **Ngôn ngữ Trung**, một mức chưa có trong bảy mức của cột `nganh`; hồ sơ của trung tâm còn ghi `gioi_tinh` bằng `M`, `F`, `O`, ghi `nhom_tuoi` kèm hậu tố `" tuổi"`, và ghi `hinh_thuc_hoc` bằng chữ thường. Lô mới dựng từ 150 dòng chỉ số 100 tới 249 của tập kiểm thử, cho 40 dòng vượt ngưỡng với F1 0.7941.

1)  Dùng hàm của Bài 8.4 phần (a) để in hợp đồng dữ liệu vào: 14 tên cột theo thứ tự, khoảng quan sát của 8 cột số, tập mức của 6 cột phân loại.

2)  Dựng bốn lô, mỗi lô mắc đúng một trong bốn cách ghi trên: 45 dòng đầu mang `nganh` bằng `"Ngôn ngữ Trung"`; cả cột `gioi_tinh` đổi sang `M`, `F`, `O`; cả cột `nhom_tuoi` thêm hậu tố `" tuổi"`; cả cột `hinh_thuc_hoc` viết chữ thường. Mỗi lô in ba con số và số dòng mang mức lạ theo từng cột; lập bảng bốn dòng xếp theo mức lệch xác suất.

3)  Một lô cho lệch F1 **đúng 0.0000** với 0 nhãn đổi. Nêu lô đó, rồi trả lời: vì sao kết quả này không có nghĩa là lô đó hợp lệ, và phải đổi lô thế nào để cùng một loại sai trở nên đo được. Thực hiện phép đổi rồi in lại ba con số.

4)  Trả lời vấn đáp 3 phút. Trung tâm hỏi: “Có phải chỉ cần đổi cách ghi ba cột cho khớp mức của mô hình là dùng được không?” Trả lời có hoặc không cho **từng** cột trong bốn cột, nêu rõ cột nào sửa được bằng một phép đổi cách ghi, cột nào không, vì sao, và cách xử lý còn lại cho cột không sửa được.

Tình huống 3 – kinh tế.

Một viện nghiên cứu kinh tế nhận ba file mô hình từ ba nhóm cộng tác bên ngoài, kèm lời hứa “nạp rồi gọi `predict` là xong”. Viện yêu cầu dựng một quy trình nhận file mô hình từ bên ngoài trước khi cho phép nạp trên máy có dữ liệu thật.

1)  Dựng một file mô hình giả theo cơ chế `__reduce__` của Mã 8.5, trả về một lời gọi `print` với một chuỗi tham số **ngắn do nhóm tự chọn**; in dung lượng file và mã băm. Dung lượng sẽ khác 146 byte của Mã 8.5, và chênh lệch này là nội dung của câu hỏi. Dựng thêm một file giả thứ hai chỉ khác ở độ dài chuỗi tham số rồi dùng hai dung lượng để trả lời: dung lượng file có phân biệt được file mô hình thật với file chỉ chứa một lời gọi hàm hay không.

2)  Viết bộ nạp có hạn chế theo Mã 8.6, nhưng bắt đầu từ danh sách tám tên `slice`, `range`, `frozenset`, `set`, `dict`, `list`, `tuple`, `object`. Thu hẹp danh sách này bằng cách **đo**: lần lượt bỏ từng tên khỏi `BUILTINS_CHO_PHEP`, mỗi lần thử nạp lại cả chín file `.joblib` trong `models/`, ghi lại tên nào bỏ đi thì có file bị từ chối. In danh sách tối thiểu cần cho chín file này kèm số tên đã bỏ được, đối chiếu với Chú ý của mục 8.1.3, rồi thử bộ nạp đã thu hẹp trên hai file giả của yêu cầu (a).

3)  Dựng **ba** phép kiểm chạy được trước khi nạp hoặc ngay sau khi nạp, mỗi phép kiểm kèm một ca đáng phải bắt và một ca đáng phải bỏ qua: đối chiếu mã băm SHA-256 với dòng do bên gửi công bố; nạp bằng bộ nạp đã thu hẹp; biến `InconsistentVersionWarning` thành lỗi rồi in phiên bản ghi trong file. Với phép kiểm mã băm, dựng ca đáng phải bắt bằng cách đảo một bit trên một bản sao. Với phép kiểm phiên bản, dựng file của phiên bản khác mà không cần môi trường thứ hai: gán tạm `sklearn.base.__version__ = "1.4.2"` ngay trước lệnh `joblib.dump`, rồi khôi phục giá trị cũ.

4)  Một nhóm cộng tác gửi kèm câu: “Mô hình đạt F1 0.7266, cứ nạp rồi gọi `predict` là ra đúng con số đó.” Dùng Mã 8.4 và Mã 8.13 để nêu **hai** điều kiện mà câu này bỏ qua, mỗi điều kiện kèm một con số đo được và một phép kiểm phát hiện ra khi nó không được thỏa mãn.

5)  Nộp mã nguồn chạy lại được, bảng danh sách cho phép trước và sau khi thu hẹp, bảng ba phép kiểm với hai ca mỗi phép, và câu trả lời cho viện: cho phép nạp file mô hình từ bên ngoài trên máy có dữ liệu thật hay không, nếu không thì thay bằng gì. Căn cứ phải là ba phép kiểm của yêu cầu (c) cùng hai giới hạn của bộ nạp có hạn chế.

Phần chung. Bài trình bày 7 phút của cả nhóm trả lời câu hỏi của viện ở tình huống 3, rồi trả lời thêm một câu: mỗi tình huống đều có một ca mà lệnh gọi `predict` hoặc `predict_proba` chạy xong trong khi kết quả sai. Nêu ba ca đó, phép kiểm chạy **trước** lệnh dự đoán bắt được từng ca, và điểm chung của ba phép kiểm.

Tự kiểm: tình huống 1 có mốc so sánh F1 0.7266 với 148 dòng vượt ngưỡng, và cách dịch vòng toàn bộ cột cho 115 trên 603 nhãn đổi; tình huống 2 có 45 dòng mức lạ ở lô `nganh` và 150 dòng ở mỗi lô còn lại; tình huống 3 có bộ nạp đã thu hẹp vẫn nạp được cả chín file và từ chối cả hai file giả.

### Thử thách có AI

**Bài 8.8** (★★★★ · ~100 phút · Kiến thức: toàn chương · dạng: viết bộ ca thử bắt buộc phải đạt trước, rồi đặt đề bài cho AI và chấm bản AI trả về)

**Bài toán.** Phòng đào tạo cần một chương trình dự đoán nhận một file CSV sinh viên mới và trả về danh sách cần liên hệ. Chương trình chạy theo lịch hằng tuần, không có người ngồi xem kết quả, nên mọi lỗi dữ liệu vào phải hoặc dừng chương trình, hoặc đi vào một dòng ghi nhận đếm được. Người viết chương trình là một trợ lý AI tạo sinh; việc của sinh viên là **đặt đề bài** và **chấm bản nhận được**.

**Bước một, trước khi mở công cụ AI: viết bộ ca thử bắt buộc phải đạt.** Bộ ca gồm **sáu** ca, mỗi ca ghi đủ bốn phần: lô dữ liệu vào dựng thế nào, hành vi đòi hỏi, con số kỳ vọng, câu lệnh kiểm. Sáu ca phải phủ đủ ba nhóm dấu hiệu của Bảng 8.3 và phải có ít nhất một ca mà **số nhãn đổi và lệch F1 đều bằng 0 trong khi dữ liệu vào đã sai**. Chạy thật cả sáu ca trên `ch08-mo-hinh-trien-khai.joblib` để chốt con số kỳ vọng rồi niêm phong bộ ca lại; đây là thước đo của cả bài, không được sửa sau khi đã xem mã do công cụ sinh.

**Bước hai: đặt đề bài cho AI.** Viết một bản đặc tả rồi đưa cho một công cụ AI tạo sinh. Bản đặc tả phải nêu được, không bằng cách dẫn tên sách hay tên mục mà bằng yêu cầu kiểm chứng được: đối tượng nào được nạp và ngưỡng đọc từ đâu; hợp đồng dữ liệu vào gồm những phần nào và mỗi phần kiểm bằng phép đếm nào; cấm những lời gọi nào trong phần dự đoán; dạng dữ liệu đưa vào `predict`; file ra có những cột nào. **Không** dán bộ ca thử này vào bản đặc tả.

**Bước ba: chấm bản nhận được và sửa đặc tả.** Chạy mã nhận được trên cả sáu ca, ghi ca nào đạt ca nào trượt. Với mỗi ca trượt, sửa **bản đặc tả** chứ không sửa mã, rồi yêu cầu công cụ sinh lại; lặp tối đa ba vòng, ghi số ca đạt sau từng vòng. Hết ba vòng mà còn ca trượt thì tự sửa mã và ghi rõ chỗ sửa.

**Nhật ký prompt.** Nộp toàn văn ba bản đặc tả theo thứ tự, tên và phiên bản công cụ, ngày dùng, trích đoạn phản hồi ứng với từng lần sinh lại, và bản niêm phong bộ ca thử của bước một. Chỉ dán tên cột, kiểu cột và số mức; không dán dữ liệu của sinh viên.

**Kiểm chứng.** Nộp bảng sáu ca × ba vòng, mỗi ô ghi đạt hoặc trượt kèm con số thực đo. Ngoài bảng này, trả lời bốn câu bằng số đo của chính bài làm:

1.  Mã nhận được ở vòng một có lời gọi `fit` hoặc `fit_transform` nào trong phần dự đoán hay không. Nếu có, đo hậu quả trên hai cỡ lô: một lô dừng với `ValueError` và một lô chạy sạch mà xác suất lệch, kèm ba con số của lô chạy sạch.
2.  Ngưỡng được áp thế nào: gắn vào đối tượng, đọc từ hồ sơ rồi so, hay viết cứng trong mã. Nếu viết cứng, đếm số chỗ con số này xuất hiện rồi đo số nhãn đổi khi dùng giá trị làm tròn bốn chữ số với phép so `>` thay cho `>=`. Con số đo được trên 603 dòng kiểm thử là một ca đáng chú ý: nêu nó, rồi nêu phép đếm nào mới phát hiện được lỗi này.
3.  Chương trình kiểm mức phân loại lạ bằng cách nào. Hỏi lại công cụ “chương trình này phát hiện mức phân loại lạ bằng cách nào” rồi đối chiếu câu trả lời với phép đếm trong mã; ghi lại khi câu trả lời viện tới `handle_unknown="ignore"` mà trong mã không có phép đếm nào.
4.  Ca “số nhãn đổi và lệch F1 đều bằng 0 trong khi dữ liệu vào đã sai”: mã nhận được phát hiện được ca này hay không, và nhờ dòng nào.

**Phản tư** (100 tới 200 từ). Việc đặt đề bài cho công cụ AI khó hơn hay dễ hơn việc tự viết chương trình, đo bằng chính số vòng sinh lại của bài làm; yêu cầu nào trong bản đặc tả phải viết tới vòng thứ ba mới được thực hiện đúng và điều đó nói gì về những điều công cụ không tự nghĩ ra; rủi ro khi một chương trình chạy theo lịch hằng tuần gọi tên sinh viên mà không ai xem kết quả, kèm trách nhiệm với một lô dữ liệu đã sai mà số nhãn đổi và lệch F1 đều bằng 0.

**Rubric.** Bốn tiêu chí, mỗi tiêu chí 25%, theo thang năm mức của trường: Đúng đắn kỹ thuật; Chất lượng kiểm chứng phần công cụ AI tạo ra; Vận dụng kiến thức của chương; Phản tư và đạo đức. Bảng chi tiết ở tài liệu hướng dẫn chấm đi kèm sách.

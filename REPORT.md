# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (trọng số tiền huấn luyện COCO, giữ cố định xuyên suốt `baseline`, `round0`, `round1` và `round2`; cấu hình train 50 epoch, `imgsz=640`, `batch=8`, `freeze=23`, `AdamW`, `lr0=0.001`).
- **Số ảnh test và số box theo từng lớp (`car`, `truck`, `pedestrian`):**
  - Tổng cộng **30 ảnh** cố định từ 3 đoạn ghi (`R04`: 10 ảnh, `R05`: 10 ảnh, `R06`: 10 ảnh), gồm **91 box** hợp lệ:
    - `car`: **77 box** (84,6%)
    - `truck`: **7 box** (7,7%)
    - `pedestrian`: **7 box** (7,7%)
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng `tools/al.py init --seed 42` để lấy mẫu phân tầng đồng đều trên cả 7 đoạn ghi trong pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09`: mỗi đoạn 3 ảnh; `R10`: 2 ảnh), đảm bảo 20 ID ảnh khác nhau và hai ảnh cùng đoạn cách nhau tối thiểu 3 giây. Cách chọn này giúp tập train ban đầu (42 box: 34 `car`, 5 `truck`, 3 `pedestrian`) bao phủ đa dạng bối cảnh đường phố và điều kiện ánh sáng thay vì bị dồn vào một đoạn ghi liên tiếp.
- **Quy ước tôi tự thêm khi gán nhãn:** Tuân thủ [GUIDELINE.md](docs/GUIDELINE.md) nhất quán trên cả bộ test và 3 vòng train (chỉ gán vật có chiều cao ≥ 16 px trên ảnh gốc 480 × 300, bỏ xe buýt/rơ-moóc/người đạp xe/nắp capo/bóng phản chiếu). Với các xe nằm xa hoặc bị che khuất một phần trong vùng tối (ví dụ `d19_086.jpg`, `d19_141.jpg`), phóng to để kiểm tra rõ hình dạng/đèn xe và chỉ gán khi đạt ngưỡng 16 px; nếu dãy xe đỗ phía xa hòa thành khối không tách riêng được từng xe thì bỏ qua để tránh tạo nhãn nhiễu.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.664 | 0.755 | 0.813 | 0.783 | 0.854 | 0.329 | 0.810 |
| round0 | 20 | 0.664 | 0.780 | 0.780 | 0.780 | 0.870 | 0.388 | 0.735 |
| round1 | 35 | 0.680 | 0.794 | 0.846 | 0.819 | 0.898 | 0.416 | 0.727 |
| round2 | 50 | 0.689 | 0.811 | 0.846 | 0.828 | 0.902 | 0.428 | 0.738 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 54 / 2 / 1 / 10 / 8 | `d19_086.jpg` (uncertainty = `0.9376`, 6 box conf ≥ 0,05): ánh nắng chiều xiên ngược sáng mạnh, bóng đổ dài; bên trái có xe tải thùng trắng đỗ sát dãy xe con dễ gây phân vân giữa `car` và `truck`, đồng thời bên phải có người đi bộ đứng trong vùng bóng tối cạnh cột đèn làm giảm độ tin cậy dự đoán. |
| round2 | 15 / 15 | 44 / 1 / 1 / 6 / 0 | `d19_141.jpg` (uncertainty = `0.7552`, 3 box conf ≥ 0,05): dãy xe đỗ chồng lấp nhau trong bãi bên phải bị che một phần bởi cột đèn/cây, phía trước có xe bán tải (pickup) dễ nhầm ranh giới `car`/`truck`, và các xe phía xa giữa đường nhỏ, ngược sáng. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  - Sau 2 vòng active learning (`round2`, 50 ảnh train), **mAP50 tăng từ 0,664 lên 0,689 (+0,025)**, **Precision tăng từ 0,755 lên 0,811 (+0,056)**, **Recall tăng từ 0,813 lên 0,846 (+0,033)** và **F1 tăng từ 0,783 lên 0,828 (+0,045)**.
  - Ở `round0` (20 ảnh đầu), mAP50 gần như đi ngang (0,664) do dữ liệu còn quá ít (đặc biệt chỉ có 3 box `pedestrian`), khiến AP50 `pedestrian` giảm mạnh từ 0,810 xuống 0,735 dù `car` và `truck` đã tăng.
  - Từ `round1` đến `round2`, bổ sung các ảnh bất định giúp cải thiện đều cả `car` (0,854 → 0,870 → 0,898 → 0,902) và `truck` (0,329 → 0,388 → 0,416 → 0,428), đồng thời số box phải xóa khi soát pre-label giảm hẳn từ 8 (`round1`) xuống 0 (`round2`) và số box phải thêm giảm từ 10 xuống 6.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất về AP50:** `truck` tăng **+0,099** (từ 0,329 lên 0,428; Precision từ 0,267 lên 0,500) nhờ model giảm bớt các dự đoán thừa (FP giảm từ 11 xuống 3) khi học đúng ranh giới phân loại của guideline. Lớp `car` cũng tăng ổn định **+0,048** (0,854 → 0,902) và đạt F1 cao nhất (0,863) vì chiếm đa số mẫu trong tập train (135 box `car` trên tổng 161 box train).
  - **Kém nhất:** `truck` vẫn có AP50 thấp nhất (0,428, Recall = 0,429, còn 4/7 FN) vì số mẫu `truck` trong tập train rất ít (tổng cộng 16 box qua 3 vòng), lại có hình dạng đa dạng (đầu kéo, xe thùng kín, van giao hàng) và dễ bị nhầm với `car` (SUV/pickup/van). Ngoài ra, `pedestrian` là lớp duy nhất có AP50 giảm so với baseline COCO (0,810 → 0,738, -0,072) do chỉ có 10 box `pedestrian` trong toàn bộ 50 ảnh train nên khi fine-tune đầu phát hiện (`freeze=23`), model bị mất một phần khả năng tổng quát hóa sẵn có của COCO cho lớp `person` dù Precision đã tăng rõ (0,625 → 0,833).
- **Lỗi theo ID ảnh (ở `round2`, conf ≥ 0,25):**
  - **Ví dụ bỏ sót (FN) — `d19_168.jpg`:** Bỏ sót xe đầu kéo lớn màu tối (`truck`) nằm bên trái ngã tư (trong `labels/test.xml` có 2 box `truck` tại vùng này bị FN). *Giả thuyết:* Xe đầu kéo có màu tối, nằm trong vùng ngược sáng/bóng cây và bị chiếc SUV trắng đi phía trước che khuất một phần thân, trong khi tập train chỉ có rất ít mẫu đầu kéo ở góc nhìn trực diện bị che khuất nên điểm tin cậy không vượt ngưỡng 0,25.
  - **Ví dụ nhận nhầm (FP) — `d19_253.jpg`:** Ở mép phải ảnh (thể hiện rõ trên `results/round2/preview.jpg`), model dự đoán `pedestrian` với độ tin cậy 0,42 cho **một người đang ngồi đạp xe đạp**, trong khi theo guideline chỉ gán người đứng/đi bộ hoặc dắt xe đạp. *Giả thuyết:* Trọng số khởi tạo COCO gán nhãn `person` cho cả người đi xe đạp, còn tập train 50 ảnh có quá ít mẫu đối chứng (negative example của người đạp xe) và ít mẫu `pedestrian` (10 box) để model học tách biệt quy ước này.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Ở `round0`, 20 ảnh được chọn đều từ 7 đoạn ghi có mật độ đối tượng trung bình **2,1 box/ảnh** (42 box / 20 ảnh).
  - Các ảnh model chọn theo độ bất định ở `round1` và `round2` đông đúc và khó hơn rõ rệt: trung bình **4,5 box/ảnh** ở `round1` (67 box / 15 ảnh) và **3,5 box/ảnh** ở `round2` (52 box / 15 ảnh), tập trung nhiều vào các đoạn phức tạp như `R03`, `R07`, `R08` có ngược sáng, bóng đổ dài, nhiều xe chồng lấp ở bãi đỗ hoặc giao lộ, và các loại xe dễ nhầm giữa `car` và `truck`. Nhờ ưu tiên đúng vùng model còn yếu, chỉ thêm 30 ảnh ở hai vòng active learning đã nâng mAP50 và F1 hiệu quả hơn hẳn 20 ảnh đầu tiên.

## 5. Giới hạn

- **Bộ test 30 ảnh từ 3 đoạn ghi (`R04`, `R05`, `R06`) giới hạn cách diễn giải kết quả như thế nào?**
  - Kích thước mẫu của hai lớp hiếm quá nhỏ: cả bộ test chỉ có **7 box `truck`** và **7 box `pedestrian`**. Chỉ cần thay đổi kết quả đúng/sai của 1–2 vật thể là AP50 của lớp đó đã biến động khoảng 0,10–0,15, kéo theo mAP50 (trung bình đều 3 lớp) dao động mạnh theo nhiễu mẫu.
  - 30 ảnh chỉ đến từ 3 đoạn ghi nên bối cảnh, thời tiết, ánh sáng và góc máy còn hẹp; điểm số cao trên bộ test này chưa đủ chứng minh model tổng quát tốt cho các điều kiện khác (ban đêm, mưa, mật độ người đi bộ cao).
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng sau **`round2`** (tổng 50 ảnh train) vì đã hoàn thành đủ hai vòng active learning chính của bài lab, xu hướng cải thiện đã thể hiện rõ (mAP50 tăng liên tục từ 0,664 → 0,680 → 0,689; số lỗi pre-label cần sửa giảm mạnh) và vẫn giữ đủ thời gian kiểm tra, phân tích báo cáo kỹ lưỡng.
  - Nếu có thêm hai giờ, tôi sẽ: (1) chạy thêm `round3` trên `selections/round3.txt` để kiểm tra điểm bão hòa; (2) ưu tiên bổ sung thêm các ảnh trong pool có chứa `truck`, `pedestrian` và các trường hợp âm khó (hard negative như người đi xe đạp, xe buýt, xe bán tải) để khắc phục sự mất cân bằng lớp; và (3) mở rộng bộ test độc lập với nhiều mẫu `truck`/`pedestrian` hơn trước khi thử nghiệm tinh chỉnh siêu tham số hoặc `yolo26s.pt`.

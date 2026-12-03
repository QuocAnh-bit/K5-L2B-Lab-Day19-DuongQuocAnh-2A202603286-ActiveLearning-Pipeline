# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (dùng thống nhất cho `baseline`, `round0`, `round1`, `round2` với cấu hình 50 epoch, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh (từ 3 đoạn ghi `R04`, `R05`, `R06`, mỗi đoạn 10 ảnh), tổng cộng **106 box** gồm **85 `car`**, **11 `truck`**, **10 `pedestrian`** (có 3 ảnh không có vật đạt ngưỡng 16 px là `d19_035.jpg`, `d19_139.jpg`, `d19_267.jpg`).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Chạy `python tools/al.py init --seed 42` để lấy ngẫu nhiên có phân tầng 20 ảnh trải đều cả 7 đoạn ghi trong pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh; `R10` 2 ảnh), đảm bảo hai ảnh cùng đoạn cách nhau ít nhất 3 giây. Lý do: giúp tập huấn luyện khởi đầu (`42 car`, `4 truck`, `6 pedestrian`) bao phủ nhiều bối cảnh đường phố, điều kiện ngược sáng/bóng râm và mật độ giao thông khác nhau thay vì tập trung vào một đoạn ghi duy nhất.
- **Quy ước tôi tự thêm khi gán nhãn:**
  - **Rơ-moóc khung lưới che phía trước xe kéo** (`d19_007.jpg`, `d19_047.jpg` ở vòng 0; `d19_051.jpg`, `d19_119.jpg` ở vòng 2): không gán rơ-moóc; chỉ gán phần cabin/đuôi xe kéo nhìn xuyên qua lưới nếu đủ rõ để xác định lớp, và bỏ hẳn rơ-moóc mũi tên công trình (`d19_137.jpg`).
  - **Ranh giới `car` và `truck` với van/pickup:** áp dụng nhất quán cho cả test và train — pickup thùng thấp tiêu chuẩn (`d19_037.jpg`, `d19_084.jpg`, `d19_184.jpg`, `d19_220.jpg`) gán `car`; van giao hàng thân kín không kính bên (`d19_024.jpg`) và pickup lắp thùng đồ nghề cao hơn cabin (`d19_070.jpg`) gán `truck`.
  - **Người đang ngồi đạp xe** (`d19_253.jpg` mép phải): bỏ hẳn, không gán `pedestrian` theo đúng guideline.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.663 | 0.816 | 0.755 | 0.784 | 0.872 | 0.360 | 0.758 |
| round0 | 20 | 0.681 | 0.837 | 0.821 | 0.829 | 0.936 | 0.414 | 0.693 |
| round1 | 35 | 0.663 | 0.848 | 0.840 | 0.844 | 0.945 | 0.392 | 0.652 |
| round2 | 50 | 0.757 | 0.844 | 0.868 | 0.856 | 0.927 | 0.612 | 0.732 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 65 / 3 / 0 / 7 / 10 | `d19_085.jpg` (độ bất định `0.9304`, 11 box): giao lộ đông xe, một xe bị người đi bộ che chia đôi khiến model tách thành 2 box rời và tạo box trùng; `d19_093.jpg`: có xe buýt bị gợi ý nhầm là `truck` và trùng box `car`/`truck` ở mép trái. |
| round2 | 15 / 15 | 30 / 1 / 1 / 6 / 6 | `d19_119.jpg` (`0.7340`) và `d19_127.jpg` (`0.6708`): có rơ-moóc khung lưới và nhiều xe chồng lấp gần ngã tư khiến model dễ sinh box thừa trên rơ-moóc; `d19_133.jpg`: ngược sáng đậm làm model bỏ sót hoàn toàn 1 xe tải thùng lớn; `d19_057.jpg`, `d19_061.jpg`: 0 box gợi ý (điểm bất định `0.5000`). |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** So với `baseline` (`mAP50 = 0.663`, `F1 = 0.784`), model sau 2 vòng active learning (`round2`, 50 ảnh train) đạt `mAP50 = 0.757` (+0.094), `Recall = 0.868` (+0.113), `Precision = 0.844` (+0.028) và `F1 = 0.856` (+0.072). Theo từng lớp: `AP50 car` tăng từ `0.872` lên `0.927` (+0.055), `AP50 truck` tăng mạnh từ `0.360` lên `0.612` (+0.252), còn `AP50 pedestrian` giảm nhẹ từ `0.758` xuống `0.732` (-0.026) dù ở ngưỡng `conf >= 0.25` số `TP pedestrian` đã tăng từ `6/10` lên `8/10`. Diễn biến qua từng vòng cho thấy ở `round1`, dù `Precision` (`0.848`), `Recall` (`0.840`), `F1` (`0.844`) và `AP50 car` (`0.945`) đều tăng, `mAP50` tạm giảm về `0.663` do 15 ảnh vòng 1 bổ sung tới `69 car` nhưng chỉ có `3 truck` và `3 pedestrian`. Đến `round2`, việc bổ sung `10 truck` và loại bỏ các box thừa trên rơ-moóc đã kéo `AP50 truck` nhảy vọt (+0.220 so với `round1`) và đưa `mAP50` lên cao nhất (`0.757`).
- **Lớp cải thiện nhiều nhất và lớp kém nhất:**
  - **Cải thiện nhiều nhất:** `truck` (+0.252 AP50 so với baseline, và giảm `FP truck` từ 9 xuống còn 3). Nguyên nhân: baseline COCO thường nhầm xe buýt, rơ-moóc hoặc pickup sang `truck` (9 FP); sau khi gán nhãn đúng guideline và bổ sung 10 box `truck` chất lượng ở `round2` (tổng 17 box `truck` trong 50 ảnh train), model học rõ hơn ranh giới `truck` so với xe buýt và pickup.
  - **Kém nhất:** `truck` vẫn là lớp có AP50 thấp nhất (`0.612` so với `0.927` của `car` và `0.732` của `pedestrian`), vì số mẫu train vẫn rất ít (17 box `truck` và 10 box `pedestrian`, so với 138 box `car`) và bộ test chỉ có 11 box `truck` nên mỗi lỗi sai đều làm tụt AP50 đáng kể.
- **Lỗi theo ID ảnh (trên `round2`, tổng `FN = 14`, `FP = 17` ở `conf >= 0.25`):**
  - **Ví dụ bỏ sót (FN):**
    - `d19_068.jpg`: bỏ sót `car` `(221, 154, 240, 170)` cao đúng `16 px`. Giả thuyết: xe ở rất xa và nằm sát ngưỡng tối thiểu 16 px trên ảnh 480×300, tín hiệu đặc trưng yếu nên confidence không vượt ngưỡng 0.25.
    - `d19_272.jpg`: bỏ sót `truck` `(340, 121, 382, 168)` ở lề phải. Giả thuyết: xe tải bị cành cây và hàng xe đỗ che phần lớn thân, chỉ lộ một mảng đầu xe nên model không đủ tự tin phát hiện.
  - **Ví dụ nhận nhầm (FP):**
    - `d19_253.jpg`: nhận nhầm `pedestrian` (conf `0.702`) tại `(441, 124, 466, 182)` — thực tế là người đang ngồi đạp xe đạp ở mép phải. Giả thuyết: trọng số COCO gốc coi người đạp xe là `person`, còn trong 50 ảnh train gần như không có ảnh người đi xe đạp làm mẫu âm để model học bỏ qua theo guideline.
    - `d19_024.jpg` (conf `0.860`, `0.775`) và `d19_070.jpg` (conf `0.468`): dự đoán đúng vị trí (`IoU` 0.88–0.90) nhưng nhầm lớp `car` thay vì `truck` trên 2 van giao hàng thân kín và 1 pickup gắn thùng chuyên dụng. Giả thuyết: hình dáng gần giống xe con/pickup và số mẫu `truck` dạng van kín trong tập train còn ít.
    - `d19_184.jpg`: nhận nhầm phần đầu xe buýt bị cắt ở mép trái `(0, 132, 26, 175)` thành `truck` (conf `0.392`) do hình khối phẳng giống xe tải thùng.
- **Ảnh model chọn khác gì so với ảnh tự chọn ở vòng 0:**
  - Ở `round0`, 20 ảnh được rải đều 7 đoạn ghi nên có nhiều khung cảnh thoáng, ít xe chồng lấp (trung bình 2.6 box/ảnh).
  - Ngược lại, ở `round1` và `round2`, chiến lược bất định chủ động gom về những khung hình "khó": giao lộ đông xe chồng lấp (`d19_085.jpg`, `d19_153.jpg`), ảnh ngược sáng hoặc bóng râm đậm (`d19_133.jpg`, `d19_129.jpg`), cảnh có xe buýt hoặc rơ-moóc khung lưới gây nhiễu (`d19_093.jpg`, `d19_119.jpg`, `d19_127.jpg` — riêng đoạn `R07` chiếm 6/15 ảnh ở vòng 2), cùng tối đa 2 ảnh 0 box mỗi vòng (`d19_057.jpg`, `d19_061.jpg`) để kiểm soát lỗi bỏ sót. Nhờ đó, độ bất định cao nhất của tập pool giảm rõ rệt từ `0.9304` (sau vòng 0) xuống `0.7340` (sau vòng 1).

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh từ ba đoạn ghi:** Bộ test chỉ gồm 30 ảnh (`R04`, `R05`, `R06`) với vỏn vẹn 11 box `truck` và 10 box `pedestrian`. Chỉ cần 1–2 box thay đổi kết quả (đặc biệt các box sát ngưỡng 16 px hoặc bị che khuất) là AP50 của `truck` và `pedestrian` đã dao động ±0.08–0.10, và kéo theo `mAP50` (trung bình đều 3 lớp) biến động mạnh ngay cả khi `F1` toàn cục tăng ổn định. Ngoài ra, 3 đoạn ghi đều là cảnh ban ngày tại đô thị/ngoại ô nắng ráo, nên chưa phản ánh được hiệu năng khi trời mưa, ban đêm hoặc đường cao tốc.
- **Điểm dừng và hướng cải thiện nếu có thêm hai giờ:** Tôi dừng ở **`round2`** (đủ 2 vòng active learning bắt buộc theo tiến độ lab, tổng 50 ảnh train và đã có bước nhảy rõ rệt lên `mAP50 = 0.757`, `F1 = 0.856`). Nếu có thêm hai giờ, tôi sẽ:
  1. Chạy tiếp **vòng 3** (`selections/round3.txt`) và ưu tiên kiểm kỹ các ảnh có `truck` (van chở hàng, xe tải thùng) và `pedestrian` để giảm mất cân bằng lớp (hiện `car` chiếm ~84% tổng số box train).
  2. Bổ sung thêm các khung hình có **xe buýt, rơ-moóc và người đi xe đạp** làm mẫu khó (hard negatives) giúp model giảm dứt điểm các lỗi FP đặc thù theo guideline như ở `d19_184.jpg` và `d19_253.jpg`.
  3. Sau khi tăng kích thước tập train, thử mở khóa một phần backbone (giảm `freeze` trên một nhánh thí nghiệm riêng) hoặc tăng độ phân giải để cải thiện khả năng phát hiện các vật nhỏ sát ngưỡng 16 px như `d19_068.jpg`.

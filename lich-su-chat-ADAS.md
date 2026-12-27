# Lịch sử chat dự án ADAS


---

**Bạn:**

Phần ADAS


Cách chia hệ thống thành các phần rõ ràng

Một phần mềm mô phỏng xe tự hành/hỗ trợ lái cơ bản thường gồm 3 khối chính:
1. Môi trường mô phỏng (Simulation): Tạo đường chạy, làn đường, xe cộ, chướng ngại vật và biển báo. Có thể dùng CARLA (3D chân thực, nặng), Gymnasium / Pygame (2D tự dựng nhanh, nhẹ), hoặc Unity ML-Agents.
2. Khối Thị giác máy tính (Perception - Computer Vision):
	• Nhận diện làn đường (Lane Detection): Dùng xử lý ảnh truyền thống (OpenCV: Canny + Hough Transform) hoặc mô hình học sâu (U-Net, LaneNet) để xác định tâm làn và độ lệch góc lái.
	• Phát hiện vật thể & biển báo (Object & Traffic Sign Detection): Dùng YOLO (v8/v11) huấn luyện trên bộ dữ liệu giao thông để nhận diện xe phía trước, chướng ngại vật, đèn đỏ và biển báo tốc độ (như 40, 50, 60 km/h).
	• Đọc giá trị biển báo (OCR / Classification): Phân loại trực tiếp từng loại biển báo qua YOLO (ví dụ class speed_limit_50) hoặc cắt vùng biển báo để phân loại riêng.
3. Khối Ra quyết định & Điều khiển (Decision & Control):
	• Thấy biển speed_limit_50 → giảm vận tốc mục tiêu xuống ≤ 50.
	• Thấy vật cản trong làn hiện tại → phanh khẩn cấp hoặc chuyển làn nếu làn bên cạnh trống.
	• Lệch tâm làn → tính góc đánh lái (PID controller) để giữ xe đi đúng làn.

Gợi ý lộ trình làm từng bước để tránh quá tải

• Giai đoạn 1 (Nhận diện từ video/ảnh): Chạy thử YOLO nhận diện xe + biển báo và OpenCV kẻ vạch làn trên video dashcam có sẵn trước khi ghép vào mô phỏng.
• Giai đoạn 2 (Mô phỏng 2D nhẹ): Dựng sa hình 2D bằng Pygame (xe đi thẳng/cong, có biển báo và chướng ngại vật ngẫu nhiên) để kiểm tra logic phản xạ của xe.
• Giai đoạn 3 (Nâng cấp 3D): Nếu muốn giao diện trực quan hơn và máy đủ cấu hình, chuyển sang CARLA hoặc Unity để lấy hình ảnh từ camera ảo gắn đầu xe đưa vào mô hình AI.
Để mình gợi ý bộ công cụ, dữ liệu biển báo (Việt Nam hay quốc tế) và kiến trúc cụ thể, bạn cho mình biết:
• Hình thức mô phỏng bạn muốn làm (môi trường 2D tự code bằng Python/Pygame, môi trường 3D như CARLA/Unity, hay xử lý trên video thực tế)
• Mức độ tự động hóa (chỉ cảnh báo trên màn hình hay xe tự động đánh lái và tăng/giảm tốc)


 


• LDW (Lane Departure Warning - Cảnh báo lệch làn): Phát hiện 2 vạch kẻ làn đường, tính độ lệch tâm xe và báo động đỏ nếu xe đè vạch mà không bật xi-nhan.
• FCW (Forward Collision Warning - Cảnh báo va chạm phía trước): Phát hiện ô tô, xe máy, người đi bộ phía trước; ước lượng khoảng cách tương đối dựa vào kích thước khung bao (bounding box) và tốc độ thu phóng để cảnh báo nguy hiểm.
• TSR (Traffic Sign Recognition - Nhận diện biển báo tốc độ): Đọc biển báo tốc độ (40, 50, 60, 80 km/h...) và so sánh với tốc độ giả lập của xe để nhắc quá tốc độ.
• Hành vi phản hồi ADAS: Thay vì tự bẻ lái 100%, hệ thống đưa ra tín hiệu cảnh báo trực quan (âm thanh, icon nhấp nháy trên HUD) hoặc tự động giảm tốc độ giả lập (ACC - Adaptive Cruise Control) khi gặp vật cản/biển giới hạn.


tôi muốn fine tune model YOLO11n để thực hiện dự án này. Cho tôi hỏi nếu tôi có các dữ liệu ngoài mà gán nhãn và bổ sung dữ liệu vẫn được đúng không


---

**Claude:**

Đúng, bạn hoàn toàn có thể tự thu thập dữ liệu ngoài, gán nhãn rồi bổ sung vào tập train, kể cả sau khi đã train xong một phiên bản. Với dự án này thì nên làm vậy, vì các bộ dữ liệu quốc tế thường thiếu biển báo Việt Nam và cảnh xe máy đông.

## Những điểm cần chú ý

**1. Gán đủ mọi class trên mọi ảnh.** Đây là lỗi dễ gặp nhất khi gộp dữ liệu. Nếu bộ A chỉ có nhãn xe, bộ B chỉ có nhãn biển báo, thì xe chưa gán nhãn trong bộ B bị coi là nền và model học cách bỏ qua xe. Có hai cách xử lý:
- **Gán bổ sung phần thiếu:** dùng YOLO11x có sẵn để tự gán nhãn xe và người, rồi sửa tay.
- **Dùng 2 model:** YOLO11n gốc cho xe và người, YOLO11n fine-tune cho biển báo. Cách này ít công gán nhãn hơn nhưng chạy chậm hơn.

**2. Thống nhất danh sách class.** ID phải giống nhau giữa các bộ, ví dụ:
```yaml
names:
  0: person
  1: car
  2: motorcycle
  3: bus
  4: truck
  5: speed_limit_40
  6: speed_limit_50
  7: speed_limit_60
  8: speed_limit_80
```
Mỗi ảnh có một file `.txt` cùng tên, mỗi dòng là `class_id x_center y_center width height`, với tọa độ chuẩn hóa về 0–1. Bạn có thể gán bằng CVAT, Label Studio hoặc Roboflow rồi xuất ra định dạng YOLO.

**3. Khi có thêm dữ liệu, train trên cả cũ lẫn mới.** Bắt đầu từ `best.pt`, nhưng đừng chỉ train trên ảnh mới, vì model dễ quên những gì đã học. Tương tự, nếu fine-tune chỉ với biển báo thì model mới sẽ không còn nhận diện xe và người như bản gốc.

**4. Chia train/val/test theo video, không theo từng frame.** Các frame liền nhau gần như giống hệt, nên chia ngẫu nhiên sẽ làm mAP cao ảo.

**5. Ưu tiên đa dạng hơn số lượng.** Nên có ảnh ngày, đêm, mưa, ngược sáng, biển ở xa và bị che. Mốc khởi đầu hợp lý là vài trăm đối tượng mỗi class, cộng thêm một ít ảnh nền không có đối tượng nào.

## Lệnh train gợi ý
```bash
yolo detect train model=yolo11n.pt data=adas.yaml epochs=100 imgsz=960 fliplr=0.0
```
- `imgsz=960` giúp bắt biển báo nhỏ ở xa. Nếu thiếu VRAM thì giảm về 640.
- `fliplr=0.0` tắt lật ngang để chữ số trên biển không bị ngược.

## YOLO11n dùng cho phần nào?

| Chức năng | Cách làm |
|---|---|
| FCW | YOLO11n và tracking (ByteTrack), ước lượng nguy cơ từ tốc độ phóng to của khung bao |
| TSR | YOLO11n fine-tune biển báo tốc độ |
| LDW | Không dùng YOLO11n detect. Bắt đầu với OpenCV, sau đó nâng lên YOLO11n-seg hoặc model làn đường riêng nếu cần |
| ACC/cảnh báo | Logic Python dựa trên kết quả của các phần trên |

Tôi khuyên bạn **bắt đầu với phương án 2 model**: bạn chỉ cần gán nhãn biển báo, còn FCW chạy được ngay với model gốc. Khi hệ thống ổn định, bạn có thể gộp thành một model để tăng tốc.

Bạn đã có sẵn dữ liệu nào chưa (ảnh hay video, khoảng bao nhiêu, đã có nhãn chưa), và máy dùng GPU gì? Có thông tin này, tôi có thể dựng cấu trúc dự án cùng script tách frame, gộp dữ liệu và train cho bạn.


---

**Bạn:**

Tôi chưa. kiểm tra cấu hình máy rồi đưa ra các bước làm phù hợp.


---

**Claude:**

Máy của bạn **không phù hợp để train, nhưng dùng được để gán nhãn, viết code và chạy demo**. Hướng hợp lý là train trên Kaggle hoặc Colab rồi tải model về máy.

| Thành phần | Hiện có | Đánh giá |
|---|---|---|
| CPU | i5-10400F, 6 nhân/12 luồng | Đủ chạy YOLO11n |
| RAM | 16 GB (đang trống 3,4 GB) | Đủ, nên đóng bớt ứng dụng khi chạy |
| GPU | AMD RX 580 | Không có CUDA. Bạn đã cài `torch-directml` nhưng Ultralytics không hỗ trợ chính thức để train |
| Ổ F | Trống 233 GB | Thoải mái |
| Python | 3.12.10 | Dùng được, chưa có Ultralytics và OpenCV |

**Nên đổi thư mục dự án:** `F:\Học\ADAS` có dấu tiếng Việt, mà `cv2.imread` trên Windows thường không đọc được đường dẫn kiểu này. Thư mục đang trống nên chuyển sang `F:\ADAS` là gọn nhất.

## Các bước làm

**Bước 1. Cài môi trường riêng**
```powershell
mkdir F:\ADAS; cd F:\ADAS
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install ultralytics openvino
```

**Bước 2. Làm FCW trước, chưa cần dữ liệu.** Lấy vài video dashcam Việt Nam, chạy YOLO11n gốc với ByteTrack để nhận diện xe và người, rồi thêm logic cảnh báo.
- *Xong khi:* video có khung bao, ID ổn định và cảnh báo khi xe trước to lên nhanh.

**Bước 3. Làm LDW bằng OpenCV** trên chính các video đó. Xi-nhan và tốc độ xe thì giả lập bằng phím bấm.

**Bước 4. Chuẩn bị dữ liệu biển báo**
- Tìm bộ có sẵn trên Roboflow Universe hoặc Kaggle, và kiểm tra giấy phép cùng chất lượng nhãn.
- Ưu tiên biển Việt Nam. Bộ GTSRB của Đức không có biển 40 và chỉ gồm ảnh cắt sẵn để phân loại.
- Tách thêm frame từ dashcam và gán nhãn bằng CVAT hoặc Label Studio.
- Bắt đầu với 4 class: 40, 50, 60, 80. Mục tiêu đầu tiên là khoảng 200–300 biển mỗi class.

**Bước 5. Train trên Kaggle (nên dùng) hoặc Colab.** Cả hai đều có GPU miễn phí nhưng giới hạn thời gian. Hãy chạy thử `epochs=3` để bắt lỗi trước, rồi mới train đủ:
```bash
yolo detect train model=yolo11n.pt data=signs.yaml epochs=100 imgsz=960 batch=16 fliplr=0.0
```
Nếu hết VRAM, giảm `batch` xuống 8.

**Bước 6. Tải `best.pt` về và tối ưu cho CPU Intel**
```powershell
.\.venv\Scripts\yolo export model=best.pt format=openvino imgsz=960
```
Sau đó đo FPS thực tế. Nếu chậm, chỉ chạy model biển báo mỗi 3–5 frame, vì biển không cần nhận diện liên tục.

**Bước 7. Ghép hệ thống:** HUD, âm thanh, nhắc quá tốc độ và ACC giả lập. Nếu cần mô phỏng thì dùng **Pygame 2D**. Nên bỏ qua CARLA vì quá nặng với máy này.

Bạn nên bắt đầu từ bước 1 và 2 để sớm có demo, rồi thu thập dữ liệu biển báo song song.

Bạn có muốn tôi tạo thư mục `F:\ADAS`, cài môi trường và viết script FCW đầu tiên không?

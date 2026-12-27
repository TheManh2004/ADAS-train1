# ADAS: cảnh báo va chạm, lệch làn và quá tốc độ

| Chức năng | File | Cách làm |
|---|---|---|
| FCW, cảnh báo va chạm | `adas/fcw.py` | YOLO11n gốc + ByteTrack, tính TTC từ tốc độ phóng to của khung bao |
| LDW, cảnh báo lệch làn | `adas/ldw.py` | OpenCV Canny + Hough |
| TSR, biển tốc độ | `adas/tsr.py` | YOLO11n bạn tự train, tự bật khi có `models/signs_best.pt` |
| Tốc độ giả lập, ACC | `adas/vehicle.py` | Logic Python |

## Cài đặt (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python tools/export_openvino.py
```

Nếu PowerShell chặn `Activate.ps1`, bỏ dòng đó và gọi thẳng `.\.venv\Scripts\python` thay cho `python`.

## Chạy

```powershell
python main.py samples/highway.mp4
python main.py samples/highway.mp4 --acc --save output/demo.mp4
python main.py 0          # webcam
```

| Phím | Tác dụng |
|---|---|
| W / S hoặc ↑ / ↓ | tăng / giảm tốc độ (khi ACC bật: tốc độ đặt) |
| A / D, ← / → hoặc bấm chuột vào mũi tên trên HUD | xi-nhan trái / phải |
| C hoặc bấm chuột vào chữ ACC | bật / tắt ACC |
| P | chụp ảnh: ảnh gốc vào `data/raw/images`, ảnh có HUD vào `output/snapshots` |
| Space | tạm dừng (vẫn bấm P được) |
| Q, Esc | thoát |

## Mô phỏng lái xe (Pygame)

Bản video chỉ cảnh báo, vì video quay sẵn không phản ứng theo người lái. Bản mô phỏng cho thấy phần **ra quyết định và điều khiển**: xe tự phanh, giữ khoảng cách, bám làn và vượt.

```powershell
python simulate.py                          # tự lái
python simulate.py --mode 1                 # lái tay
python simulate.py --theme night --rain     # đêm mưa
python simulate.py --seed 8                 # chạy lại đúng một kịch bản
```

| Phím | Tác dụng |
|---|---|
| 1 / 2 / 3 | Lái tay / Hỗ trợ lái (ACC + giữ làn) / Tự lái (thêm tự vượt) |
| ↑ ↓ hoặc W S | Ga, phanh; khi ACC bật thì đổi tốc độ đặt |
| ← → hoặc A D | Đánh lái |
| Q / E | Xi-nhan. Lái tay: báo ý định nên LDW không kêu. Giữ làn bật: xe tự chuyển làn khi làn bên trống |
| Space | Phanh gấp và tắt ACC |
| C L T B | Bật tắt ACC, giữ làn (LKA), tự chuyển làn, phanh khẩn cấp (AEB) |
| O X N | Thêm vật cản, bắt xe trước phanh gấp, cho người qua đường |
| G | Đèn pha thích ứng (AHB), chỉ có tác dụng ban đêm |
| V F R | Góc nhìn, ngày/hoàng hôn/đêm, mưa |
| P Esc M H | Chụp ảnh vào `output/sim`, tạm dừng, tắt tiếng, hướng dẫn |
| Z | Về màn hình chính |

Các nút trên bảng điều khiển đều bấm được bằng chuột.

| File | Nội dung |
|---|---|
| `sim/world.py` | Đường cong, vật lý xe (kinematic bicycle), giao thông (IDM), biển báo, vật cản |
| `sim/control.py` | FCW/AEB, LDW, điểm mù, ACC, giữ làn bằng PID, quyết định chuyển làn |
| `sim/scenarios.py` | Kịch bản dựng sẵn, đo đạc và chấm kết quả |
| `sim/render.py`, `sim/meshes.py`, `sim/hud.py`, `sim/menu.py` | Hình ảnh |

Trong mô phỏng, ADAS lấy khoảng cách và biển báo thẳng từ thế giới ảo (cảm biến hoàn hảo), không qua YOLO. Ngưỡng FCW, LDW và khoảng cách ACC dùng chung `config.yaml` với bản video.

### Màn hình bắt đầu và kịch bản

Cả bản Pygame và bản 3D đều mở bằng màn hình chọn thời tiết, chế độ lái và kịch bản. Bấm chuột, hoặc dùng mũi tên rồi Enter. Thêm `--no-menu` để vào lái tự do ngay, `--scenario person` để chạy thẳng một kịch bản.

| `--scenario` | Tình huống | Chấm đạt khi |
|---|---|---|
| `lead` | Xe trước phanh tới khi dừng hẳn | Dừng được, không va chạm |
| `person` | Người băng qua đường | Không va chạm |
| `cut_in` | Xe bên cạnh tạt đầu rồi giảm tốc | Không va chạm, luôn cách trên 1 m |
| `cut_out` | Xe tải lách đi, lộ xe chết máy | Dừng được, không va chạm |
| `drift` | Người lái buông tay, xe trôi khỏi làn | LDW có báo, xe về cách tâm làn dưới 0,35 m |
| `sign` | Đang 70 km/h gặp biển 40 | Xuống 43 km/h trong vòng 80 m sau biển |
| `overtake` | Vượt xe tải chậm khi làn trái có xe tới | Vượt xong, không va chạm |

Trên bảng kết quả, bấm **K** để chạy lại đúng tình huống đó mà không có ADAS (người lái chỉ giữ đều ga). Trong `drift`, việc tự bật giữ làn sau cảnh báo 0,8 giây là do kịch bản làm, không phải tính năng của ADAS khi lái tự do.

## Mô phỏng 3D (Panda3D)

Cùng thế giới, cùng ADAS và cùng phím bấm với bản Pygame, nhưng hình dựng bằng card đồ họa: xe và nhà 3D, đường nhựa có vân, bóng đổ, đèn đường, đèn pha, mưa. Cần card hỗ trợ OpenGL 3.3.

```powershell
python tools/fetch_assets.py                 # chỉ cần một lần, tải khoảng 58 MB
python simulate3d.py                         # tự lái, ban ngày
python simulate3d.py --theme night --rain    # đêm mưa
python simulate3d.py --size 1920x1080 --fullscreen
```

| File | Nội dung |
|---|---|
| `simulate3d.py` | Cửa sổ, bàn phím, chuột, ghép bảng điều khiển lên hình |
| `sim3d/scene.py` | Đường, nhà, cây, xe, camera, vùng đổ bóng |
| `sim3d/shaders.py` | Ánh sáng, mặt đường, bầu trời, hậu kỳ (GLSL) |
| `sim3d/baking.py`, `sim3d/geometry.py` | Gộp mô hình thành một lưới, tạo lưới |

**Đèn pha thích ứng.** Ban đêm, chạy trên 40 km/h ở đoạn không có đèn đường thì xe tự chiếu xa, nhưng tắt đúng những góc có xe khác (kiểu đèn matrix) để không gây chói. Đường luân phiên 900 m có đèn, 500 m không đèn; đoạn tối đầu tiên bắt đầu ở mét thứ 400.

**Đường ướt.** Khi mưa, một camera soi gương vẽ lại cảnh từ dưới mặt đường để tạo hình phản chiếu, nên FPS thấp hơn trời khô.

Nguồn mô hình và giấy phép: `sim3d/CREDITS.md`.

## Video mẫu

| Lệnh | Tình huống |
|---|---|
| `python main.py samples/highway.mp4` | cao tốc, dễ |
| `python main.py samples/lane_white.mp4 --horizon 0.57 --hood 0.98` | vạch trắng đứt |
| `python main.py samples/lane_yellow.mp4 --horizon 0.57 --hood 0.98` | vạch vàng |
| `python main.py samples/lane_shadow.mp4` | bóng cây, đổi màu mặt đường |
| `python main.py samples/highway_hard.mp4 --horizon 0.61 --hood 0.95` | mép nối bê tông, gầm cầu |
| `python main.py samples/mountain_curves.mp4` | đường đèo; vạch vẽ thẳng nên lệch ở khúc cua gắt |
| `python main.py samples/city_us.mp4 --horizon 0.57 --hood 0.82` | khu dân cư, xe đỗ, không có vạch làn |

## Chạy trên YouTube

1. Mở video dashcam trên YouTube và cho phát.
2. Chạy `python main.py screen`. Bạn có 3 giây để đưa trình duyệt lên trước.
3. Màn hình tối nhẹ đi: kéo chuột quanh khung video ngay trên màn hình rồi thả ra (Esc hoặc chuột phải để hủy). Chương trình in ra `--region=...` để lần sau khỏi chọn lại.
4. Bấm vào cửa sổ ADAS để nó nhận phím, rồi bấm P mỗi khi muốn chụp.

Nếu máy có hai màn hình, cửa sổ ADAS tự mở ở màn hình không có video. Nếu chỉ có một, đừng để nó che kín trình duyệt, vì trình duyệt có thể ngừng vẽ video. Mỗi lần chạy được tính là một nguồn khi chia train/val/test, nên hãy chạy lại khi đổi sang video khác. Ảnh chụp từ YouTube vẫn thuộc bản quyền của người đăng: chỉ dùng để học, đừng công khai bộ dữ liệu nếu video không có giấy phép mở.

## Chỉnh cho dashcam khác

Chỉnh trong `config.yaml`, hoặc thử nhanh bằng `--center`, `--horizon`, `--hood`. Các số là tỉ lệ 0..1 theo khung hình:

- `center_ratio`, `horizon_ratio`: vị trí ngang và dọc của điểm mà con đường thẳng chụm lại. Sai thì LDW không thấy vạch, và FCW có thể báo trễ hoặc bỏ sót.
- `hood_ratio`: mép trên của nắp capo.
- `hfov_deg`: góc nhìn ngang, ảnh hưởng tới khoảng cách ước lượng.

## Train model biển báo

1. Chép video vào `data/videos`, rồi tách ảnh:
   `python tools/extract_frames.py data/videos`
2. Gán nhãn bằng CVAT hoặc Label Studio, xuất dạng YOLO, để file `.txt` vào `data/raw/labels`.
   Thứ tự lớp phải là: 0 `speed_limit_40`, 1 `speed_limit_50`, 2 `speed_limit_60`, 3 `speed_limit_80`.
   - Gán **mọi** biển thuộc các lớp trên trong mỗi ảnh.
   - Ảnh nền không có biển: để file `.txt` rỗng.
   - Ảnh lấy từ bộ khác: đặt tên `<nguồn>__<số>.jpg` và đổi id lớp cho khớp.
3. Kiểm tra và chia tập: `python tools/prepare_dataset.py data/raw --out data/signs`
4. Nén `data/signs`, tải lên Kaggle thành Dataset, và tải `train/train_signs.py` lên notebook. Bật GPU và Internet rồi chạy:
   ```
   !pip install -q ultralytics
   !python train_signs.py --data /kaggle/input/<ten-dataset> --epochs 3   # chạy thử
   !python train_signs.py --data /kaggle/input/<ten-dataset>
   ```
   Hết VRAM thì thêm `--batch 8`. Trên Colab, giải nén vào `/content/signs` và dùng `--data /content/signs`.
5. Tải `best.pt` về, đặt thành `models/signs_best.pt`, rồi chạy lại `main.py`.
   Để nhanh hơn: `python tools/export_openvino.py models/signs_best.pt --imgsz 960`, sau đó đổi `signs.model` trong `config.yaml` thành `models/signs_best_openvino_model`.

**Bổ sung dữ liệu về sau:** thêm ảnh và nhãn mới vào `data/raw` (giữ dữ liệu cũ), chạy bước 3 với `--out data/signs_v2`, rồi train với `--weights best.pt`. Tập test được chia lại mỗi lần, nên mAP giữa hai phiên bản không so sánh trực tiếp được.

## Kiểm thử

`python -m pytest tests`

## Giới hạn

- Khoảng cách là ước lượng từ chiều cao trung bình của từng loại xe. TTC tin cậy hơn.
- LDW yếu khi vạch mờ, đường cong gắt, ban đêm hoặc trời mưa.
- ACC chỉ đổi tốc độ giả lập, video không phản ứng theo.
- Đây là dự án học tập, không dùng để hỗ trợ lái xe thật.

Video mẫu `samples/highway.mp4` lấy từ kho `udacity/CarND-Advanced-Lane-Lines`.

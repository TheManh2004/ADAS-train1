"""Xe giả lập: tốc độ, xi-nhan và ACC.

Video quay sẵn không phản ứng theo tốc độ giả lập, nên ACC ở đây minh họa
logic ra quyết định chứ không khép kín vòng điều khiển.

ACC (Adaptive Cruise Control): xe tự giữ tốc độ đặt, tự chậm lại khi có xe trước.

Ai gọi các hàm này? File main.py:
    bấm phím       -> change_speed, toggle_signal
    mỗi khung hình -> step (step gọi tiếp target_speed), rồi overspeed
"""


class SimulatedVehicle:
    # Mỗi giây tốc độ đổi bao nhiêu m/s: tăng tốc, phanh thường, phanh khẩn cấp.
    # Nhân 3.6 để đổi m/s sang km/h: 1.5 -> 5.4, 3.0 -> 10.8, 7.0 -> 25.2 km/h mỗi giây.
    ACCEL, BRAKE, EMERGENCY = 1.5, 3.0, 7.0  # m/s²

    def __init__(self, cfg):
        """Chạy một lần khi tạo xe: car = SimulatedVehicle(cfg). Đặt các giá trị ban đầu.

        cfg: phần "vehicle" trong config.yaml.
        self là chính chiếc xe đó; self.speed là tốc độ của nó, hàm nào trong class cũng dùng được.
        """
        self.cfg = cfg
        self.speed = float(cfg["start_speed"])    # tốc độ hiện tại, km/h
        self.set_speed = float(cfg["set_speed"])  # tốc độ người lái muốn ACC giữ, km/h
        self.acc = False      # ACC đang bật hay tắt
        self.signal = None    # xi-nhan: "left", "right" hoặc None (tắt)
        self.braking = False  # ACC có đang phanh không, để HUD hiển thị

    def change_speed(self, delta):
        """Phím ga: đổi tốc độ đặt khi ACC bật, đổi thẳng tốc độ khi ACC tắt.

        Nhận: delta, số km/h cần cộng (+5 khi bấm ↑, -5 khi bấm ↓).
        Đổi:  self.set_speed hoặc self.speed.
        Ví dụ (ACC tắt): 50 + 5 -> 55;  138 + 5 -> 140 vì bị chặn trên.
        """
        # min(max(x, thấp), cao) giữ x trong khoảng từ thấp đến cao.
        if self.acc:
            self.set_speed = min(max(self.set_speed + delta, 0), 120)
        else:
            self.speed = min(max(self.speed + delta, 0), 140)
            print(f"speed: {self.speed}")

    def toggle_signal(self, side):
        """Bật/tắt xi-nhan, side là "left" hoặc "right".

        Ví dụ: đang tắt, bấm trái -> "left"; bấm trái lần nữa -> None; đang trái mà bấm phải -> "right".
        """
        # Đọc là: nếu bên này đang bật thì tắt, ngược lại thì bật bên này.
        self.signal = None if self.signal == side else side

    def target_speed(self, limit, lead_distance):
        """Tính tốc độ ACC NÊN chạy (chưa đổi tốc độ xe, việc đó do step làm).

        Nhận:   limit: giới hạn trên biển báo (km/h), None nếu chưa thấy biển.
                lead_distance: khoảng cách tới xe trước (m), None nếu không có xe.
        Trả về: số NHỎ NHẤT trong ba mức: tốc độ đặt, giới hạn, tốc độ an toàn với xe trước.
        Ví dụ:  đặt 70, biển 60, xe trước cách 20 m -> (20 - 3) / 1.8 * 3.6 = 34 -> trả về 34.
        """
        target = self.set_speed if limit is None else min(self.set_speed, limit)
        if lead_distance is not None:
            # Tốc độ mà ở đó khoảng cách hiện tại vừa đúng time_gap (trừ 3 m khi dừng).
            # quãng đường / thời gian = m/s, nhân 3.6 ra km/h; max(..., 0) để không bị âm.
            target = min(target, max(lead_distance - 3, 0) / self.cfg["time_gap"] * 3.6)
        return target

    def step(self, dt, limit, lead_distance, danger):
        """Cho xe chạy thêm dt giây: ACC đưa tốc độ TỪ TỪ về tốc độ mục tiêu.

        Nhận: dt: số giây trôi qua từ khung hình trước (video 30 FPS thì khoảng 0.033).
              limit, lead_distance: như target_speed.
              danger: True khi FCW báo sắp va chạm.
        Đổi:  self.speed và self.braking.
        Ví dụ (dt = 1, mục tiêu 70): 50 -> 55.4 -> 60.8 -> 66.2 -> 70 -> 70.
        """
        self.braking = False
        if not self.acc:
            return  # ACC tắt: thoát hàm ngay, tốc độ giữ nguyên
        target = 0.0 if danger else self.target_speed(limit, lead_distance)  # nguy hiểm thì dừng hẳn
        if self.speed > target:  # đang quá nhanh: phanh
            rate = self.EMERGENCY if danger else self.BRAKE
            # max: không giảm quá mức mục tiêu
            self.speed = max(target, self.speed - rate * 3.6 * dt)
            self.braking = True
        else:  # đang chậm hơn hoặc bằng: tăng tốc
            # min: không tăng vượt mức mục tiêu
            self.speed = min(target, self.speed + self.ACCEL * 3.6 * dt)

    def overspeed(self, limit):
        """Trả về True nếu quá tốc độ, False nếu không.

        overspeed_tolerance là mức cho phép vượt nhẹ (3 km/h trong config.yaml).
        Ví dụ với biển 50: chạy 53 -> False, chạy 54 -> True. Chưa thấy biển (None) -> False.
        """
        return limit is not None and self.speed > limit + self.cfg["overspeed_tolerance"]

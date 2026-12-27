"""Đọc một vùng màn hình như một nguồn video, ví dụ YouTube đang phát trong trình duyệt."""
import ctypes
import sys
import time
import tkinter as tk

import cv2
import mss
import numpy as np


class RegionPicker:
    """Phủ lớp mờ lên màn hình thật để kéo chọn vùng, giống Snipping Tool.

    Phải tạo sau mss.MSS(): mss bật chế độ DPI theo pixel thật, nên tọa độ ở đây khớp
    với tọa độ chụp kể cả khi Windows đang phóng to 125%, 150%.
    """
    MIN_SIZE = 50

    def __init__(self, desk):
        self.desk, self.region, self.start = desk, None, None
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True, "-alpha", 0.35)
        self.root.geometry(f"{desk['width']}x{desk['height']}+{desk['left']}+{desk['top']}")
        self.canvas = tk.Canvas(self.root, bg="black", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        # Gốc tọa độ canvas là góc trên trái của mọi màn hình; chữ đặt ở màn hình chính (0, 0).
        self.canvas.create_text(self.root.winfo_screenwidth() // 2 - desk["left"], 60 - desk["top"], fill="white",
                                font=("Segoe UI", 24, "bold"),
                                text="Kéo chuột quanh khung video rồi thả ra  |  Esc hoặc chuột phải: hủy")
        self.box = self.canvas.create_rectangle(0, 0, 0, 0, outline="#00ff66", width=4, fill="white", state="hidden")
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.canvas.bind("<ButtonPress-3>", lambda e: self.root.quit())
        self.root.bind("<Escape>", lambda e: self.root.quit())

    def run(self):
        """Trả về (trái, trên, rộng, cao) theo pixel màn hình, hoặc None nếu hủy."""
        self.root.update()
        self.root.focus_force()
        self.root.mainloop()
        self.root.destroy()
        time.sleep(0.2)  # chờ lớp mờ biến mất hẳn trước khi chụp
        return self.region

    def _press(self, e):
        self.start = (e.x, e.y)
        self.canvas.itemconfigure(self.box, state="normal")
        self.canvas.coords(self.box, e.x, e.y, e.x, e.y)

    def _drag(self, e):
        if self.start:
            self.canvas.coords(self.box, *self.start, e.x, e.y)

    def _release(self, e):
        if not self.start:
            return
        clamp = lambda x, y: (min(max(x, 0), self.desk["width"]), min(max(y, 0), self.desk["height"]))
        (xa, ya), (xb, yb) = clamp(*self.start), clamp(e.x, e.y)
        self.start = None
        w, h = abs(xb - xa), abs(yb - ya)
        if w < self.MIN_SIZE or h < self.MIN_SIZE:  # bấm nhầm: cho kéo lại
            self.canvas.itemconfigure(self.box, state="hidden")
            return
        self.region = (min(xa, xb) + self.desk["left"], min(ya, yb) + self.desk["top"], w, h)
        self.root.quit()


class ScreenSource:
    """Có cùng cách dùng read()/release() với cv2.VideoCapture."""

    def __init__(self, region=None, delay=3):
        self.sct = mss.MSS()
        self.region = region or self._select(delay)

    def _select(self, delay):
        print(f"Hãy đưa cửa sổ YouTube lên trước, {delay} giây nữa màn hình sẽ tối đi để bạn kéo chọn...")
        time.sleep(delay)
        region = RegionPicker(self.sct.monitors[0]).run()  # monitors[0]: toàn bộ các màn hình
        if region is None:
            raise SystemExit("Đã hủy, chưa chọn vùng video.")
        print("Lần sau có thể dùng lại vùng này: --region=" + ",".join(map(str, region)))
        return region

    def read(self):
        left, top, width, height = self.region
        shot = self.sct.grab({"left": left, "top": top, "width": width, "height": height})
        return True, np.asarray(shot)[:, :, :3].copy()

    def release(self):
        self.sct.close()


def overlap(region, mon):
    """Diện tích phần chung giữa vùng quay (trái, trên, rộng, cao) và một màn hình."""
    left, top, width, height = region
    w = min(left + width, mon["left"] + mon["width"]) - max(left, mon["left"])
    h = min(top + height, mon["top"] + mon["height"]) - max(top, mon["top"])
    return max(w, 0) * max(h, 0)


def place_window(title, source):
    """Đưa cửa sổ HUD ra trước, ở màn hình không có video.

    Nếu vẫn phải nằm chung màn hình thì loại cửa sổ khỏi ảnh chụp để không quay lại chính
    mình (Windows 10 2004+). Khi đó Snipping Tool cũng không chụp được cửa sổ này.
    Trả về False nếu cửa sổ có thể bị quay lại.
    """
    mon = min(source.sct.monitors[1:], key=lambda m: overlap(source.region, m))
    cv2.moveWindow(title, mon["left"] + 40, mon["top"] + 40)
    cv2.setWindowProperty(title, cv2.WND_PROP_TOPMOST, 1)
    if overlap(source.region, mon) == 0:
        return True
    if sys.platform != "win32":
        return False
    user32 = ctypes.WinDLL("user32")
    user32.FindWindowW.restype = ctypes.c_void_p
    user32.SetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    hwnd = user32.FindWindowW(None, title)
    return bool(hwnd and user32.SetWindowDisplayAffinity(hwnd, 0x11))

"""Mô hình low-poly của các vật trên đường. Tọa độ cục bộ: x phải, y tới trước, z lên."""
import numpy as np


class Mesh:
    """Các khối lồi xếp theo lớp; mỗi mặt có một "vai trò" màu (body, glass, tail...)."""

    def __init__(self):
        self.verts, self.faces, self.roles, self.groups = [], [], [], []
        self.normals, self.centers = [], []
        self.parts = []  # (lớp vẽ, tâm y)

    def _begin(self, layer, y):
        self.parts.append((layer, y))
        return len(self.parts) - 1

    def _face(self, points, role, inside, group):
        points = np.asarray(points, float)
        n = np.cross(points[1] - points[0], points[2] - points[0])
        n /= np.linalg.norm(n) or 1
        center = points.mean(0)
        if n @ (center - inside) < 0:
            n = -n
        self.faces.append(list(range(len(self.verts), len(self.verts) + len(points))))
        self.verts.extend(points)
        self.roles.append(role)
        self.groups.append(group)
        self.normals.append(n)
        self.centers.append(center)

    def box(self, x, y, z, role, top=None, layer=0, roles=None):
        """Khối hộp; top=(x0, x1, y0, y1) để thu nhỏ mặt trên. roles đổi màu từng mặt."""
        (x0, x1), (y0, y1), (z0, z1) = x, y, z
        a0, a1, b0, b1 = top or (x0, x1, y0, y1)
        low = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)]
        high = [(a0, b0, z1), (a1, b0, z1), (a1, b1, z1), (a0, b1, z1)]
        inside = np.mean(low + high, 0)
        group = self._begin(layer, (y0 + y1) / 2)
        sides = {"back": (0, 1), "right": (1, 2), "front": (2, 3), "left": (3, 0)}
        roles = roles or {}
        quads = {}
        for name, (i, j) in sides.items():
            quads[name] = np.array([low[i], low[j], high[j], high[i]], float)
            self._face(quads[name], roles.get(name, role), inside, group)
        self._face(high, roles.get("top", role), inside, group)
        return group, inside, quads

    def decal(self, made, side, u, v, role):
        """Mảng màu dán lên một mặt bên; u, v là khoảng 0..1 theo chiều ngang và cao."""
        group, inside, quads = made
        a, b, c, d = quads[side]
        at = lambda p, q: (a * (1 - p) + b * p) * (1 - q) + (d * (1 - p) + c * p) * q
        self._face([at(u[0], v[0]), at(u[1], v[0]), at(u[1], v[1]), at(u[0], v[1])], role, inside, group)

    def wheel(self, made, side, y, radius):
        """Bánh xe hình bát giác áp vào hông xe."""
        group, inside, quads = made
        x = quads[side][:, 0].max() if side == "right" else quads[side][:, 0].min()
        x += 0.02 if side == "right" else -0.02
        for r, role in ((radius, "tire"), (radius * 0.55, "rim")):
            angles = np.arange(8) * np.pi / 4 + np.pi / 8
            self._face([(x, y + r * np.cos(t), radius + r * np.sin(t)) for t in angles], role, inside, group)

    def freeze(self):
        self.verts, self.normals, self.centers = map(np.array, (self.verts, self.normals, self.centers))
        self.by_group = [[] for _ in self.parts]
        for i, g in enumerate(self.groups):
            self.by_group[g].append(i)
        return self


def _lights(m, body, tail=(0.45, 0.72), head=(0.42, 0.68)):
    for u in ((0.04, 0.24), (0.76, 0.96)):
        m.decal(body, "back", u, tail, "tail")
        m.decal(body, "front", u, head, "head")
    # Nhìn từ sau, u=0 là bên trái; nhìn từ trước thì ngược lại.
    m.decal(body, "back", (0.0, 0.05), tail, "blink_left")
    m.decal(body, "back", (0.95, 1.0), tail, "blink_right")
    m.decal(body, "front", (0.95, 1.0), head, "blink_left")
    m.decal(body, "front", (0.0, 0.05), head, "blink_right")


def _car(length, width, height, suv=False):
    m, w, h = Mesh(), width / 2, length / 2
    belt = 0.95 if suv else 0.82
    m.box((-w + .1, w - .1), (-h + .15, h - .15), (0.08, 0.35), "dark")
    body = m.box((-w, w), (-h, h), (0.28, belt), "body", (-w + .06, w - .06, -h + .08, h - .18))
    m.decal(body, "back", (0.36, 0.64), (0.3, 0.55), "plate")
    m.decal(body, "back", (0.02, 0.98), (0.0, 0.2), "dark")
    m.decal(body, "front", (0.3, 0.7), (0.2, 0.62), "dark")
    m.decal(body, "front", (0.02, 0.98), (0.0, 0.14), "dark")
    _lights(m, body)
    for side in ("left", "right"):
        for y in (-h * 0.6, h * 0.62):
            m.wheel(body, side, y, 0.34 if not suv else 0.38)
    y0, y1 = (-h + .12, h * 0.38) if suv else (-h * 0.78, h * 0.36)
    cabin = m.box((-w + .1, w - .1), (y0, y1), (belt, height), "body",
                  (-w + .28, w - .28, y0 + (.3 if suv else .75), y1 - .85), layer=1)
    m.decal(cabin, "back", (0.07, 0.93), (0.1, 0.88), "glass")
    m.decal(cabin, "front", (0.05, 0.95), (0.06, 0.92), "glass")
    for side in ("left", "right"):
        m.decal(cabin, side, (0.07, 0.48), (0.1, 0.86), "glass")
        m.decal(cabin, side, (0.53, 0.93), (0.1, 0.86), "glass")
    return m.freeze()


def _truck(length, width, height):
    m, w, h = Mesh(), width / 2, length / 2
    m.box((-w + .15, w - .15), (-h + .1, h - .1), (0.25, 0.75), "dark")
    cargo = m.box((-w, w), (-h, h - 2.2), (0.75, height), "cargo", layer=1)
    m.decal(cargo, "back", (0.04, 0.485), (0.05, 0.95), "cargo2")
    m.decal(cargo, "back", (0.515, 0.96), (0.05, 0.95), "cargo2")
    for side in ("left", "right"):
        m.decal(cargo, side, (0.05, 0.95), (0.35, 0.6), "body")
        for y in (-h + 1.1, -h + 2.2, h - 1.0):
            m.wheel(cargo, side, y, 0.48)
    bumper = m.box((-w, w), (-h - .02, -h + .15), (0.5, 0.78), "dark", layer=1)
    _lights(m, bumper, (0.1, 0.9))
    cab = m.box((-w + .05, w - .05), (h - 2.0, h), (0.5, 2.6), "body",
                (-w + .12, w - .12, h - 2.0, h - .35), layer=1)
    m.decal(cab, "front", (0.08, 0.92), (0.5, 0.9), "glass")
    m.decal(cab, "front", (0.2, 0.8), (0.12, 0.34), "dark")
    _lights(m, cab, head=(0.14, 0.3))
    for side in ("left", "right"):
        m.decal(cab, side, (0.25, 0.85), (0.52, 0.88), "glass")
    return m.freeze()


def _bus(length, width, height):
    m, w, h = Mesh(), width / 2, length / 2
    m.box((-w + .1, w - .1), (-h + .1, h - .1), (0.1, 0.45), "dark")
    body = m.box((-w, w), (-h, h), (0.38, height), "body", (-w + .08, w - .08, -h + .08, h - .15), roles={"top": "cargo"})
    m.decal(body, "back", (0.12, 0.88), (0.58, 0.88), "glass")
    m.decal(body, "back", (0.3, 0.7), (0.2, 0.42), "dark")
    m.decal(body, "front", (0.05, 0.95), (0.38, 0.9), "glass")
    _lights(m, body, (0.12, 0.26), (0.1, 0.22))
    for side in ("left", "right"):
        m.decal(body, side, (0.0, 1.0), (0.3, 0.36), "cargo")
        for i in range(7):
            m.decal(body, side, (0.03 + i * 0.136, 0.145 + i * 0.136), (0.5, 0.86), "glass")
        for y in (-h * 0.6, h * 0.62):
            m.wheel(body, side, y, 0.5)
    return m.freeze()


def _moto():
    m = Mesh()
    m.box((-.07, .07), (-1.0, -.4), (0.0, 0.6), "tire")
    m.box((-.07, .07), (.4, 1.0), (0.0, 0.6), "tire")
    frame = m.box((-.17, .17), (-.85, .7), (0.38, 0.82), "body", (-.12, .12, -.8, .55))
    m.decal(frame, "back", (0.15, 0.85), (0.4, 0.85), "tail")
    m.decal(frame, "back", (-0.5, 0.1), (0.4, 0.75), "blink_left")
    m.decal(frame, "back", (0.9, 1.5), (0.4, 0.75), "blink_right")
    m.decal(frame, "front", (0.1, 0.9), (0.5, 1.0), "head")
    m.box((-.36, .36), (.45, .55), (0.92, 1.0), "dark", layer=1)
    m.box((-.24, .24), (-.45, .0), (0.78, 1.36), "shirt", (-.2, .2, -.25, .05), layer=1)
    m.box((-.14, .14), (-.24, .06), (1.36, 1.66), "helmet", (-.09, .09, -.18, .0), layer=2)
    return m.freeze()


def _person():
    m = Mesh()
    m.box((-.17, -.02), (-.1, .1), (0, .8), "pants")
    m.box((.02, .17), (-.1, .1), (0, .8), "pants")
    m.box((-.25, .25), (-.13, .13), (.78, 1.42), "shirt", layer=1)
    m.box((-.12, .12), (-.12, .12), (1.44, 1.72), "skin", layer=2, roles={"top": "dark"})
    return m.freeze()


def _barrier():
    m = Mesh()
    for x in (-1.0, 1.0):
        m.box((x - .06, x + .06), (-.35, .35), (0, 0.45), "dark")
    for z in (0.42, 0.8):
        board = m.box((-1.3, 1.3), (-.06, .06), (z, z + .28), "white", layer=1)
        for side in ("back", "front"):
            for i in range(5):
                m.decal(board, side, (i * .2 + .02, i * .2 + .11), (0, 1), "stripe")
    for x in (-1.1, 0, 1.1):
        m.box((x - .09, x + .09), (-.08, .08), (1.08, 1.25), "beacon", layer=2)
    for x in (-1.25, 0.0, 1.25):  # cọc tiêu đặt trước rào
        m.box((x - .2, x + .2), (-3.2, -2.8), (0, .05), "dark", layer=3)
        m.box((x - .14, x + .14), (-3.14, -2.86), (.05, .7), "cone", (x - .03, x + .03, -3.03, -2.97), layer=4)
    return m.freeze()


MESHES = {
    "car": _car(4.4, 1.8, 1.45), "suv": _car(4.8, 1.95, 1.8, suv=True), "truck": _truck(8.5, 2.4, 3.3),
    "bus": _bus(11.0, 2.5, 3.2), "moto": _moto(), "person": _person(), "barrier": _barrier(),
}

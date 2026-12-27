"""Tạo lưới tam giác từ mảng numpy cho Panda3D."""
import numpy as np
from panda3d.core import (Geom, GeomEnums, GeomNode, GeomTriangles, GeomVertexArrayFormat, GeomVertexData,
                          GeomVertexFormat, InternalName, NodePath)

_array = GeomVertexArrayFormat()
_array.addColumn(InternalName.getVertex(), 3, Geom.NTFloat32, Geom.CPoint)
_array.addColumn(InternalName.getNormal(), 3, Geom.NTFloat32, Geom.CNormal)
_array.addColumn(InternalName.getTexcoord(), 2, Geom.NTFloat32, Geom.CTexcoord)
_array.addColumn(InternalName.getColor(), 4, Geom.NTFloat32, Geom.COther)
FORMAT = GeomVertexFormat.registerFormat(GeomVertexFormat(_array))


def make(name, verts, normals, uvs, tris, colors=None, dynamic=False):
    """verts, normals [n,3], uvs [n,2], tris [m,3], colors [n,4] -> NodePath."""
    n = len(verts)
    data = np.empty((n, 12), np.float32)
    data[:, :3], data[:, 3:6], data[:, 6:8] = verts, normals, uvs
    data[:, 8:] = 1.0 if colors is None else colors
    usage = Geom.UHDynamic if dynamic else Geom.UHStatic
    vdata = GeomVertexData(name, FORMAT, usage)
    vdata.uncleanSetNumRows(n)
    memoryview(vdata.modifyArray(0)).cast("B")[:] = data.tobytes()
    prim = GeomTriangles(usage)
    prim.setIndexType(GeomEnums.NTUint32)
    index = np.asarray(tris, np.uint32).ravel()
    array = prim.modifyVertices()
    array.uncleanSetNumRows(len(index))
    memoryview(array).cast("B")[:] = index.tobytes()
    geom = Geom(vdata)
    geom.addPrimitive(prim)
    node = GeomNode(name)
    node.addGeom(geom)
    return NodePath(node)


def grid_triangles(rows, cols):
    """Tam giác cho lưới rows x cols; cột tăng sang phải, hàng tăng tới trước thì mặt hướng lên."""
    a = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)).ravel()
    return np.concatenate([np.stack([a, a + 1, a + cols + 1], 1), np.stack([a, a + cols + 1, a + cols], 1)])


def normals_of(points):
    """Pháp tuyến của lưới điểm [hàng, cột, 3]."""
    n = np.cross(np.gradient(points, axis=1), np.gradient(points, axis=0))
    return n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)


class Builder:
    """Gom nhiều khối đơn giản có màu riêng thành một lưới."""

    def __init__(self):
        self.v, self.n, self.c, self.t, self.count = [], [], [], [], 0

    def quad(self, pts, color, normal=None):
        pts = np.asarray(pts, float)
        if normal is None:
            normal = np.cross(pts[1] - pts[0], pts[2] - pts[0])
            normal = normal / (np.linalg.norm(normal) or 1)
        self.v.append(pts)
        self.n.append(np.tile(normal, (len(pts), 1)) if np.ndim(normal) == 1 else normal)
        self.c.append(np.tile([*color, 1.0][:4], (len(pts), 1)))
        for i in range(1, len(pts) - 1):
            self.t.append((self.count, self.count + i, self.count + i + 1))
        self.count += len(pts)

    def box(self, low, high, color, top=None):
        """Hộp từ góc low tới high; top=(x0,x1,y0,y1) để thu mặt trên."""
        (x0, y0, z0), (x1, y1, z1) = low, high
        a0, a1, b0, b1 = top or (x0, x1, y0, y1)
        l = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)]
        h = [(a0, b0, z1), (a1, b0, z1), (a1, b1, z1), (a0, b1, z1)]
        for i in range(4):
            j = (i + 1) % 4
            self.quad([l[i], l[j], h[j], h[i]], color)
        self.quad(h, color)
        self.quad(l[::-1], color)

    def tube(self, a, b, r0, r1, color, sides=12, caps=True):
        """Ống tròn thuôn từ a tới b."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        axis = (b - a) / np.linalg.norm(b - a)
        u = np.cross(axis, (0, 0, 1) if abs(axis[2]) < 0.9 else (1, 0, 0))
        u /= np.linalg.norm(u)
        w = np.cross(axis, u)
        ring = [u * np.cos(t) + w * np.sin(t) for t in np.linspace(0, 2 * np.pi, sides + 1)]
        for p, q in zip(ring, ring[1:]):
            self.quad([a + p * r0, a + q * r0, b + q * r1, b + p * r1], color, np.array([p, q, q, p]))
        if caps:
            self.quad([b + p * r1 for p in ring[:-1]], color, axis)
            self.quad([a + p * r0 for p in ring[:-1]][::-1], color, -axis)

    def ball(self, center, radius, color, rows=7, cols=12):
        c, r = np.asarray(center, float), np.asarray(radius, float) * np.ones(3)
        p = lambda i, j: np.array([np.sin(np.pi * i / rows) * np.cos(2 * np.pi * j / cols),
                                   np.sin(np.pi * i / rows) * np.sin(2 * np.pi * j / cols), np.cos(np.pi * i / rows)])
        for i in range(rows):
            for j in range(cols):
                k = np.array([p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)])
                self.quad(c + k * r, color, k)

    def build(self, name):
        v = np.concatenate(self.v)
        return make(name, v, np.concatenate(self.n), v[:, :2], self.t, np.concatenate(self.c))

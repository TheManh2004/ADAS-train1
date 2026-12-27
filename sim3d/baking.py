"""Gộp mô hình nhiều vật liệu thành một lưới để CPU chỉ ra lệnh vẽ một lần cho mỗi vật.

Mỗi đỉnh mang theo màu và 'surface' = (lớp ảnh, độ nhám, độ kim loại, bộ phận + lớp sơn bóng).
Mọi ảnh vân dùng chung một mảng texture 256x256.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from panda3d.core import (Geom, GeomEnums, GeomNode, GeomTriangles, GeomVertexArrayFormat, GeomVertexData, GeomVertexFormat,
                          InternalName, MaterialAttrib, NodePath, SamplerState, Texture, TextureAttrib)

HEADLIGHT, TAILLIGHT = 1, 2
LAYER = 256


def _format(texcoord, surface):
    a = GeomVertexArrayFormat()
    a.addColumn(InternalName.getVertex(), 3, Geom.NTFloat32, Geom.CPoint)
    a.addColumn(InternalName.getNormal(), 3, Geom.NTFloat32, Geom.CNormal)
    a.addColumn(texcoord, 2, Geom.NTFloat32, Geom.CTexcoord)
    if surface:
        a.addColumn(InternalName.getColor(), 4, Geom.NTFloat32, Geom.COther)
        a.addColumn(InternalName.make("surface"), 4, Geom.NTFloat32, Geom.COther)
    return GeomVertexFormat.registerFormat(GeomVertexFormat(a))


FORMAT = _format(InternalName.getTexcoord(), True)


@dataclass
class Mesh:
    data: np.ndarray   # [n, 16]: vị trí, pháp tuyến, uv, màu, surface
    index: np.ndarray  # [m] uint32

    def moved(self, scale=1.0, angle=0.0, offset=(0, 0, 0)):
        """Bản sao đã co giãn, xoay quanh trục đứng (radian) rồi dời."""
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], np.float32)
        data = self.data.copy()
        data[:, :3] = data[:, :3] @ rot * scale + np.asarray(offset, np.float32)
        data[:, 3:6] = data[:, 3:6] @ rot
        return Mesh(data, self.index)

    @property
    def bounds(self):
        return self.data[:, :3].min(0), self.data[:, :3].max(0)

    def stretch(self, size):
        """Ép về đúng kích thước (rộng, dài, cao), tâm ở gốc, đáy chạm đất."""
        low, high = self.bounds
        scale = np.asarray(size, np.float32) / (high - low)
        self.data[:, :3] = (self.data[:, :3] - [(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]]) * scale
        n = self.data[:, 3:6] / scale
        self.data[:, 3:6] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        return self

    def node(self, name):
        vdata = GeomVertexData(name, FORMAT, Geom.UHStatic)
        vdata.uncleanSetNumRows(len(self.data))
        memoryview(vdata.modifyArray(0)).cast("B")[:] = self.data.astype(np.float32).tobytes()
        prim = GeomTriangles(Geom.UHStatic)
        prim.setIndexType(GeomEnums.NTUint32)
        array = prim.modifyVertices()
        array.uncleanSetNumRows(len(self.index))
        memoryview(array).cast("B")[:] = self.index.astype(np.uint32).tobytes()
        geom = Geom(vdata)
        geom.addPrimitive(prim)
        node = GeomNode(name)
        node.addGeom(geom)
        return NodePath(node)


def merge(meshes):
    counts = np.cumsum([0] + [len(m.data) for m in meshes])
    return Mesh(np.concatenate([m.data for m in meshes]), np.concatenate([m.index + c for m, c in zip(meshes, counts)]))


class Baker:
    def __init__(self):
        self.layers = [np.full((LAYER, LAYER, 3), 255, np.uint8)]  # lớp 0: trắng, cho vật liệu không có ảnh
        self.known = {}

    def _layer(self, tex):
        if tex is None:
            return 0
        key = (tex.getFullpath().getFullpath(), tex.getName(), bytes(tex.getRamImageAs("BGR"))[:4096])
        if key not in self.known:
            image = np.frombuffer(bytes(tex.getRamImageAs("BGR")), np.uint8).reshape(tex.getYSize(), tex.getXSize(), 3)
            self.known[key] = len(self.layers)
            self.layers.append(cv2.resize(image, (LAYER, LAYER), interpolation=cv2.INTER_AREA if len(image) > LAYER else cv2.INTER_LINEAR))
        return self.known[key]

    def texture(self):
        tex = Texture("surfaces")
        tex.setup2dTextureArray(LAYER, LAYER, len(self.layers), Texture.TUnsignedByte, Texture.FSrgb)
        tex.setRamImage(np.stack(self.layers).tobytes())
        tex.setMinfilter(SamplerState.FT_linear_mipmap_linear)
        tex.setMagfilter(SamplerState.FT_linear)
        tex.setAnisotropicDegree(4)
        return tex

    def mesh(self, model, look, root=None):
        """look(tên nút, tên vật liệu, màu, nhám, kim loại) -> (màu, nhám, kim loại, lớp bóng, bộ phận), None để bỏ."""
        out = []
        for path in model.findAllMatches("**/+GeomNode"):
            node = path.node()
            m = path.getMat(root or model)
            mat = np.array([[m.getCell(r, c) for c in range(4)] for r in range(4)])
            for i in range(node.getNumGeoms()):
                state = path.getNetState().compose(node.getGeomState(i))
                material = state.getAttrib(MaterialAttrib)
                material = material.getMaterial() if material else None
                stages = state.getAttrib(TextureAttrib)
                stage = stages.getOnStage(0) if stages and stages.getNumOnStages() else None
                name = material.getName() if material else ""
                color = np.array(material.getBaseColor())[:3] if material else np.ones(3)
                result = look(path.getName(), name, color, material.getRoughness() if material else 1.0,
                              material.getMetallic() if material else 0.0)
                if result is None:
                    continue
                color, rough, metal, coat, part = result
                geom = node.getGeom(i).decompose()
                if not geom.getNumPrimitives():
                    continue
                source = geom.getVertexData()
                texcoord = stage.getTexcoordName() if stage else InternalName.getTexcoord()
                plain = np.frombuffer(bytes(memoryview(source.convertTo(_format(texcoord, False)).getArray(0)).cast("B")),
                                      np.float32).reshape(-1, 8)
                data = np.empty((len(plain), 16), np.float32)
                data[:, :3] = plain[:, :3] @ mat[:3, :3] + mat[3, :3]
                n = plain[:, 3:6] @ np.linalg.inv(mat[:3, :3]).T
                data[:, 3:6] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
                data[:, 6:8] = plain[:, 6:8]
                data[:, 8:12] = (*color, 1.0)
                data[:, 12:] = (self._layer(stages.getOnTexture(stage) if stage else None), rough, metal, part + min(coat, .99))
                index = []
                for k in range(geom.getNumPrimitives()):
                    prim = geom.getPrimitive(k)
                    index.append(np.array(prim.getVertexList(), np.uint32))
                index = np.concatenate(index)
                if np.linalg.det(mat[:3, :3]) < 0:
                    index = index.reshape(-1, 3)[:, ::-1].ravel()
                out.append(Mesh(data, index))
        return merge(out)

"""Dựng cảnh 3D theo trạng thái của sim.world.World và đồng bộ mỗi khung hình."""
import math
import random
import zlib
from pathlib import Path

import cv2
import gltf
import numpy as np
from direct.filter.FilterManager import FilterManager
from panda3d.core import (AntialiasAttrib, Camera, CardMaker, ColorBlendAttrib, FrameBufferProperties, GraphicsOutput,
                          LVecBase4f, NodePath, OmniBoundingVolume, OrthographicLens, PTA_float, PTA_int,
                          PTA_LMatrix4f, PTA_LVecBase2f, PTA_LVecBase3f, PTA_LVecBase4f,
                          SamplerState, Shader, Texture, TransparencyAttrib, Vec3, WindowProperties, GraphicsPipe)

from sim.world import EDGE, KINDS, LANE_W, LANES, MEDIAN, SHOULDER

from . import shaders as gl
from .baking import HEADLIGHT, TAILLIGHT, Baker, Mesh, merge
from .geometry import Builder, grid_triangles, make, normals_of

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "3d"
TREES = Path(__file__).resolve().parent / "trees"
CHUNK = 60.0
OPP_IN, OPP_OUT = -(EDGE + MEDIAN), -(EDGE + MEDIAN + LANES * LANE_W)
LAMP_GAP, LAMP_D = 42.0, -EDGE - MEDIAN / 2

# sun: hướng (độ, tính từ hướng xe lúc xuất phát, và độ cao), màu, cường độ
THEMES = {
    "day": dict(name="Ban ngày", sky="day", gain=1.0, sun=(-48, 46), sun_col=(1.0, 0.94, 0.84), power=4.6, night=0.0,
                fog=(0.62, 0.74, 0.88), density=0.0016, exposure=0.80, haze=9.0),
    "sunset": dict(name="Hoàng hôn", sky="sunset", gain=0.85, sun=(24, 9), sun_col=(1.0, 0.56, 0.28), power=4.2, night=0.35,
                   fog=(0.80, 0.52, 0.38), density=0.0022, exposure=0.72, haze=8.0),
    "night": dict(name="Ban đêm", sky="night", gain=0.10, sun=(-60, 40), sun_col=(0.45, 0.58, 1.0), power=0.10, night=1.0,
                  fog=(0.012, 0.018, 0.034), density=0.0030, exposure=1.25, haze=10.0),
}
# lùi, cao, nhìn tới trước bao xa, độ cao điểm nhìn, góc mở ngang
VIEWS = [("Sau xe", (10.4, 3.2, 11.0, -0.1, 62)), ("Camera hành trình", (-0.35, 1.28, 30.0, 0.75, 72)),
         ("Từ trên xuống", (-9.0, 62.0, -8.99, 0.0, 62))]


def shader(vert, frag):
    return Shader.make(Shader.SL_GLSL, vert, frag)


def load_texture(path, srgb=False):
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    return to_texture(image, path.stem, srgb)


def to_texture(image, name, srgb=False, wrap=SamplerState.WM_repeat):
    """Mảng BGR/BGRA uint8 hoặc BGR float32 -> Texture có mipmap."""
    tex = Texture(name)
    h, w = image.shape[:2]
    channels = image.shape[2]
    if image.dtype == np.float32:
        tex.setup2dTexture(w, h, Texture.TFloat, Texture.FRgb16)
    else:
        fmt = (Texture.FSrgbAlpha if srgb else Texture.FRgba) if channels == 4 else (Texture.FSrgb if srgb else Texture.FRgb)
        tex.setup2dTexture(w, h, Texture.TUnsignedByte, fmt)
    tex.setRamImage(np.ascontiguousarray(image[::-1]).tobytes())
    tex.setMinfilter(SamplerState.FT_linear_mipmap_linear)
    tex.setMagfilter(SamplerState.FT_linear)
    tex.setAnisotropicDegree(8)
    tex.setWrapU(wrap)
    tex.setWrapV(wrap)
    return tex


class Sky:
    """Ảnh bầu trời HDR: dùng làm nền, ánh sáng môi trường và phản chiếu."""

    def __init__(self, name):
        if name == "night":
            raw = self._night()
        else:
            raw = cv2.imdecode(np.fromfile(str(ASSETS / "sky" / f"{name}.hdr"), np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32)
            raw = cv2.resize(raw, (2048, 1024), interpolation=cv2.INTER_AREA)
        h, w = raw.shape[:2]
        lum = cv2.GaussianBlur(raw.max(2), (0, 0), 5)
        lum[h // 2:] = 0
        self.sun_u = (np.unravel_index(lum.argmax(), lum.shape)[1] + 0.5) / w
        raw[h // 2 + 8:] = raw[h // 2 + 8:] * 0.25 + raw[h // 2 - 40:h // 2].mean((0, 1)) * 0.2  # nửa dưới coi như mặt đất
        level = np.median(raw[:h // 2])
        clamped = np.minimum(raw, max(level * 14, 1e-3))  # mặt trời đã có nguồn sáng riêng
        gain = 0.55 / max(float(clamped[:h // 2].mean()), 1e-4)
        self.map = to_texture(clamped * gain, name)
        self.map.setWrapV(SamplerState.WM_clamp)
        self.diffuse = to_texture(self._irradiance(cv2.resize(clamped * gain, (64, 32), interpolation=cv2.INTER_AREA)), name + "-diffuse")
        self.diffuse.setWrapV(SamplerState.WM_clamp)
        self.diffuse.setMinfilter(SamplerState.FT_linear)

    @staticmethod
    def _night():
        """Trời đêm thành phố: xanh thẫm, chân trời hắt sáng, sao và trăng (BGR)."""
        h, w = 1024, 2048
        up = np.clip(1 - np.arange(h) / (h / 2), 0, 1)[:, None, None]  # 0 ở chân trời, 1 ở đỉnh
        top, low = np.array([0.42, 0.20, 0.12]), np.array([0.75, 0.62, 0.60])
        sky = np.tile(top * up ** 0.5 + low * (1 - up) ** 5, (1, w, 1))
        rng = np.random.default_rng(3)
        cloud = sum(cv2.resize(rng.random((4 * 2 ** i, 8 * 2 ** i)), (w, h), interpolation=cv2.INTER_CUBIC) / 2 ** i for i in range(6))
        sky *= (0.55 + 0.9 * np.clip(cloud - 0.75, 0, 1))[..., None]
        y = (np.arccos(rng.random(1500)) / math.pi * h).astype(int).clip(0, h // 2 - 40)
        sky[y, rng.integers(0, w, 1500)] += (rng.random((1500, 1)) ** 4 * 9 + 0.4) * np.array([1.0, 0.93, 0.85])
        disc = np.zeros((h, w), np.float32)
        cv2.circle(disc, (1150, 330), 13, 1.0, -1, cv2.LINE_AA)
        sky += disc[..., None] * np.array([5.0, 5.6, 6.0]) + cv2.GaussianBlur(disc, (0, 0), 45)[..., None] * np.array([5.0, 4.0, 3.4])
        return sky.astype(np.float32)

    @staticmethod
    def _irradiance(env):
        h, w = env.shape[:2]
        el = (0.5 - (np.arange(h) + 0.5) / h) * math.pi
        az = ((np.arange(w) + 0.5) / w - 0.5) * 2 * math.pi
        d = np.stack([np.cos(el)[:, None] * np.sin(az), np.cos(el)[:, None] * np.cos(az), np.tile(np.sin(el)[:, None], w)], -1).reshape(-1, 3)
        weight = np.tile(np.cos(el)[:, None], w).ravel() * (math.pi / h) * (2 * math.pi / w)
        return ((np.maximum(d @ d.T, 0) * weight) @ env.reshape(-1, 3) / math.pi).reshape(h, w, 3).astype(np.float32)


class Models:
    """Nạp mô hình, gộp lưới và chuẩn hóa: đầu xe về +Y, đúng kích thước trong sim.world.KINDS."""

    def __init__(self):
        self.shader = shader(gl.SCENE_VERT, gl.MODEL_FRAG)
        self.baker = Baker()
        cars = [self._street_car(p) for p in sorted((ASSETS / "vehicles").glob("street_*.glb"))]
        taxi, bus, truck, tanker = (self._load(ASSETS / "vehicles" / f"{n}.glb") for n in ("taxi", "onibus", "caminhao", "caminhao_pipa"))
        ego = self._ego()
        self.buildings = [self._building(p) for p in sorted((ASSETS / "buildings").glob("*.glb"))]
        meshes = {"car": [self._fit(m, "car") for m in cars] + [self._city(taxi, "car")],
                  "suv": [self._fit(m, "suv") for m in cars[-2:]],
                  "truck": [self._city(truck, "truck"), self._city(tanker, "truck")], "bus": [self._city(bus, "bus")]}
        self.baked = NodePath("baked")
        self.baked.setShader(shader(gl.BAKED_VERT, gl.BAKED_FRAG))
        self.baked.setShaderInput("surfaces", self.baker.texture())
        self.baked.setShaderInput("lights", LVecBase4f(0, 0, 0, 0))
        self.baked.setShaderInput("windows", 1.6)
        self.kinds = {kind: [self.baked_node(m, kind) for m in group] for kind, group in meshes.items()}
        self.kinds |= {"moto": [self._moto(i) for i in range(4)], "barrier": [self._barrier()],
                       "person": [self._person(i) for i in range(3)]}
        self.ego = NodePath("ego")
        for name, (mesh, pivot) in ego.items():
            node = self.baked_node(mesh, name)
            node.setPos(*pivot)
            node.reparentTo(self.ego)

    def baked_node(self, mesh, name):
        node = mesh.node(name)
        node.setState(self.baked.getState())
        return node

    @staticmethod
    def _load(path):
        return NodePath(gltf.load_model(str(path)))

    @staticmethod
    def _fit(mesh, kind):
        length, width, height = KINDS[kind][:3]
        return Mesh(mesh.data.copy(), mesh.index).stretch((width * 1.06, length, height))

    def _street_car(self, path):
        def look(node, material, color, rough, metal):
            if material in ("Shadow", "Headliner", "Seat"):  # kính tối nên không thấy nội thất
                return None
            part = {"Headlights": HEADLIGHT, "Taillights": TAILLIGHT}.get(material, 0)
            if material == "Glass":
                return (0.012, 0.014, 0.017), 0.06, 0.0, 0.9, 0
            if material == "Chrome":
                return color, 0.2, 1.0, 0.0, 0
            return color, 0.75 if material in ("Wheel", "Housing", "Black") else 0.35, 0.0, 0.7 if material == "Body" else 0.0, part
        return self.baker.mesh(self._load(path), look).moved(angle=math.pi)

    def _city(self, model, kind):
        for wheel in model.findAllMatches("**/roda_*"):  # bánh gốc lồi hẳn ra ngoài thân
            wheel.setX(model, wheel.getX(model) * 0.9)

        def look(node, material, color, rough, metal):
            if material.startswith("vidro"):
                return color * 0.12, 0.06, 0.0, 0.9, 0
            if material == "vermelho":
                return color, 0.4, 0.0, 0.3, TAILLIGHT
            return color, max(rough, 0.35), 0.0 if metal < 0.5 else metal, 0.45 if metal and metal < 0.5 else 0.0, 0
        return self._fit(self.baker.mesh(model, look), kind)

    def _building(self, path):
        def look(node, material, color, rough, metal):
            return color, rough, metal, 0.0, 3 if material.startswith("vidro") else 0
        return self.baker.mesh(self._load(path), look).moved(scale=15.0 / 1.9)

    def _ego(self):
        """Thân xe và bốn bánh tách riêng để bánh quay được: {tên: (lưới, tâm)}."""
        model = self._load(ASSETS / "vehicles" / "ego.glb")
        model.setH(180)
        root = NodePath("ego")
        model.reparentTo(root)
        low, high = model.getTightBounds(root)
        model.setScale(KINDS["car"][0] / (high.y - low.y))  # giữ nguyên tỉ lệ dáng xe
        low, high = model.getTightBounds(root)
        model.setPos(0, -(low.y + high.y) / 2, -low.z)

        def look(node, material, color, rough, metal):
            if material.startswith(("Interior", "Panel", "Floor", "Dash")):
                return None
            if material.startswith("Paint 1"):
                return (0.02, 0.23, 0.33), 0.28, 1.0, 0.95, 0
            if material == "Glass":
                return (0.01, 0.013, 0.017), 0.05, 0.0, 0.95, 0
            part = {"Headlight": HEADLIGHT, "Brakelight": TAILLIGHT}.get(material, 0)
            return color, rough, metal, 0.8 if material.startswith("Paint 2") else 0.0, part
        parts = {}
        for name in ("WheelFrontL", "WheelFrontR", "WheelRearL", "WheelRearR"):
            wheel = model.find(f"**/{name}")
            pivot = wheel.getPos(root)
            wheel.wrtReparentTo(root)
            mesh = self.baker.mesh(wheel, look, root)
            mesh.data[:, :3] -= np.array(pivot, np.float32)
            parts[name] = mesh, pivot
            wheel.removeNode()
        parts["body"] = self.baker.mesh(model, look, root), (0, 0, 0)
        return parts

    def _moto(self, i):
        shirt = ((0.55, 0.08, 0.07), (0.1, 0.2, 0.5), (0.75, 0.75, 0.72), (0.12, 0.3, 0.2))[i]
        body = ((0.5, 0.02, 0.02), (0.03, 0.03, 0.035), (0.05, 0.15, 0.45), (0.6, 0.6, 0.62))[i]
        b, dark, metal, skin = Builder(), (0.015, 0.015, 0.017), (0.35, 0.35, 0.37), (0.55, 0.36, 0.25)
        for y in (-0.62, 0.64):
            b.tube((-.055, y, .3), (.055, y, .3), .3, .3, dark, 20)
            b.tube((-.06, y, .3), (.06, y, .3), .17, .17, metal, 14)
        b.box((-.11, -.75, .5), (.11, .05, .78), body, (-.09, .09, -.8, 0))          # đuôi và yên
        b.box((-.13, -.72, .77), (.13, .02, .84), dark)
        b.box((-.1, -.1, .28), (.1, .32, .42), body)                                   # sàn để chân
        b.box((-.17, .28, .3), (.17, .42, .98), body, (-.1, .1, .36, .46))             # yếm
        b.tube((0, .64, .3), (0, .42, 1.0), .035, .035, metal, 8)
        b.tube((-.33, .38, 1.04), (.33, .38, 1.04), .022, .022, dark, 8)
        b.tube((0, .45, .86), (0, .53, .86), .085, .085, (0.9, 0.9, 0.85), 12)         # đèn trước
        b.box((-.08, -.84, .62), (.08, -.79, .72), (0.45, 0.01, 0.01))
        for x in (-1, 1):
            b.tube((x * .1, -.28, .88), (x * .14, .14, .82), .085, .07, (0.05, 0.06, 0.1), 10)  # đùi, cẳng chân
            b.tube((x * .14, .14, .82), (x * .13, .12, .42), .065, .05, (0.05, 0.06, 0.1), 10)
            b.box((x * .13 - .05, .05, .41), (x * .13 + .05, .28, .49), dark)
            b.tube((x * .2, -.2, 1.32), (x * .27, .08, 1.1), .055, .045, shirt, 10)
            b.tube((x * .27, .08, 1.1), (x * .3, .36, 1.06), .042, .035, skin, 10)
        b.tube((0, -.3, .84), (0, -.22, 1.2), .15, .19, shirt, 14)
        b.ball((0, -.21, 1.25), (.21, .13, .14), shirt)
        b.tube((0, -.18, 1.34), (0, -.16, 1.44), .05, .05, skin, 8)
        b.ball((0, -.15, 1.53), (.125, .145, .13), body)
        b.ball((0, -.1, 1.49), (.1, .11, .09), (0.02, 0.02, 0.025))
        root = NodePath("moto")
        self._primitive(b.build("moto")).reparentTo(root)
        return root

    def _person(self, i):
        shirt = ((0.6, 0.12, 0.08), (0.12, 0.3, 0.55), (0.7, 0.62, 0.2))[i]
        skin, pants, dark = (0.55, 0.36, 0.25), (0.05, 0.07, 0.13), (0.02, 0.02, 0.02)
        root = NodePath("person")
        torso = Builder()
        torso.tube((0, 0, .88), (0, 0, 1.3), .14, .185, shirt, 14)
        torso.ball((0, 0, 1.32), (.21, .13, .13), shirt)
        torso.tube((0, 0, 1.4), (0, 0, 1.5), .05, .05, skin, 8)
        torso.ball((0, 0.01, 1.59), (.09, .105, .125), skin)
        torso.ball((0, -.015, 1.63), (.1, .11, .11), dark)
        self._primitive(torso.build("torso")).reparentTo(root)
        for x, name in ((-1, "L"), (1, "R")):
            leg = Builder()
            leg.tube((0, 0, 0), (0, 0, -.42), .085, .065, pants, 10)
            leg.tube((0, 0, -.42), (0, 0, -.82), .062, .045, pants, 10)
            leg.box((-.045, -.08, -.9), (.045, .17, -.81), dark)
            node = self._primitive(leg.build("leg"))
            node.setName(f"leg{name}")
            node.setPos(x * .09, 0, .9)
            node.reparentTo(root)
            arm = Builder()
            arm.tube((0, 0, 0), (0, 0, -.28), .055, .045, shirt, 10)
            arm.tube((0, 0, -.28), (0, .05, -.56), .04, .032, skin, 10)
            node = self._primitive(arm.build("arm"))
            node.setName(f"arm{name}")
            node.setPos(x * .235, 0, 1.36)
            node.reparentTo(root)
        return root

    def _barrier(self):
        b, white, red = Builder(), (0.8, 0.8, 0.8), (0.65, 0.03, 0.02)
        for x in (-1.0, 1.0):
            b.box((x - .04, -.4, 0), (x + .04, .4, .06), (0.05, 0.05, 0.05))
            b.box((x - .04, -.04, 0), (x + .04, .04, 1.1), (0.4, 0.4, 0.42))
        for z in (0.35, 0.78):
            for i in range(10):
                x = -1.3 + i * 0.26
                b.box((x, -.06, z), (x + .26, -.03, z + .24), red if i % 2 else white)
        for x in (-1.25, 0.0, 1.25):
            b.box((x - .2, -3.2, 0), (x + .2, -2.8, .04), (0.03, 0.03, 0.03))
            for z0, z1, color in ((.04, .28, (0.85, 0.16, 0.02)), (.28, .42, white), (.42, .72, (0.85, 0.16, 0.02))):
                r = lambda z: .15 * (1 - z / .85)
                b.tube((x, -3, z0), (x, -3, z1), r(z0), r(z1), color, 14)
        root = NodePath("barrier")
        self._primitive(b.build("barrier")).reparentTo(root)
        return root

    def _primitive(self, node):
        node.setShader(self.shader)
        node.setShaderInput("look", LVecBase4f(0.55, 0.1, 0, 0))
        return node


class Scene:
    def __init__(self, base, size=(1280, 720), hud_size=(1280, 720)):
        self.base, self.hud_size = base, hud_size
        self.render = base.render
        self.theme_name, self.rain = "day", False
        self.view, self.boxes = 0, {}
        self.nodes, self.chunks = {}, {}
        self.wheel, self.wet = 0.0, 0.0
        self.applied = self.top = self.building = None
        self.camera = np.array(VIEWS[0][1], float)
        self.yaw = None
        self.skies, self.world = {}, None
        self.models = Models()
        self._materials()
        self._shadow_camera()
        self._sky_dome()
        self._dynamic()
        self._mirror_camera()
        self._post()

    @property
    def cam(self):
        return self  # SimHud đọc renderer.cam.view

    @property
    def theme(self):
        return THEMES[self.theme_name]

    # ---------- chuẩn bị ----------
    def _materials(self):
        textures = {f"{n}_{k}": load_texture(ASSETS / "textures" / f"{n}_{k}.jpg", srgb=k == "color")
                    for n in ("asphalt", "grass", "concrete") for k in ("color", "normal", "arm")}

        def surface(name, frag, **inputs):
            node = NodePath(name)
            node.setShader(shader(gl.SCENE_VERT, frag))
            for key in ("color", "normal", "arm"):
                node.setShaderInput(f"tex_{key}", textures[f"{inputs['texture']}_{key}"])
            return node

        self.road_state = surface("road", gl.ROAD_FRAG, texture="asphalt")
        self.road_state.setShaderInput("road", LVecBase4f(EDGE, LANE_W, MEDIAN, SHOULDER))
        self.grass_state = surface("grass", gl.GROUND_FRAG, texture="grass")
        self.grass_state.setShaderInput("tile", LVecBase4f(1 / 7.0, 1, 0.8, 0))
        self.concrete_state = surface("concrete", gl.GROUND_FRAG, texture="concrete")
        self.concrete_state.setShaderInput("tile", LVecBase4f(1 / 2.5, 0, 0.9, 0))
        self.tree_state = NodePath("tree")
        self.tree_state.setShader(shader(gl.SCENE_VERT, gl.TREE_FRAG))
        self.tree_state.setTransparency(TransparencyAttrib.M_multisample)
        self.tree_state.setTwoSided(True)
        self.tree_state.setShaderInput("cutout", 1.0)
        self.trees = []
        for name in ("jacaranda_tree", "island_tree_02"):
            pair = [load_texture(TREES / f"{name}_{i}.png", srgb=True) for i in (0, 1)]
            for tex in pair:
                tex.setWrapU(SamplerState.WM_clamp)
                tex.setWrapV(SamplerState.WM_clamp)
            self.trees.append(pair)
        self.metal = self.models._primitive(NodePath("metal"))
        self.metal.setShaderInput("look", LVecBase4f(0.7, 0.35, 0, 0))
        self.glow_shader = shader(gl.FLAT_VERT, gl.GLOW_FRAG)
        self.flat_shader = shader(gl.FLAT_VERT, gl.FLAT_FRAG)

    def _shadow_camera(self):
        props = FrameBufferProperties()
        props.setDepthBits(24)
        self.shadow_tex = Texture("shadow")
        self.shadow_tex.setMinfilter(SamplerState.FT_shadow)
        self.shadow_tex.setMagfilter(SamplerState.FT_shadow)
        self.shadow_tex.setWrapU(SamplerState.WM_clamp)
        self.shadow_tex.setWrapV(SamplerState.WM_clamp)
        buffer = self.base.graphicsEngine.makeOutput(
            self.base.pipe, "shadow", -20, props, WindowProperties.size(4096, 4096),
            GraphicsPipe.BFRefuseWindow, self.base.win.getGsg(), self.base.win)
        buffer.addRenderTexture(self.shadow_tex, GraphicsOutput.RTMBindOrCopy, GraphicsOutput.RTPDepth)
        buffer.setClearColorActive(False)
        buffer.setClearDepthActive(True)
        self.shadow_buffer = buffer
        node = Camera("shadow")
        lens = OrthographicLens()
        self.shadow_size = 130.0
        lens.setFilmSize(self.shadow_size, self.shadow_size)
        lens.setNearFar(1, 420)
        node.setLens(lens)
        state = NodePath("shadow-state")
        state.setShader(shader(gl.SHADOW_VERT, gl.SHADOW_FRAG), 100)
        state.setShaderInput("cutout", 0.0, -1)
        state.setTwoSided(True, 100)
        state.setTransparency(TransparencyAttrib.M_none, 100)
        node.setInitialState(state.getState())
        from panda3d.core import BitMask32
        node.setCameraMask(BitMask32.bit(5))
        self.no_shadow, self.no_mirror = BitMask32.bit(5), BitMask32.bit(6)
        self.shadow_cam = self.render.attachNewNode(node)
        buffer.makeDisplayRegion().setCamera(self.shadow_cam)
        self.render.setShaderInput("shadow_map", self.shadow_tex)

    def _mirror_camera(self):
        """Camera soi gương qua mặt đường (z = 0), chỉ chạy khi đường ướt."""
        fb = FrameBufferProperties()
        fb.setFloatColor(True)
        fb.setRgbaBits(16, 16, 16, 16)
        fb.setDepthBits(24)
        self.mirror_tex = Texture("reflection")
        self.mirror_tex.setMinfilter(SamplerState.FT_linear_mipmap_linear)
        self.mirror_tex.setWrapU(SamplerState.WM_clamp)
        self.mirror_tex.setWrapV(SamplerState.WM_clamp)
        self.mirror = self.base.win.makeTextureBuffer("mirror", 640, 360, self.mirror_tex, False, fb)
        self.mirror.setSort(-10)
        node = Camera("mirror", self.base.camLens)
        node.setCameraMask(self.no_mirror)
        self.mirror_cam = self.render.attachNewNode(node)
        self.mirror.makeDisplayRegion().setCamera(self.mirror_cam)
        self.mirror.setActive(False)
        self.render.setShaderInput("reflection", self.mirror_tex)

    def _sky_dome(self):
        b = Builder()
        b.ball((0, 0, 0), 900.0, (1, 1, 1), 16, 32)
        self.dome = b.build("sky")
        self.dome.reparentTo(self.render)
        self.dome.setShader(shader(gl.SKY_VERT, gl.SKY_FRAG))
        self.dome.setTwoSided(True)
        self.dome.setBin("background", 0)
        self.dome.setDepthWrite(False)
        self.dome.setDepthTest(False)
        self.dome.hide(self.no_shadow)
        self.dome.node().setBounds(OmniBoundingVolume())
        self.dome.node().setFinal(True)

    def _dynamic(self):
        self.static_root = self.render.attachNewNode("static")
        self.cars_root = self.render.attachNewNode("cars")
        self.sign_nodes = {}
        self.guide = None
        self.halos = None
        # Mảng dùng chung: sửa giá trị tại chỗ, không phải dựng lại trạng thái của cả cảnh mỗi khung hình.
        self.lamps = PTA_LVecBase4f.emptyArray(gl.MAX_LAMPS)
        self.masks, self.beam = PTA_LVecBase4f.emptyArray(gl.MAX_MASKS), 0.0
        self.spots = [PTA_LVecBase4f.emptyArray(gl.MAX_SPOTS) for _ in range(3)]
        self.live = {"eye": PTA_LVecBase3f.emptyArray(1), "wet": PTA_float.emptyArray(1), "time": PTA_float.emptyArray(1),
                     "lamp_count": PTA_int.emptyArray(1), "spot_count": PTA_int.emptyArray(1), "mask_count": PTA_int.emptyArray(1),
                     "high_beam": PTA_float.emptyArray(1), "mirror_on": PTA_float.emptyArray(1), "screen": PTA_LVecBase2f.emptyArray(1), "shadow_mat": PTA_LMatrix4f.emptyArray(1)}
        for key, value in dict(beam_mask=self.masks, lamp_pos=self.lamps, spot_pos=self.spots[0], spot_dir=self.spots[1], spot_col=self.spots[2],
                               **self.live).items():
            self.render.setShaderInput(key, value)

    def _post(self):
        self.filters = FilterManager(self.base.win, self.base.cam)
        fb = FrameBufferProperties()
        fb.setFloatColor(True)
        fb.setRgbaBits(16, 16, 16, 16)
        fb.setDepthBits(24)
        fb.setMultisamples(4)
        scene_tex = Texture("scene")
        scene_tex.setWrapU(SamplerState.WM_clamp)
        scene_tex.setWrapV(SamplerState.WM_clamp)
        self.final = self.filters.renderSceneInto(colortex=scene_tex, fbprops=fb)
        self.render.setAntialias(AntialiasAttrib.M_multisample)
        half = FrameBufferProperties()
        half.setFloatColor(True)
        half.setRgbaBits(16, 16, 16, 16)
        source, blooms = scene_tex, []
        for i, div in enumerate((4, 8, 24)):
            tex = Texture(f"bloom{i}")
            tex.setWrapU(SamplerState.WM_clamp)
            tex.setWrapV(SamplerState.WM_clamp)
            quad = self.filters.renderQuadInto(f"bloom{i}", colortex=tex, div=div, fbprops=half)
            quad.setShader(shader(gl.POST_VERT, gl.DOWN_FRAG))
            quad.setShaderInput("src", source)
            quad.setShaderInput("threshold", 1.6 if i == 0 else 0.0)
            source = tex
            blooms.append(tex)
        self.final.setShader(shader(gl.POST_VERT, gl.FINAL_FRAG))
        self.final.setShaderInput("scene", scene_tex)
        for i, tex in enumerate(blooms):
            self.final.setShaderInput(f"bloom{i + 1}", tex)
        for key, value in dict(exposure=1.0, bloom_gain=0.1, rain=0.0, time=0.0, speed=0.0).items():
            self.final.setShaderInput(key, value)

    # ---------- môi trường ----------
    def _apply_theme(self):
        if self.applied == (self.theme_name, self.rain):
            return
        self.applied = (self.theme_name, self.rain)
        t = self.theme
        name = "rain" if self.rain and self.theme_name != "night" else t["sky"]
        sky = self.skies.setdefault(name, None) or Sky(name)
        self.skies[name] = sky
        az, el = (math.radians(v) for v in t["sun"])
        self.sun = Vec3(math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el))
        power = t["power"] * (0.12 if self.rain else 1.0)
        fog, density, gain = np.array(t["fog"]), t["density"], t["gain"]
        if self.rain:
            fog = fog * 0.35 + np.array([0.42, 0.46, 0.5]) * (0.65 if self.theme_name != "night" else 0.03)
            density, gain = density * 1.9, gain * (0.75 if self.theme_name != "night" else 0.7)
            if self.theme_name == "sunset":
                gain *= 0.6
                fog = fog * 0.6
        values = dict(sun_dir=self.sun, sun_col=Vec3(*t["sun_col"]) * power, fog_col=Vec3(*fog), fog_density=density,
                      night=t["night"], env_map=sky.map, env_diffuse=sky.diffuse, env_gain=gain, env_lods=8.0,
                      env_yaw=(sky.sun_u - 0.5) * 2 * math.pi - az, sky_haze=t["haze"] * (0.5 if self.rain else 1.0))
        for key, value in values.items():
            self.render.setShaderInput(key, value)
        self.final.setShaderInput("exposure", t["exposure"])
        self.final.setShaderInput("rain", 1.0 if self.rain else 0.0)
        self.final.setShaderInput("bloom_gain", 0.05 + 0.10 * t["night"])

    # ---------- đoạn đường ----------
    def _strip(self, road, s0, offsets, heights, state, step=3.0, uv=None):
        s = np.arange(s0, s0 + CHUNK + step / 2, step)
        x, y, h = road.pose(s)
        d = np.asarray(offsets, float)
        pts = np.empty((len(s), len(d), 3))
        pts[..., 0] = x[:, None] + np.cos(h)[:, None] * d
        pts[..., 1] = y[:, None] - np.sin(h)[:, None] * d
        pts[..., 2] = heights(pts[..., 0], pts[..., 1]) if callable(heights) else heights
        across = np.asarray(d if uv is None else uv, float)
        uvs = np.stack(np.broadcast_arrays(across[None], s[:, None]), -1)
        node = make(state.getName(), pts.reshape(-1, 3), normals_of(pts).reshape(-1, 3), uvs.reshape(-1, 2),
                    grid_triangles(len(s), len(d)))
        node.setState(state.getState())
        if state is not self.concrete_state:  # mặt đất không soi bóng chính nó
            node.hide(self.no_mirror)
        return node

    def _build_chunk(self, road, index):
        s0 = index * CHUNK
        """Dựng dần từng phần; mỗi lần yield là một phần đã xong."""
        root = self.chunks[index] = self.static_root.attachNewNode(f"chunk{index}")
        rng = random.Random(index * 9176 + 5)
        outer, right = OPP_OUT - SHOULDER, EDGE + SHOULDER
        self._strip(road, s0, np.linspace(outer, right, 12), 0.0, self.road_state).reparentTo(root)
        yield

        def land(edge, sign):
            reach = np.array([0, 1.2, 4, 9, 18, 35, 60, 100, 160, 240])

            def height(x, y):
                rise = np.clip((reach - 30) / 160, 0, 1) ** 1.5 * 26
                wave = 0.5 + 0.5 * np.sin(x * 0.011 + 1.3) * np.cos(y * 0.009)
                bank = -0.05 - np.clip(reach / 6, 0, 1) * 0.35
                z = bank + rise * wave + np.sin(x * 0.13) * np.cos(y * 0.11) * 0.12 * np.clip(reach / 10, 0, 1)
                return z if sign > 0 else z[:, ::-1]
            # Phía trái đảo thứ tự cột để mặt vẫn hướng lên.
            offsets = edge + reach if sign > 0 else (edge - reach)[::-1]
            if sign < 0:
                base = height

                def height(x, y, base=base):  # reach đang xếp từ gần tới xa, cột lại từ xa tới gần
                    return base(x[:, ::-1], y[:, ::-1])
            return self._strip(road, s0, offsets, height, self.grass_state, 6.0)

        land(right, 1).reparentTo(root)
        land(outer, -1).reparentTo(root)
        yield
        # Dải phân cách bê tông: biên dạng đi từ chân trái qua đỉnh sang chân phải.
        prof_d = np.array([-.32, -.30, -.17, -.09, .09, .17, .30, .32])
        prof_z = np.array([0, .08, .33, .86, .86, .33, .08, 0])
        length = np.concatenate([[0], np.cumsum(np.hypot(np.diff(prof_d), np.diff(prof_z)))])
        self._strip(road, s0, LAMP_D + prof_d, prof_z, self.concrete_state, uv=length).reparentTo(root)
        for d, face in ((right - .25, -1), (outer + .25, 1)):
            self._guardrail(road, s0, d, face).reparentTo(root)
            yield
        self._lamps(road, s0).reparentTo(root)
        yield
        self._trees(road, s0, rng, root)
        yield
        self._houses(road, s0, rng, root)

    def _guardrail(self, road, s0, d, face):
        """Tôn lượn sóng gắn trên cọc."""
        z = np.linspace(.48, .8, 9)
        bulge = .045 * np.cos((z - .48) / .32 * 4 * math.pi) + .03
        s = np.arange(s0, s0 + CHUNK + 1, 3.0)
        x, y, h = road.pose(s)
        off = d + face * bulge
        pts = np.stack([x[:, None] + np.cos(h)[:, None] * off, y[:, None] - np.sin(h)[:, None] * off,
                        np.broadcast_to(z, (len(s), len(z)))], -1)
        normal = normals_of(pts)
        color = np.tile([0.52, 0.54, 0.56, 1.0], (pts.shape[0] * pts.shape[1], 1))
        node = make("rail", pts.reshape(-1, 3), normal.reshape(-1, 3), np.zeros((len(color), 2)),
                    grid_triangles(len(s), len(z)), color)
        node.setTwoSided(True)
        posts = Builder()
        for si in np.arange(s0, s0 + CHUNK, 4.0):
            px, py, _ = road.pose(float(si), d - face * .05)
            posts.box((px - .05, py - .05, -.3), (px + .05, py + .05, .78), (0.4, 0.42, 0.44))
        root = NodePath("guardrail")
        node.reparentTo(root)
        posts.build("posts").reparentTo(root)
        root.setState(self.metal.getState())
        return root

    def _lamps(self, road, s0):
        b, grey = Builder(), (0.32, 0.34, 0.36)
        for k in range(math.ceil(s0 / LAMP_GAP), math.ceil((s0 + CHUNK) / LAMP_GAP)):
            s = k * LAMP_GAP
            if not road.lit(s):
                continue
            at = lambda d, z: (*road.pose(float(s), LAMP_D + d)[:2], z)
            b.tube(at(0, .8), at(0, 8.0), .10, .06, grey, 10)
            for side in (-1, 1):
                b.tube(at(0, 7.9), at(side * 1.0, 8.55), .05, .045, grey, 8)
                b.tube(at(side * 1.0, 8.55), at(side * 2.3, 8.7), .045, .04, grey, 8)
                b.tube(at(side * 2.1, 8.69), at(side * 2.95, 8.72), .12, .09, (0.25, 0.26, 0.28), 10)
        if not b.v:
            return NodePath("none")
        node = b.build("lamps")
        node.setState(self.metal.getState())
        return node

    def _trees(self, road, s0, rng, root):
        batches, crowns = {}, []
        ring = np.linspace(0, 2 * np.pi, 10, endpoint=False)
        for side in (-1, 1):
            s = s0 + rng.uniform(0, 5)
            while s < s0 + CHUNK:
                near = rng.random() < 0.6
                d = rng.uniform(4.5, 9) if near else rng.uniform(14, 48)
                d = EDGE + SHOULDER + d if side > 0 else OPP_OUT - SHOULDER - d
                x, y, _ = road.pose(float(s), d)
                kind = 0 if rng.random() < 0.7 else 1
                size = rng.uniform(9, 14) if kind == 0 else rng.uniform(6.5, 9)
                turn, tone = rng.uniform(0, math.pi), rng.uniform(1.5, 2.3)
                tint = (tone * rng.uniform(.95, 1.15), tone, tone * rng.uniform(.8, 1.0), 1)
                for i in (0, 1):
                    a = turn + i * math.pi / 2
                    u = np.array([math.cos(a), math.sin(a), 0]) * size / 2
                    base = np.array([x, y, -.45])
                    quad = np.array([base - u, base + u, base + u + (0, 0, size), base - u + (0, 0, size)])
                    normal = np.array([math.sin(a), -math.cos(a), 0])
                    batches.setdefault((kind, i), []).append((quad, normal, tint))
                crown = np.array([[x + math.cos(a) * size * .42, y + math.sin(a) * size * .42, size * .6] for a in ring])
                crowns.append((crown, tint))
                s += rng.uniform(5, 12)
        # Tán tròn chỉ hiện khi nhìn từ trên xuống, thay cho hai tấm ảnh dựng đứng.
        n = len(crowns)
        uvs = np.tile(np.stack([.5 + .27 * np.cos(ring), .66 + .2 * np.sin(ring)], 1), (n, 1))
        fan = np.array([(0, k, k + 1) for k in range(1, 9)])
        node = make("crowns", np.concatenate([c for c, _ in crowns]), np.tile([0, 0, 1], (n * 10, 1)), uvs,
                    (np.arange(n)[:, None, None] * 10 + fan).reshape(-1, 3), np.repeat([t for _, t in crowns], 10, 0))
        node.setState(self.tree_state.getState())
        node.setTexture(self.trees[0][0])
        node.reparentTo(root)
        for (kind, i), quads in batches.items():
            n = len(quads)
            verts = np.concatenate([q[0] for q in quads])
            normals = np.repeat([q[1] for q in quads], 4, 0)
            colors = np.repeat([q[2] for q in quads], 4, 0)
            uvs = np.tile([(0, 0), (1, 0), (1, 1), (0, 1)], (n, 1))
            tris = (np.arange(n)[:, None, None] * 4 + np.array([[0, 1, 2], [0, 2, 3]])).reshape(-1, 3)
            node = make("trees", verts, normals, uvs, tris, colors)
            node.setState(self.tree_state.getState())
            node.setTexture(self.trees[kind][i])
            node.reparentTo(root)

    def _houses(self, road, s0, rng, root):
        meshes = []
        for side in (-1, 1):
            for s in (s0 + 12, s0 + 32, s0 + 52):
                if rng.random() < 0.35:
                    continue
                back = rng.uniform(24, 34)
                d = EDGE + SHOULDER + back if side > 0 else OPP_OUT - SHOULDER - back
                x, y, h = road.pose(float(s), d)
                meshes.append(rng.choice(self.models.buildings).moved(angle=-h - side * math.pi / 2, offset=(x, y, -.4)))
        if meshes:
            self.models.baked_node(merge(meshes), "house").reparentTo(root)

    def _stream(self, world):
        road, s = world.road, world.ego.s
        first, last = int((s - 90) // CHUNK), int((s + 520) // CHUNK)
        road.ensure((last + 2) * CHUNK)
        for i in [i for i in self.chunks if not first <= i <= last]:
            self.chunks.pop(i).removeNode()
        missing = [i for i in range(first, last + 1) if i not in self.chunks]
        # Mỗi khung hình chỉ dựng một phần nhỏ để không giật; lần đầu dựng hết.
        if len(missing) > 4:
            for i in missing:
                for _ in self._build_chunk(road, i):
                    pass
            self.top = None
        else:
            if missing and self.building is None:
                self.building = self._build_chunk(road, missing[0])
            if self.building and next(self.building, "xong") == "xong":
                self.building = None
            self.top = None if self.building else self.top
        if self.top != (self.camera[1] > 30):
            self.top = bool(self.camera[1] > 30)
            for name, shown in (("trees", not self.top), ("crowns", self.top)):
                nodes = self.static_root.findAllMatches(f"**/{name}")
                nodes.show() if shown else nodes.hide()

    # ---------- xe, biển báo ----------
    def _node_for(self, b, ego=False):
        if id(b) in self.nodes and self.nodes[id(b)][0] is b:
            return self.nodes[id(b)][1]
        if ego:
            source = self.models.ego
        else:
            options = self.models.kinds[b.kind]
            source = options[zlib.crc32(repr((b.color, round(b.v0, 3), b.kind)).encode()) % len(options)]
        node = self.cars_root.attachNewNode(b.kind)
        source.copyTo(node)
        self.nodes[id(b)] = (b, node)
        return node

    def _place(self, world, b, facing=1, ego=False):
        x, y, h = world.road.pose(float(b.s), float(b.d))
        node = self._node_for(b, ego)
        if b.kind == "person":
            h += math.copysign(math.pi / 2, b.vd)
            swing = math.sin(world.time * 8) * 32
            for name, k in (("legL", 1), ("legR", -1), ("armL", -0.8), ("armR", 0.8)):
                node.find(f"**/{name}").setP(swing * k)
        elif facing < 0:
            h += math.pi
        else:
            h += getattr(b, "psi", 0.0) or (math.atan2(b.vd, max(b.v, 3)) if b.vd else 0.0)
        node.setPos(x, y, 0.0)
        pitch = -max(min(b.accel, 3), -8) * 0.16 if ego else (0.9 if b.braking else 0.0)
        node.setHpr(-math.degrees(h), -pitch if ego else pitch * -0.5, 0)
        blink = int(world.time * 2.8) % 2 == 0
        left = blink and (b.signal == "left" or b.stalled)
        right = blink and (b.signal == "right" or b.stalled)
        lights = (1.0 if self.theme["night"] or self.rain else 0.12, float(b.braking))
        if node.getPythonTag("lights") != lights:  # đổi trạng thái tốn CPU nên chỉ làm khi cần
            node.setPythonTag("lights", lights)
            for part in node.findAllMatches("**/+GeomNode"):
                part.setShaderInput("lights", LVecBase4f(*lights, 0, 0))
        return x, y, h, left, right

    def _light_points(self, b, x, y, h, left, right):
        """Quầng sáng (vị trí, màu, bán kính) ở các góc xe."""
        out, night = [], self.theme["night"] > 0 or self.rain
        if b.kind == "person":
            return out
        fx, fy = math.sin(h), math.cos(h)
        w, l = b.width / 2 * 0.8, b.length / 2

        def at(side, front, z):
            return (x + fx * front + fy * side, y + fy * front - fx * side, z)
        if b.kind == "barrier":
            if int(self.time * 2.8) % 2 == 0:
                out += [(at(sx, -.1, 1.15), (3, 1.3, .15), .45) for sx in (-1, 1)]
            return out
        z = {"bus": .85, "truck": .8, "moto": .7}.get(b.kind, .72)
        sides = (0,) if b.kind == "moto" else (-w, w)
        if b.braking or night:
            k = 3.2 if b.braking else 0.9
            out += [(at(sx, -l - .04, z), (k, .05 * k, .03 * k), .42 if b.braking else .28) for sx in sides]
        eye = self.base.cam.getPos(self.render)
        ahead = (eye.x - x) * fx + (eye.y - y) * fy  # đèn pha chỉ chói khi nhìn từ phía trước
        if night and ahead > l:
            out += [(at(sx, l + .05, z - .05), (2.6, 2.5, 2.2), .34) for sx in sides]
        for on, sx in ((left, -b.width / 2), (right, b.width / 2)):
            if on:
                out += [(at(sx, end, z), (3.4, 1.4, .1), .36) for end in (-l - .03, l + .03)]
        return out

    def _vehicles(self, world):
        self.time = world.time
        ego, halos, spots = world.ego, [], []
        alive = set()
        for b, facing in [(ego, 1)] + [(b, 1) for b in world.traffic] + [(b, -1) for b in world.oncoming]:
            if abs(b.s - ego.s) > 330:
                continue
            alive.add(id(b))
            x, y, h, left, right = self._place(world, b, facing, b is ego)
            halos += self._light_points(b, x, y, h, left, right)
            if (self.theme["night"] or self.rain) and b.kind not in ("person", "barrier") and not b.stalled:
                rel = b.s - ego.s
                if b is ego or -30 < rel < 110:
                    front = (x + math.sin(h) * b.length / 2, y + math.cos(h) * b.length / 2, .68)
                    spots.append((0 if b is ego else abs(rel), front, h, b is ego))
        hide = VIEWS[self.view][0] == "Camera hành trình" and self.camera[0] < 1.5
        ego_node = self.nodes[id(ego)][1]
        for wheel in ego_node.findAllMatches("**/Wheel*"):
            wheel.setP(-self.wheel)
            if "Front" in wheel.getName():
                wheel.setH(-math.degrees(ego.steer))
        ego_node.hide() if hide else ego_node.show()
        for key in [k for k in self.nodes if k not in alive]:
            self.nodes.pop(key)[1].removeNode()
        self._upload_lights(world, spots, halos)

    def _upload_lights(self, world, spots, halos):
        night, ego = self.theme["night"], world.ego
        count = 0
        if night:
            k0 = math.floor((ego.s - 30) / LAMP_GAP)
            for k in range(k0, k0 + 11):
                if not world.road.lit(k * LAMP_GAP):
                    continue
                for side in (-2.6, 2.6):
                    x, y, _ = world.road.pose(float(k * LAMP_GAP), LAMP_D + side)
                    halos.append(((x, y, 8.58), (4.0 * night, 3.1 * night, 2.0 * night), 0.75))
                    if count < gl.MAX_LAMPS and k < k0 + gl.MAX_LAMPS // 2:  # xa hơn chỉ còn quầng sáng
                        self.lamps[count] = LVecBase4f(x, y, 8.55, 520.0 * night)
                        count += 1
        power = max(night, 0.15 if self.rain else 0)
        spots = sorted(spots)[:gl.MAX_SPOTS]
        for i, (_, pos, h, is_ego) in enumerate(spots):
            self.spots[0][i] = LVecBase4f(*pos, 75 if is_ego else 45)
            self.spots[1][i] = LVecBase4f(math.sin(h), math.cos(h), -0.012, 0.03)
            k = (750 if is_ego else 170) * power
            self.spots[2][i] = LVecBase4f(k, k * .95, k * .84, 0)
        self.live["lamp_count"][0], self.live["spot_count"][0] = count, len(spots)
        if self.halos:
            self.halos.removeNode()
            self.halos = None
        if halos:
            quat = self.base.cam.getQuat(self.render)
            right, up = np.array(quat.getRight()), np.array(quat.getUp())
            eye = np.array(self.base.cam.getPos(self.render))
            n = len(halos)
            pos = np.array([h[0] for h in halos])
            away = eye - pos
            dist = np.linalg.norm(away, axis=1, keepdims=True)
            pos = pos + away / np.maximum(dist, .1) * .25
            r = np.array([[h[2]] for h in halos]) * (1 + dist / 90)
            corners = [pos + (i * right + j * up) * r for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            verts = np.stack(corners, 1).reshape(-1, 3)
            colors = np.repeat([(*h[1], .55) for h in halos], 4, 0)
            uvs = np.tile([(0, 0), (1, 0), (1, 1), (0, 1)], (n, 1))
            tris = (np.arange(n)[:, None, None] * 4 + np.array([[0, 1, 2], [0, 2, 3]])).reshape(-1, 3)
            self.halos = make("halos", verts, np.zeros((n * 4, 3)), uvs, tris, colors, dynamic=True)
            self.halos.reparentTo(self.render)
            self.halos.setShader(self.glow_shader)
            self.halos.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.M_add))
            self.halos.setDepthWrite(False)
            self.halos.setBin("fixed", 20)
            self.halos.setTwoSided(True)
            self.halos.hide(self.no_shadow)

    def _signs(self, world):
        for sign in world.signs:
            if id(sign) not in self.sign_nodes:
                self.sign_nodes[id(sign)] = (sign, self._make_sign(world, sign))
        for key in [k for k, (sign, _) in self.sign_nodes.items() if sign not in world.signs]:
            self.sign_nodes.pop(key)[1].removeNode()

    def _make_sign(self, world, sign):
        from sim.hud import label
        import pygame
        surf = pygame.Surface((512, 512), pygame.SRCALPHA)
        pygame.draw.circle(surf, (188, 14, 22), (256, 256), 254)
        pygame.draw.circle(surf, (246, 246, 246), (256, 256), 198)
        font = pygame.font.SysFont("arial", 250, bold=True)
        text = font.render(str(sign.limit), True, (14, 14, 16))
        surf.blit(text, text.get_rect(center=(256, 262)))
        image = np.frombuffer(pygame.image.tobytes(surf, "BGRA"), np.uint8).reshape(512, 512, 4)
        tex = to_texture(image, f"sign{sign.limit}", srgb=True, wrap=SamplerState.WM_clamp)
        x, y, h = world.road.pose(float(sign.s), EDGE + SHOULDER + .9)
        root = self.static_root.attachNewNode("sign")
        root.setPos(x, y, 0)
        root.setH(-math.degrees(h))
        b = Builder()
        b.tube((0, .04, -.4), (0, .04, 3.4), .045, .045, (0.5, 0.52, 0.54), 12)
        b.tube((0, .0, 2.75), (0, .02, 2.75), .56, .56, (0.4, 0.42, 0.44), 32)
        post = b.build("post")
        post.setState(self.metal.getState())
        post.reparentTo(root)
        card = CardMaker("face")
        card.setFrame(-.55, .55, -.55, .55)
        card.setHasNormals(True)
        face = root.attachNewNode(card.generate())
        face.setPos(0, -.015, 2.75)
        self.models._primitive(face)
        face.setTexture(tex)
        face.setTransparency(TransparencyAttrib.M_binary)
        face.setShaderInput("look", LVecBase4f(0.8, 0.1, 1, 0.45))
        return root

    def _high_beam(self, adas, dt):
        self.beam += (float(adas.high_beam) - self.beam) * min(1.0, 6 * dt)
        self.live["high_beam"][0] = 2600.0 * self.beam if self.beam > 0.01 else 0.0
        if adas.high_beam:  # lúc tắt dần thì giữ nguyên vùng che cuối cùng
            self.live["mask_count"][0] = len(adas.beam_masks)
            for i, (low, high) in enumerate(adas.beam_masks):
                self.masks[i] = LVecBase4f(low, high, 0, 0)

    def _guide(self, world, adas):
        """Dải dẫn đường, vạch đang bám và vùng điểm mù, vẽ sát mặt đường."""
        if self.guide:
            self.guide.removeNode()
            self.guide = None
        ego, verts, colors, tris = world.ego, [], [], []

        def ribbon(s, left, right, color, alpha):
            x, y, h = world.road.pose(s)
            start = len(verts) * 1
            for d in (left, right):
                verts.append(np.stack([x + np.cos(h) * d, y - np.sin(h) * d, np.full(len(s), .035)], -1))
                colors.append(np.stack([*(np.full(len(s), c) for c in color), alpha], -1))
            base = sum(len(v) for v in verts[:start])
            n = len(s)
            i = np.arange(n - 1) + base
            tris.append(np.concatenate([np.stack([i, i + n, i + n + 1], 1), np.stack([i, i + n + 1, i + 1], 1)]))

        # Màu nhân theo độ phơi sáng để ngày và đêm đều nhìn rõ như nhau.
        k = 0.9 / self.theme["exposure"]
        front, lane_mid = ego.s + ego.length / 2, -EDGE + LANE_W * (ego.lane + .5)
        fade = lambda n: np.linspace(1, 0, n) ** 1.2
        if adas.lka:
            span = 18 + 1.6 * ego.v
            if adas.gap is not None:
                span = min(span, max(adas.gap - 1, 3))
            s = front + np.linspace(.6, span, 32)
            goal = adas.change[1] if adas.change else lane_mid
            t = np.clip((s - front) / max(12.0, 2.6 * ego.v), 0, 1)
            path = ego.d + (goal - ego.d) * t * t * (3 - 2 * t)
            tone = (1.0, .06, .04) if adas.level == 2 else (1.0, .42, .03) if adas.level == 1 else (.02, .55, .95)
            tone = tuple(c * k for c in tone)
            ribbon(s, path - .8, path + .8, tone, fade(32) * .38)
            for side in (-1, 1):
                ribbon(s, path + side * .8 - .04, path + side * .8 + .04, tone, fade(32) * .95)
        s = ego.s + np.linspace(-2, 45, 24)
        for side, sign in (("left", -1), ("right", 1)):
            d = np.full(24, lane_mid + sign * LANE_W / 2)
            if adas.departing == side:
                on = 1.0 if int(world.time * 2.8) % 2 == 0 else .45
                ribbon(s, d - .16, d + .16, (1.4 * k, .04, .03), fade(24) * on)
            if adas.blind[side] and abs(lane_mid + sign * LANE_W) < EDGE:
                zone = ego.s + np.linspace(-9, 3, 6)
                mid = np.full(6, lane_mid + sign * LANE_W)
                ribbon(zone, mid - 1.4, mid + 1.4, (1.2 * k, .2 * k, .03), np.full(6, .5 if adas.signal == side else .18))
        if not verts:
            return
        v, c = np.concatenate(verts), np.concatenate(colors)
        self.guide = make("guide", v, np.tile([0, 0, 1], (len(v), 1)), np.zeros((len(v), 2)), np.concatenate(tris), c, dynamic=True)
        self.guide.reparentTo(self.render)
        self.guide.setShader(self.flat_shader)
        self.guide.setTransparency(TransparencyAttrib.M_alpha)
        self.guide.setDepthWrite(False)
        self.guide.setDepthOffset(1)
        self.guide.setTwoSided(True)
        self.guide.setBin("fixed", 5)
        self.guide.hide(self.no_shadow | self.no_mirror)

    # ---------- mỗi khung hình ----------
    def _camera(self, world, dt):
        ego = world.ego
        self.camera += (np.array(VIEWS[self.view][1]) - self.camera) * min(1.0, 5 * dt)
        back, height, reach, aim, fov = self.camera
        x, y, h = world.road.pose(float(ego.s), float(ego.d))
        yaw = h + 0.4 * ego.psi + 0.35 * (world.road.pose(float(ego.s + 14))[2] - h)
        self.yaw = yaw if self.yaw is None else self.yaw + (yaw - self.yaw) * min(1.0, 7 * dt)
        fx, fy = math.sin(self.yaw), math.cos(self.yaw)
        cam = self.base.cam
        cam.setPos(x - fx * back, y - fy * back, height)
        cam.lookAt((x + fx * reach, y + fy * reach, aim), (fx, fy, 0.0) if height > 30 else (0, 0, 1))
        lens = self.base.camLens
        lens.setNearFar(0.25, 1200)
        lens.setAspectRatio(self.base.getAspectRatio())
        lens.setFov(fov)
        self.dome.setPos(cam.getPos())
        on = self.wet > 0.02 and height < 30
        if on != self.mirror.isActive():
            self.mirror.setActive(on)
        self.live["mirror_on"][0] = float(on)
        self.live["screen"][0] = (self.base.win.getXSize(), self.base.win.getYSize())
        self.mirror_cam.setPos(cam.getX(), cam.getY(), -height)
        self.mirror_cam.lookAt((x + fx * reach, y + fy * reach, -aim), (0, 0, 1))
        self.live["eye"][0] = cam.getPos()
        # Vùng đổ bóng đi theo xe, làm tròn theo điểm ảnh để bóng không rung.
        texel = self.shadow_size / 4096
        center = Vec3(x + fx * 42, y + fy * 42, 0)
        self.shadow_cam.setPos(center + self.sun * 200)
        self.shadow_cam.lookAt(center)
        frame = self.shadow_cam.getMat()
        right, up = frame.getRow3(0), frame.getRow3(2)
        pos = self.shadow_cam.getPos()
        a, b = pos.dot(right), pos.dot(up)
        pos += right * (round(a / texel) * texel - a) + up * (round(b / texel) * texel - b)
        self.shadow_cam.setPos(pos)
        self.live["shadow_mat"][0] = self.render.getMat(self.shadow_cam) * self.shadow_cam.node().getLens().getProjectionMat()

    def _project_boxes(self, world):
        """Khung bao trên HUD của từng vật, để vẽ khung ngắm."""
        import pygame
        w, h = self.hud_size
        self.boxes = {}
        mat = self.render.getMat(self.base.cam) * self.base.camLens.getProjectionMat()
        m = np.array([[mat.getCell(r, c) for c in range(4)] for r in range(4)])
        items = [(b, b.width / 2, b.length / 2, 0.0, b.height, b.s, b.d) for b in world.traffic]
        items += [(s, .55, .02, 2.2, 3.3, s.s, EDGE + SHOULDER + .9) for s in world.signs]
        for item, hw, hl, z0, z1, s, d in items:
            if not -5 < s - world.ego.s < 160:
                continue
            x, y, yaw = world.road.pose(float(s), float(d))
            fx, fy = math.sin(yaw), math.cos(yaw)
            pts = np.array([(x + fx * a + fy * c, y + fy * a - fx * c, z, 1) for a in (-hl, hl) for c in (-hw, hw) for z in (z0, z1)]) @ m
            if pts[:, 3].min() < .3:
                continue
            px, py = (pts[:, 0] / pts[:, 3] * .5 + .5) * w, (.5 - pts[:, 1] / pts[:, 3] * .5) * h
            self.boxes[id(item)] = pygame.Rect(px.min(), py.min(), np.ptp(px), np.ptp(py))

    def _reset(self, world):
        """Ván mới: bỏ đường, xe và biển báo của thế giới cũ."""
        self.world, self.yaw, self.building, self.top = world, None, None, None
        for node in [*self.chunks.values(), *(n for _, n in self.nodes.values()), *(n for _, n in self.sign_nodes.values())]:
            node.removeNode()
        for table in (self.chunks, self.nodes, self.sign_nodes):
            table.clear()

    def update(self, world, adas, dt):
        if world is not self.world:
            self._reset(world)
        self._apply_theme()
        self.wet += ((1.0 if self.rain else 0.0) - self.wet) * min(1, 1.2 * dt)
        self.wheel = (self.wheel + math.degrees(world.ego.v * dt / .33)) % 360
        self._stream(world)
        self._camera(world, dt)
        self._vehicles(world)
        self._high_beam(adas, dt)
        self._signs(world)
        self._guide(world, adas)
        self._project_boxes(world)
        self.live["wet"][0], self.live["time"][0] = self.wet, world.time % 1000
        self.final.setShaderInput("time", world.time % 1000)
        self.final.setShaderInput("speed", world.ego.v)

"""Tải mô hình, vân bề mặt và bầu trời cho bản mô phỏng 3D vào assets/3d.

    python tools/fetch_assets.py        # file nào có rồi thì bỏ qua
"""
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "assets" / "3d"
RALLY = "https://raw.githubusercontent.com/kayquer/rally-cars-low-poly-3d-models/HEAD/models/"
CITY = "https://raw.githubusercontent.com/kayquer/kit-cidade-lowpoly/HEAD/variants/pbr/"
KHRONOS = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/CarConcept/glTF-Binary/CarConcept.glb"

STREET_CARS = 12  # các xe street_* trong bộ rally-cars
CITY_MODELS = {
    "vehicles": ["veiculos/onibus", "veiculos/caminhao", "veiculos/caminhao_pipa", "veiculos/taxi"],
    "buildings": ["comercial/escritorio", "comercial/hotel", "comercial/galeria_salas", "comercial/predio_misto",
                  "comercial/loja_esquina", "comercial/mercado", "residencial/predio_alto", "residencial/predio_apartamentos",
                  "residencial/casa_sobrado", "residencial/casa_terraco", "residencial/conjunto_habitacional"],
}
TEXTURES = {"asphalt": "asphalt_02", "grass": "aerial_grass_rock", "concrete": "concrete_wall_008"}
SKIES = {"day": "kloofendal_48d_partly_cloudy_puresky", "sunset": "belfast_sunset_puresky",
         "rain": "overcast_soil_puresky"}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "adas-sim-assets/1.0"})
    return urllib.request.urlopen(req, timeout=120).read()


def save(path, url):
    path = OUT / path
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        data = get(url)
        path.with_suffix(".part").write_bytes(data)
        path.with_suffix(".part").replace(path)
    return path


def jobs():
    yield "vehicles/ego.glb", KHRONOS
    listing = json.loads(get("https://api.github.com/repos/kayquer/rally-cars-low-poly-3d-models/git/trees/HEAD?recursive=1"))
    names = [x["path"].split("/")[-1] for x in listing["tree"] if x["path"].startswith("models/street_")]
    for name in sorted(names)[:STREET_CARS]:
        yield f"vehicles/{name}", RALLY + name
    for folder, models in CITY_MODELS.items():
        for model in models:
            yield f"{folder}/{model.split('/')[-1]}.glb", CITY + model + ".glb"
    for name, asset in TEXTURES.items():
        files = json.loads(get(f"https://api.polyhaven.com/files/{asset}"))
        for key, short in (("Diffuse", "color"), ("nor_gl", "normal"), ("arm", "arm")):
            yield f"textures/{name}_{short}.jpg", files[key]["2k"]["jpg"]["url"]
    for name, asset in SKIES.items():
        yield f"sky/{name}.hdr", json.loads(get(f"https://api.polyhaven.com/files/{asset}"))["hdri"]["2k"]["hdr"]["url"]


def main():
    failed = []

    def work(job):
        try:
            path = save(*job)
            print(f"{path.stat().st_size / 1e6:6.1f} MB  {job[0]}")
        except Exception as error:  # báo đủ mọi file hỏng rồi mới dừng
            failed.append(f"{job[0]}: {error}")

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(work, jobs()))
    if failed:
        sys.exit("Không tải được:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main()

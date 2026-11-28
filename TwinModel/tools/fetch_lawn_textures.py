"""Fetch the CC0 grass texture of the twins' lawn material (twinmodel.export.lawn, ue/twin_lawn.py).

    python tools/fetch_lawn_textures.py            # into the cache (default ~/.cache/twinmodel/lawn)
    python tools/fetch_lawn_textures.py --dest DIR

ambientCG's Grass004 at 2K (CC0 1.0, https://ambientcg.com/view?id=Grass004): a short mixed lawn, about
1.6 m across. The colour, DirectX normal and roughness maps are kept (UE reads DirectX normals); the zip
(40 MB) is not. Too big for git (the repo keeps no file over 100 MB and no binary assets it can fetch), so
tools/ground_photo.py calls this when the cache lacks them and copies the three maps into each export
(textures/lawn/), from where the bake imports them once per level.
"""
import argparse
import io
import os
import sys
import zipfile
from pathlib import Path

ASSET = "Grass004"
RES = "2K"
URL = "https://ambientcg.com/get?file={asset}_{res}-JPG.zip"
MAPS = {"albedo": "Color", "normal": "NormalDX", "roughness": "Roughness"}
TILE_M = 1.6            # metres the texture covers (its blades are 2-4 cm wide at 2048 px)
PROVIDER = "ambientcg_grass004"   # twinmodel.regions.SOURCES
UA = {"User-Agent": "twinmodel-lawn-fetch/0.1"}


def default_dest() -> Path:
    return Path(os.environ.get("TWINMODEL_LAWN_CACHE") or Path.home() / ".cache" / "twinmodel" / "lawn")


def files(dest: Path) -> dict:
    """slot -> path of the maps in ``dest`` (whether they exist or not)."""
    return {k: Path(dest) / f"{ASSET}_{RES}_{v}.jpg" for k, v in MAPS.items()}


def have(dest: Path) -> bool:
    return all(p.exists() and p.stat().st_size > 1000 for p in files(dest).values())


def fetch(dest: Path = None, session=None) -> dict:
    """The maps (slot -> path), downloaded once. Raises on failure (the caller falls back to the photo)."""
    dest = Path(dest or default_dest())
    if have(dest):
        return files(dest)
    import requests
    s = session or requests.Session()
    r = s.get(URL.format(asset=ASSET, res=RES), headers=UA, timeout=300)
    r.raise_for_status()
    dest.mkdir(parents=True, exist_ok=True)
    want = files(dest)
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for slot, path in want.items():
            member = next((n for n in z.namelist() if n.endswith(f"_{MAPS[slot]}.jpg")), None)
            if member is None:
                raise RuntimeError(f"{ASSET}: no {MAPS[slot]} map in the zip")
            tmp = path.with_suffix(".part")
            tmp.write_bytes(z.read(member))
            tmp.replace(path)
    return want


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dest", default=None)
    a = ap.parse_args(argv)
    for slot, p in fetch(a.dest).items():
        print(f"{slot}: {p} ({p.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

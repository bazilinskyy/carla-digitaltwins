"""How dry a baked twin's lawns really are, from its export's aerial photo, for the lawn master's Lawn Dryness
(realism round 78, grass78). Outside the editor; writes into the look maps folder twin_lawn_look.py reads.

    python tools/lawn_dryness.py EXPORT/ue [EXPORT/ue ...] --look DIR     # DIR/look.json gains "levels"

The climate box (ue/twin_materials.lawn_dryness) puts dry patches on every lawn of a dry-summer place: 0.45 for
Salamanca. Its PNOA photo shows watered city lawns (dryness 0.14 measured on 687,000 lawn pixels, as green as its
tree crowns) and so do street photos of its squares. New exports lower the climate's guess to the photo's
(tools/ground_photo.py, twinmodel.export.lawn.place_dryness); this does the same for levels baked before, from the
export they were baked from (its ground photos ``textures/T_<Name>_ground_*_d.jpg`` and lawn masks ``_l.png``).
A level whose photo is not greener than its climate keeps the climate's value.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ue"))


def measure(ue: Path):
    """(name, climate dryness, measured mean, pixels, Lawn Dryness) of one export."""
    from PIL import Image
    from twinmodel.export import lawn
    import twin_materials as tm
    man = json.loads((ue / "manifest.json").read_text())
    name = man["name"]
    ll = tm.proj_lat_lon(man.get("geo_reference"))
    climate = tm.lawn_dryness(*ll) if ll else tm.DRYNESS_DEFAULT
    s, n = 0.0, 0
    for lp in sorted(glob.glob(str(ue / "textures" / ("T_%s_ground_*_l.png" % name)))):
        dp = lp[:-len("_l.png")] + "_d.jpg"
        if not os.path.exists(dp):
            continue
        m = np.asarray(Image.open(lp))[..., 3].astype(np.float32) / 255.0
        img = np.asarray(Image.open(dp).convert("RGB").resize(m.shape[::-1], Image.BILINEAR), dtype=np.float32)
        ds, dn = lawn.measured_dryness(img, m)
        s, n = s + ds, n + dn
    return name, climate, (s / n if n else None), n, lawn.place_dryness(climate, s, n, tm.DRYNESS_DEFAULT)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ue", nargs="+", help="twin export ue/ folders (manifest.json, textures/)")
    ap.add_argument("--look", default=None, help="the look maps folder: its look.json gets the per-level values")
    o = ap.parse_args(argv)
    levels = {}
    for d in o.ue:
        name, climate, meas, n, val = measure(Path(d))
        levels[name] = {"Lawn Dryness": val, "climate": climate, "measured": None if meas is None else round(meas, 3),
                        "px": n}
        print("%s: climate %.2f, photo %s over %d lawn px -> Lawn Dryness %.3f" % (
            name, climate, "-" if meas is None else "%.3f" % meas, n, val))
    if o.look:
        p = Path(o.look) / "look.json"
        entry = json.loads(p.read_text()) if p.exists() else {}
        entry.setdefault("levels", {}).update(levels)
        p.write_text(json.dumps(entry, indent=1))
        print("written: %s" % p)
    return 0


if __name__ == "__main__":
    sys.exit(main())

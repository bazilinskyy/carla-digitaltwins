"""Split a twin export's tile-merged building meshes into 62.5 m cells (twinmodel.export.buildingcells).

    python tools/split_buildings.py <build>/ue                  # in place (the twin pipeline's step "cells")
    python tools/split_buildings.py <build>/ue --copy NEW/ue    # into a hard-linked copy, the export stays as it is
    python tools/split_buildings.py <build>/ue --undo           # the tile meshes back

A baked level takes the result in place with ue/split_buildings.py (no rebake: the level's other content stays).
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from twinmodel.export import buildingcells  # noqa: E402


def linked_copy(src: Path, dst: Path) -> None:
    """dst as a copy of src with hard links (files are replaced, never written in place, by the split)."""
    if dst.exists():
        sys.exit(f"{dst} exists")

    def link(s, d):
        try:
            os.link(s, d)
        except OSError:
            shutil.copy2(s, d)
    shutil.copytree(src, dst, copy_function=link)
    # the manifest is rewritten: a real copy, not a link to the original
    m = dst / "manifest.json"
    data = m.read_bytes()
    m.unlink()
    m.write_bytes(data)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ue_dir", type=Path, help="the export's ue folder (manifest.json, meshes/)")
    ap.add_argument("--copy", type=Path, default=None, help="split into this new folder (hard-linked copy)")
    ap.add_argument("--cell-m", type=float, default=None, help="cell size (default realbuildings.BUILDING_CELL_M)")
    ap.add_argument("--undo", action="store_true", help="put the tile meshes back (meshes/precell/)")
    args = ap.parse_args(argv)
    ue = args.ue_dir
    if not (ue / "manifest.json").exists():
        sys.exit(f"no manifest.json in {ue}")
    if args.undo:
        man = json.loads((ue / "manifest.json").read_text())
        if buildingcells.unsplit(ue, man):
            (ue / "manifest.json").write_text(json.dumps(man, indent=1))
            print("building cells: tile meshes restored")
        else:
            print("building cells: nothing to undo")
        return 0
    if args.copy:
        linked_copy(ue, args.copy)
        ue = args.copy
    st = buildingcells.split_export(ue, args.cell_m)
    print(json.dumps(st))
    return 0


if __name__ == "__main__":
    sys.exit(main())

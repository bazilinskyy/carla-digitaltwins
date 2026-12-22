"""Swap a baked twin level's tile-merged building meshes for per-cell meshes in place (shade79, 2026-12-21).

tools/split_buildings.py splits an export's building, roof and cut meshes into 62.5 m cells
(twinmodel.export.buildingcells): Lumen gives a mesh only a dozen surface-cache cards, so street canyons inside one
250-400 m merged mesh rendered black. A baked level has the same tile meshes; re-baking it would also drop what was
added to it in the editor since (facade detail, lawn looks, grass, ground detail, re-imported slabs). This script
changes only the buildings: for every tile asset the split manifest names (``split_from``), it imports the cell
meshes under the same content folder, gives them the tile mesh's own material (slot 0, so facade detail and lit
windows stay), places one actor per cell mesh where the tile's actor was (same folder, transform, streaming flag),
removes the tile actor and saves the level, then deletes the tile mesh assets. The geometry is the same triangles,
so the walker navmesh and the OpenDRIVE stay as they are.

The split manifest must come from the export the level was baked from: every tile mesh's triangle count in the
level is checked against the manifest's record first and nothing is changed when one differs (``--force`` to go on).

Editor Python, headless, no other editor on the project (forward slashes in -script):

    UnrealEditor-Cmd <CarlaUnreal.uproject> -run=pythonscript \\
        -script="/abs/ue/split_buildings.py --manifest /abs/split/ue/manifest.json --name ShibuyaCrossing \\
                 [--report /abs/report.json] [--dry-run] [--keep-old] [--force]" -unattended -nullrhi -stdout \
        -ini:Engine:[/Script/Engine.RendererSettings]:r.GenerateMeshDistanceFields=False

The last option matters on a machine whose derived data cache lacks the level's distance fields: loading the tile
meshes (and later the level) then starts a distance field build for every one of them, and each import waits behind
those builds. EhvCity (12.7k tile meshes, 58k cells) on lin5080, 2026-12-22: 0.2 glb/s with distance fields on, 32
glb/s with them off. The swap needs no distance fields; the first -game start of the level builds them as always.

Prints ``[split_buildings] exit 0`` on success (also in the report).
"""
import argparse
import json
import os
import sys
import time
import traceback

import unreal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake_level as B  # noqa: E402

TAG = "[split_buildings]"


def log(msg):
    print("%s %s" % (TAG, msg), flush=True)
    unreal.log("%s %s" % (TAG, msg))


def load_all_actors():
    """A commandlet starts with the always-loaded actors only: load every actor of the level."""
    try:
        descs = unreal.WorldPartitionBlueprintLibrary.get_intersecting_actor_descs(
            unreal.Box(unreal.Vector(-1e8, -1e8, -1e7), unreal.Vector(1e8, 1e8, 1e7)))
        if descs:
            unreal.WorldPartitionBlueprintLibrary.load_actors([d.guid for d in descs])
        return len(descs or [])
    except Exception as exc:
        B.warn("loading the level's actors: %s" % exc)
        return -1


def mesh_actors(paths):
    """Static mesh actors of the open level whose mesh is one of ``paths`` (object paths without .Name)."""
    want = set(paths)
    out = {}
    sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    for a in sub.get_all_level_actors():
        if not isinstance(a, unreal.StaticMeshActor):
            continue
        smc = a.get_editor_property("static_mesh_component")
        m = smc.get_editor_property("static_mesh") if smc else None
        if m is None:
            continue
        p = m.get_path_name().split(".")[0]
        if p in want:
            out.setdefault(p, []).append(a)
    return out


BBOX_TOL_CM = 5.0


def same_geometry(mesh, n, o):
    """Why the level's tile mesh is not the export's ``o`` (None: the same). Unreal drops degenerate triangles
    (zero area, or corners closer than its weld threshold), so the level has at most the export's triangles and at
    least about its solid ones (buildingcells.solid_triangles); the bounds agree to BBOX_TOL_CM."""
    raw, solid = o.get("triangles"), o.get("triangles_solid", o.get("triangles"))
    if raw is None:
        return None
    if n > raw or n < solid - max(2, 0.02 * raw):
        return "triangles %d not in [%d, %d]" % (n, solid - max(2, int(0.02 * raw)), raw)
    bb = o.get("bbox_ue")
    if bb:
        box = mesh.get_bounding_box()
        got = [box.min.x, box.min.y, box.min.z, box.max.x, box.max.y, box.max.z]
        want = list(bb["min"]) + list(bb["max"])
        d = max(abs(a - b) for a, b in zip(got, want))
        if d > BBOX_TOL_CM:
            return "bounds differ by %.1f cm" % d
    return None


def distance_fields_on():
    try:
        return bool(unreal.SystemLibrary.get_console_variable_bool_value("r.GenerateMeshDistanceFields"))
    except Exception:
        return False


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="split manifest (tools/split_buildings.py)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--map-root", default=B.MAP_ROOT)
    ap.add_argument("--mesh-root", default=B.MESH_ROOT)
    ap.add_argument("--no-nanite", action="store_true")
    ap.add_argument("--report", default=None)
    ap.add_argument("--dry-run", action="store_true", help="checks only: assets, triangles, actors")
    ap.add_argument("--keep-old", action="store_true", help="leave the tile mesh assets in the content")
    ap.add_argument("--force", action="store_true", help="go on when a tile mesh's triangles differ")
    ap.add_argument("--skip-mismatch", action="store_true",
                    help="leave the tile meshes that differ from the export as they are (edited in place since the "
                         "bake) and swap the rest")
    ap.add_argument("--delete-unused", action="store_true",
                    help="only delete the tile mesh assets no saved package uses any more (after a swap)")
    args = ap.parse_args(argv)
    t0 = time.time()
    if not args.dry_run and distance_fields_on():
        log("WARNING: r.GenerateMeshDistanceFields is on: every loaded mesh without cached distance fields builds them "
            "first and the imports wait (EhvCity: 0.2 instead of 32 glb/s); start the commandlet with "
            "-ini:Engine:[/Script/Engine.RendererSettings]:r.GenerateMeshDistanceFields=False")
    with open(args.manifest) as f:
        man = json.load(f)
    man["_path"] = os.path.abspath(args.manifest)
    rec = man.get("building_cells") or {}
    originals = {a["asset"]: a for a in rec.get("originals", ())}
    children = {}
    for a in man["assets"]:
        if a.get("split_from"):
            children.setdefault(a["split_from"], []).append(a)
    rep = {"name": args.name, "manifest": man["_path"], "dry_run": args.dry_run, "tiles": len(children),
           "cells": sum(len(v) for v in children.values()), "mismatch": [], "missing": [], "warnings": []}
    report_path = args.report or os.path.join(os.path.dirname(man["_path"]), "split_report.json")

    def finish(rc):
        rep["exit"] = rc
        rep["seconds"] = round(time.time() - t0, 1)
        with open(report_path, "w") as f:
            json.dump(rep, f, indent=1)
        return rc

    if not children:
        log("no split assets in the manifest")
        return finish(2)
    # 1. the level's tile meshes: there, same triangles as the split export's record, their material
    old_paths, mats, tris_old = {}, {}, 0
    for parent in sorted(children):
        sem = children[parent][0]["semantic"]
        path = "%s/%s" % (args.mesh_root.format(semantic=sem, name=args.name), parent)
        if not B.asset_exists(path):
            rep["missing"].append(parent)
            continue
        mesh = B.load_asset(path)
        try:
            n = int(mesh.get_num_triangles(0))
        except Exception:
            n = -1
        o = originals.get(parent) or {}
        why = same_geometry(mesh, n, o)
        if why:
            rep["mismatch"].append([parent, n, o.get("triangles"), why])
        mat = mesh.get_material(0)
        if mat is None:
            rep["warnings"].append("%s: no material in slot 0" % parent)
        old_paths[parent] = path
        mats[parent] = mat
        tris_old += max(n, 0)
    rep["triangles_level"] = tris_old
    rep["triangles_cells"] = sum(c["triangles"] for v in children.values() for c in v)
    log("%d tile meshes (%d missing, %d with other triangle counts), %d cell meshes; triangles level %d, cells %d"
        % (len(old_paths), len(rep["missing"]), len(rep["mismatch"]), rep["cells"], tris_old,
           rep["triangles_cells"]))
    if rep["mismatch"][:5]:
        log("differ (asset, level, export, why): %s" % rep["mismatch"][:5])
    if rep["mismatch"] and args.skip_mismatch:
        for m in rep["mismatch"]:
            old_paths.pop(m[0], None)
            mats.pop(m[0], None)
        rep["skipped"] = [m[0] for m in rep["mismatch"]]
        log("left as they are (they differ from the export): %d tile meshes" % len(rep["skipped"]))
        rep["mismatch"] = []
    if (rep["mismatch"] or rep["missing"]) and not args.force:
        log("the split export is not the level's: nothing changed (--force to go on)")
        return finish(3)
    # 2. the level's actors of those meshes
    world = B.open_level("%s/%s/%s" % (args.map_root, args.name, args.name))
    rep["actors_loaded"] = load_all_actors()
    acts = mesh_actors(old_paths.values())
    rep["tile_actors"] = sum(len(v) for v in acts.values())
    no_actor = [p for p in old_paths if old_paths[p] not in acts]
    rep["tiles_without_actor"] = no_actor
    log("level actors loaded %s; tile mesh actors %d; tile meshes without an actor %d"
        % (rep["actors_loaded"], rep["tile_actors"], len(no_actor)))
    if args.dry_run:
        return finish(0)
    if args.delete_unused:
        if rep["tile_actors"]:
            log("--delete-unused: the level still uses %d tile meshes: nothing deleted" % len(acts))
            return finish(4)
        return delete_unused(args, old_paths, rep, finish, 0)
    # 3. the cell meshes, each with its tile mesh's material
    todo = [c for p in old_paths for c in children[p]]
    paths = B.import_meshes(dict(man, assets=todo), args.mesh_root, args.name, replace=True)
    if len(paths) != len(todo):
        log("imported %d of %d cell meshes: nothing placed" % (len(paths), len(todo)))
        return finish(4)
    by_asset = {c["asset"]: c for c in todo}
    for n, path in sorted(paths.items()):
        c = by_asset[n]
        mic = mats.get(c["split_from"])
        mesh = B.load_asset(path)
        if mic is not None:
            B.finish_mesh(mesh, mic, c["kind"], nanite=not args.no_nanite)
        unreal.EditorAssetLibrary.save_asset(path, only_if_is_dirty=False)
    log("imported and finished %d cell meshes" % len(paths))
    # 4. one actor per cell mesh where the tile's actor stood; the tile actors go
    eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    placed, removed = 0, 0
    for parent, opath in sorted(old_paths.items()):
        for old in acts.get(opath, []):
            folder = str(old.get_folder_path())
            tf = old.get_actor_transform()
            spatial = old.get_editor_property("is_spatially_loaded")
            try:
                hidden = bool(old.get_editor_property("hidden"))
            except Exception:
                hidden = False
            osmc = old.get_editor_property("static_mesh_component")
            cast = osmc.get_editor_property("cast_shadow")
            for c in children[parent]:
                a = B.spawn(world, unreal.StaticMeshActor, tf.translation, tf.rotation.rotator(),
                            "SM_" + c["asset"], folder or "Twin/%s" % c["kind"])
                if a is None:
                    rep["warnings"].append("could not place " + c["asset"])
                    continue
                a.set_actor_scale3d(tf.scale3d)
                smc = a.get_editor_property("static_mesh_component")
                smc.set_editor_property("mobility", unreal.ComponentMobility.STATIC)
                mesh = B.load_asset(paths[c["asset"]])
                if not smc.set_static_mesh(mesh):
                    smc.set_editor_property("static_mesh", mesh)
                smc.set_editor_property("cast_shadow", cast)
                a.set_editor_property("is_spatially_loaded", spatial)
                if hidden:
                    a.set_actor_hidden_in_game(True)
                placed += 1
            eas.destroy_actor(old)
            removed += 1
    rep["actors_placed"], rep["actors_removed"] = placed, removed
    log("placed %d cell actors, removed %d tile actors" % (placed, removed))
    if rep["warnings"]:
        log("warnings: %s" % rep["warnings"][:5])
        return finish(5)
    ok = B.save_all()
    rep["level_saved"] = bool(ok)
    log("saved level: %s" % ok)
    return delete_unused(args, old_paths, rep, finish, 0 if ok else 6)


def package_on_disk(pkg):
    """Whether a /Game/... package still has its file (the asset registry still lists the external actor packages
    of actors destroyed and saved in this session)."""
    pkg = str(pkg)
    if not pkg.startswith("/Game/"):
        return True
    base = os.path.join(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()), pkg[6:])
    return any(os.path.exists(base + ext) for ext in (".uasset", ".umap"))


def delete_unused(args, old_paths, rep, finish, rc):
    """5. the tile mesh assets, now unused."""
    deleted, kept = 0, []
    if not args.keep_old:
        for parent, opath in sorted(old_paths.items()):
            refs = [r for r in (unreal.EditorAssetLibrary.find_package_referencers_for_asset(opath, False) or [])
                    if not str(r).startswith(opath) and package_on_disk(r)]
            if refs:
                kept.append([parent, [str(r) for r in refs[:3]]])
                continue
            if unreal.EditorAssetLibrary.delete_asset(opath):
                deleted += 1
            else:
                kept.append([parent, "delete failed"])
    rep["tile_assets_deleted"], rep["tile_assets_kept"] = deleted, kept
    log("deleted %d tile mesh assets; kept %d%s" % (deleted, len(kept), (": %s" % kept[:3]) if kept else ""))
    return finish(rc)


def run():
    try:
        rc = main(sys.argv[1:] if len(sys.argv) > 1 else [])
    except SystemExit as exc:
        rc = exc.code if isinstance(exc.code, int) else 1
    except Exception:
        traceback.print_exc()
        unreal.log_error("%s FAILED\n%s" % (TAG, traceback.format_exc()))
        rc = 1
    print("%s exit %d" % (TAG, rc), flush=True)
    unreal.log("%s exit %d" % (TAG, rc))


run()     # -run=pythonscript does not run the script as __main__

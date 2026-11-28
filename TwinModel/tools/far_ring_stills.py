"""Drone-height stills of a baked twin with and without its far landscape ring, and what the ring costs to draw.

    python tools/far_ring_stills.py --port 2000 --level EhvCentre --out stills/ehv_centre

For each view (above the twin's centre at 60, 150 and 400 m looking N/E/S/W a little down, at its edge 40 m up
looking out, and a steep one over a corner of the seam) the camera renders the level with the ring (FR_* meshes) and
with the ring hidden (world.enable_environment_objects): ``<view>_ring.jpg`` / ``<view>_noring.jpg``. ``stills.json``
records per view the share of near-black pixels under the horizon (the black ground plane the ring replaces), the
mean brightness, the server's frame time with the camera on (ring on / off) and the GPU memory in use
(nvidia-smi, when there is one). Synchronous mode, 0.05 s steps, 200 warm-up ticks per view (streaming, exposure); the spectator (a World
Partition streaming source) moves with the camera so the twin's cells around it load.
Needs a carla wheel and a server with the level; never published by itself (realistic-images rule: look first).
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import subprocess
import time
from pathlib import Path

import numpy as np


def gpu_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        return int(out.split()[0])
    except Exception:  # noqa: BLE001
        return None


def ring_ids(world, min_extent_m: float = 1000.0):
    """Environment objects of the ring: named FR_*, or meshes larger than any twin tile (the ring's regions)."""
    import carla
    ids = []
    for o in world.get_environment_objects(carla.CityObjectLabel.Any):
        e = o.bounding_box.extent
        if "FR_" in o.name or max(e.x, e.y) > min_extent_m:
            ids.append(o.id)
    return ids


def views(ground_z: float, half: float):
    """(name, x, y, z, pitch, yaw) in UE metres / degrees (CARLA's left-handed x east, y south)."""
    out = []
    for h in (60, 150, 400):
        for name, yaw in (("n", -90), ("e", 0), ("s", 90), ("w", 180)):
            out.append((f"centre{h}_{name}", 0.0, 0.0, ground_z + h, -8.0 if h < 300 else -14.0, yaw))
    out.append(("edge40_out", half * 0.9, 0.0, ground_z + 40, -6.0, 0.0))
    out.append(("seam_corner", half + 200.0, half + 200.0, ground_z + 350, -55.0, -135.0))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--level", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--warm", type=int, default=200)
    ap.add_argument("--weather", default="ClearNoon")
    ap.add_argument("--only", default="", help="comma list of view names")
    args = ap.parse_args(argv)
    import carla
    from PIL import Image
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    c = carla.Client(args.host, args.port)
    c.set_timeout(900)
    world = c.get_world()
    if args.level not in world.get_map().name:
        t0 = time.time()
        world = c.load_world(args.level)
        print(f"loaded {args.level} in {time.time() - t0:.0f} s", flush=True)
    rec = {"level": args.level, "time": time.strftime("%F %T"), "gpu_mb_loaded": gpu_mb(), "views": []}
    settings = world.get_settings()
    orig = (settings.synchronous_mode, settings.fixed_delta_seconds)
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)
    world.set_weather(getattr(carla.WeatherParameters, args.weather))
    # the twin's ground height and size from its spawn points / map
    sps = world.get_map().get_spawn_points()
    gz = float(np.median([s.location.z for s in sps])) if sps else 17.0
    half = max(max(abs(s.location.x), abs(s.location.y)) for s in sps) if sps else 800.0
    ring = ring_ids(world)
    rec["ring_objects"] = len(ring)
    print(f"ground {gz:.1f} m, half size {half:.0f} m, {len(ring)} ring objects", flush=True)
    bp = world.get_blueprint_library().find("sensor.camera.rgb")
    bp.set_attribute("image_size_x", str(args.width))
    bp.set_attribute("image_size_y", str(args.height))
    bp.set_attribute("fov", "90")
    cam = world.spawn_actor(bp, carla.Transform(carla.Location(0, 0, gz + 100)))
    q: queue.Queue = queue.Queue()
    cam.listen(q.put)
    only = set(filter(None, args.only.split(",")))
    try:
        for name, x, y, z, pitch, yaw in views(gz, half):
            if only and name not in only:
                continue
            tf = carla.Transform(carla.Location(x, y, z), carla.Rotation(pitch=pitch, yaw=yaw))
            cam.set_transform(tf)
            # the spectator is a World Partition streaming source (spectator_as_ego): put it at the camera, or the
            # twin's own cells around the camera stay unloaded and render as an empty dark plane
            world.get_spectator().set_transform(tf)
            v = {"view": name, "pose": [x, y, z, pitch, yaw]}
            for state in ("ring", "noring"):
                if ring:
                    world.enable_environment_objects(ring, state == "ring")
                for _ in range(args.warm):
                    world.tick()
                    try:
                        q.get(timeout=30)
                    except queue.Empty:
                        pass
                times = []
                img = None
                for _ in range(20):
                    t0 = time.time()
                    world.tick()
                    img = q.get(timeout=60)
                    times.append(time.time() - t0)
                a = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)[:, :, :3][:, :, ::-1]
                Image.fromarray(np.ascontiguousarray(a)).save(out / f"{name}_{state}.jpg", quality=92)
                lum = a.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
                # under the horizon: the rows below the camera's horizon line (pitch down, 90 deg fov)
                hrow = int(args.height / 2 - math.tan(math.radians(-pitch)) * (args.width / 2) / math.tan(math.radians(45)))
                hrow = max(0, min(args.height - 1, hrow + 5))
                below = lum[hrow:]
                v[state] = {"frame_ms": round(1000 * float(np.median(times)), 1), "gpu_mb": gpu_mb(),
                            "black_below_horizon": round(float((below < 12).mean()), 4),
                            "mean_luma": round(float(lum.mean()), 1)}
                print(name, state, v[state], flush=True)
            rec["views"].append(v)
    finally:
        if ring:
            world.enable_environment_objects(ring, True)
        cam.stop()
        cam.destroy()
        settings = world.get_settings()
        settings.synchronous_mode, settings.fixed_delta_seconds = orig
        world.apply_settings(settings)
    on = [v["ring"]["frame_ms"] for v in rec["views"] if "ring" in v]
    off = [v["noring"]["frame_ms"] for v in rec["views"] if "noring" in v]
    rec["frame_ms_ring_median"] = float(np.median(on)) if on else None
    rec["frame_ms_noring_median"] = float(np.median(off)) if off else None
    (out / "stills.json").write_text(json.dumps(rec, indent=1))
    print("STILLS_DONE", json.dumps({k: rec[k] for k in ("frame_ms_ring_median", "frame_ms_noring_median",
                                                          "ring_objects")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

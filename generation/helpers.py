"""Cheap scene-space preflight and long-lived validation subprocess."""

import atexit
import json
import subprocess
from pathlib import Path

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


class Validator:
    def __init__(self, python):
        self.p = subprocess.Popen(
            [python, "-u", str(Path(__file__).with_name("worker.py"))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        atexit.register(self.close)

    def call(self, kind, out):
        self.p.stdin.write(json.dumps({"kind": kind, "directory": str(out)}) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("Validator unexpectedly exited")
        r = json.loads(line)
        if not r["ok"]:
            raise RuntimeError(r["error"])
        return r["result"]

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.close()
            try:
                self.p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.p.terminate()


def proxy_mask(scene, vessels):
    # Coarse straight-ray silhouette uses actual mesh triangles, including openings.
    w, h = scene.render.resolution_x, scene.render.resolution_y
    step = 6
    xs = np.arange(step / 2, w, step)
    ys = np.arange(step / 2, h, step)
    fx = w * scene.camera.data.lens / scene.camera.data.sensor_width
    cam = scene.camera.matrix_world
    trees = []
    for v in vessels:
        mesh = v.data
        bvh = BVHTree.FromPolygons(
            [q.co[:] for q in mesh.vertices], [p.vertices[:] for p in mesh.polygons]
        )
        inv = v.matrix_world.inverted()
        trees.append((bvh, inv @ scene.camera.location, inv.to_3x3() @ cam.to_3x3()))
    small = np.zeros((len(ys), len(xs)), dtype=bool)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            d = Vector(((x - w / 2) / fx, -(y - h / 2) / fx, -1))
            small[j, i] = any(
                t.ray_cast(o, (rot @ d).normalized())[0] is not None
                for t, o, rot in trees
            )
    return np.repeat(np.repeat(small, step, axis=0), step, axis=1)[:h, :w]


def projected_box(scene, points):
    from bpy_extras.object_utils import world_to_camera_view

    q = [world_to_camera_view(scene, scene.camera, p) for p in points]
    if not q or any(v.z <= 0 for v in q):
        raise ValueError("Projection behind camera")
    return (
        min(v.x for v in q),
        min(v.y for v in q),
        max(v.x for v in q),
        max(v.y for v in q),
    )


def layout_screen(scene, vessels, objects, out):
    mask = proxy_mask(scene, vessels)
    area = float(mask.mean())
    if not 0.075 <= area <= 0.33:
        raise ValueError("Preflight glass area outside conservative bounds")
    if objects:
        y, x = np.nonzero(mask)
        a = projected_box(
            scene, [o.matrix_world @ Vector(p) for o in objects for p in o.bound_box]
        )
        ratioh = (a[3] - a[1]) * scene.render.resolution_y / (y.max() - y.min() + 1)
        ratiow = (a[2] - a[0]) * scene.render.resolution_x / (x.max() - x.min() + 1)
        if ratioh < 0.39 or ratiow < 0.34:
            raise ValueError("Preflight content too small")
    np.save(out / "preflight_mask.npy", mask)
    return {"glass_proxy_fraction": area}


def paired_signature(scene, removed):
    import hashlib

    excluded = {o.name for o in removed}
    values = [
        (
            o.name,
            [round(v, 7) for row in o.matrix_world for v in row],
            o.hide_render,
            str(o.data.name) if o.data else None,
        )
        for o in scene.objects
        if o.name not in excluded
    ]
    value = dict(
        camera=[list(r) for r in scene.camera.matrix_world],
        lens=scene.camera.data.lens,
        exposure=scene.view_settings.exposure,
        frame=scene.frame_current,
        objects=sorted(values),
    )
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


_CAVITIES = {}


def cavity(mesh, scale):
    key = mesh.as_pointer()
    if key in _CAVITIES:
        if _CAVITIES[key] is None:
            raise ValueError("Cached unsupported cavity")
        return _CAVITIES[key]
    import math

    bvh = BVHTree.FromPolygons(
        [v.co[:] for v in mesh.vertices], [p.vertices[:] for p in mesh.polygons]
    )
    lo = Vector(tuple(min(v.co[i] for v in mesh.vertices) for i in range(3)))
    hi = Vector(tuple(max(v.co[i] for v in mesh.vertices) for i in range(3)))
    best = None
    for ix in [-0.2, -0.1, 0, 0.1, 0.2]:
        for iy in [-0.1, 0, 0.1]:
            cx = (lo.x + hi.x) / 2 + ix * (hi.x - lo.x)
            cy = (lo.y + hi.y) / 2 + iy * (hi.y - lo.y)
            hit, n, _, _ = bvh.ray_cast(
                Vector((cx, cy, hi.z + 0.02 / scale)), Vector((0, 0, -1))
            )
            if hit is None or n.z < 0.1 or hit.z > lo.z + (hi.z - lo.z) * 0.35:
                continue
            rmin = 1e20
            floor = hit.z
            good = True
            for j in range(9):
                z = floor + 0.002 / scale + (hi.z - floor) * 0.88 * j / 8
                for k in range(24):
                    t = 2 * math.pi * k / 24
                    direction = Vector((math.cos(t), math.sin(t), 0))
                    p, n, _, dist = bvh.ray_cast(Vector((cx, cy, z)), direction)
                    if p is None or n.dot(direction) > -0.05:
                        good = False
                        break
                    rmin = min(rmin, dist)
                if not good:
                    break
            if good and (best is None or rmin > best["rmin"]):
                best = dict(bvh=bvh, lo=lo, hi=hi, cx=cx, cy=cy, floor=floor, rmin=rmin)
    _CAVITIES[key] = best
    if best is None:
        raise ValueError("No supported cavity after geometric preflight")
    return best

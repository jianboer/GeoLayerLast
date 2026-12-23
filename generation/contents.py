"""Production content pairs in original LayeredFlow rooms, inherited split."""

import argparse
import importlib.util
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import Validator, cavity, layout_screen, paired_signature
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


liquid = load(
    "liquid",
    str(
        PROJECT
        / "generation_versions/layeredflow_liquid_v1_20261019/scene_sources/liquid/render_liquid_variants.py"
    ),
)
demo = load(
    "demo",
    str(
        PROJECT
        / "generation_versions/container_contents_demo_v1_20261023/render_demo.py"
    ),
)
assets = load("assets", str(HERE / "assets.py"))


def normalize(out):
    for p in out.iterdir():
        if p.suffix in [".png", ".exr"] and re.search(r"_\d{4}$", p.stem):
            p.replace(p.with_name(re.sub(r"_\d{4}$", "", p.stem) + p.suffix))


def run(a):
    job = json.loads(a.job.read_text())
    a.output_root = Path(job["items"][0]["output"]).parents[1]
    a.scene_id = job["scene_id"]
    a.revision = 6
    a.pipeline_revision = 18
    a.seed = 2026102301
    a.max_wall_mm = 4.0
    a.max_wall_ratio = 0.06
    a.width = 640
    a.height = 360
    a.production = True
    a.flat_glass = False
    a.display_layout = False
    ctx = liquid.bootstrap(a)
    s = ctx["scene"]
    scale = ctx["spec"]["meters_per_world_unit"]
    s.cycles.samples = a.samples
    s.render.use_persistent_data = True
    s.frame_set(1)
    bpy.context.preferences.filepaths.save_version = 0
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    s.cycles.device = "GPU"
    s.view_layers[0].use_pass_object_index = True
    s.view_layers[0].use_pass_z = True
    from native import object_bounds, restore_glass_material

    validator = Validator(a.postprocess_python)
    for item in job["items"]:
        out = Path(item["output"])
        out.mkdir(parents=True, exist_ok=True)
        if (out / "quality.json").exists():
            continue
        objects = []
        changed = []
        start = time.monotonic()
        try:
            parent = item["parent"]
            rng = random.Random(item["seed"])
            selected, targets, changed, lighting = liquid.replay(
                ctx, parent["row"], parent["record"]
            )
            candidates = [
                o
                for o in selected
                if parent["record"]["visible_variants"].get(o.name)
                in ["wide_tumbler", "handled_mug"]
            ]
            if not candidates:
                raise ValueError("No supported candidate vessel")
            preferred = [
                o
                for o in candidates
                if parent["record"]["visible_variants"].get(o.name) == "wide_tumbler"
            ]
            if preferred:
                candidates = preferred
            vessel = candidates[item["seed"] % len(candidates)]
            variant = parent["record"]["visible_variants"][vessel.name]
            for o in selected:
                if o != vessel:
                    o.hide_render = o.hide_viewport = True
            cv = cavity(vessel.data, scale)
            bvh = cv["bvh"]
            hi = cv["hi"]
            cx = cv["cx"]
            cy = cv["cy"]
            floor = cv["floor"]
            rmin = cv["rmin"]
            usable = (hi.z - floor) * rng.uniform(0.76, 0.88)
            zbase = floor + 0.002 / scale
            # Moderate new viewpoints keep substantial original room context.
            low, high = object_bounds([vessel])
            focus = (low + high) * 0.5
            direction = (s.camera.location - focus).normalized()
            direction = Matrix.Rotation(rng.uniform(-0.18, 0.18), 3, "Z") @ direction
            target_fraction = rng.uniform(0.51, 0.68)
            distance = (
                (high.z - low.z)
                * parent["record"]["camera"]["fy"]
                / (360 * target_fraction)
            )
            s.camera.location = focus + direction * max(distance, 0.07 / scale)
            s.camera.rotation_euler = (
                (focus - s.camera.location).to_track_quat("-Z", "Y").to_euler()
            )
            bpy.context.view_layer.update()
            rough = rng.choice([0.008, 0.015, 0.025, 0.04, 0.06])
            ior = rng.uniform(1.44, 1.52)
            for slot in vessel.material_slots:
                if slot.material and slot.material.use_nodes:
                    for n in slot.material.node_tree.nodes:
                        if n.type == "BSDF_PRINCIPLED":
                            n.inputs["Roughness"].default_value = rough
                            n.inputs["IOR"].default_value = ior
            objects = assets.create(item["family"], item["seed"])
            bpy.context.view_layer.update()
            points = [o.matrix_world @ v.co for o in objects for v in o.data.vertices]
            z0 = min(v.z for v in points)
            z1 = max(v.z for v in points)
            rad = max(math.hypot(v.x, v.y) for v in points)
            fit = min(usable / (z1 - z0), rmin * rng.uniform(0.82, 0.91) / rad)
            localcam = vessel.matrix_world.inverted() @ s.camera.location
            angle = (
                math.atan2(localcam.y - cy, localcam.x - cx)
                + math.pi / 2
                + rng.uniform(-0.3, 0.3)
            )
            local = (
                Matrix.Translation(Vector((cx, cy, zbase - fit * z0)))
                @ Matrix.Rotation(angle, 4, "Z")
                @ Matrix.Scale(fit, 4)
            )
            world = vessel.matrix_world @ local
            support = {}
            if item["category"] == "behind_fully_covered":
                center = vessel.matrix_world @ Vector((cx, cy, zbase + usable * 0.45))
                away = center - s.camera.location
                away.z = 0
                away.normalize()
                world = (
                    Matrix.Translation(away * (rmin * rng.uniform(2.3, 2.8))) @ world
                )
            for o in objects:
                o.matrix_world = world @ o.matrix_world
            bpy.context.view_layer.update()
            points = [o.matrix_world @ v.co for o in objects for v in o.data.vertices]
            inv = vessel.matrix_world.inverted()
            if item["category"] == "inside_objects":
                clearance = []
                for q in points:
                    q = inv @ q
                    r = math.hypot(q.x - cx, q.y - cy)
                    if q.z < floor or q.z >= hi.z:
                        raise ValueError("Outside cavity height")
                    if r < 1e-8:
                        continue
                    h, _, _, d = bvh.ray_cast(
                        Vector((cx, cy, q.z)),
                        Vector(((q.x - cx) / r, (q.y - cy) / r, 0)),
                    )
                    if h is None or d <= r:
                        raise ValueError("Content intersects inner wall")
                    clearance.append((d - r) * scale)
                physical = {
                    "inside_inner_wall": True,
                    "minimum_side_clearance_m": min(clearance),
                    "floor_clearance_m": (min((inv @ q).z for q in points) - floor)
                    * scale,
                }
            else:
                # Check support below the complete footprint; hide augmentation geometry in ray tests.
                low = min(q.z for q in points)
                xmin, xmax = min(q.x for q in points), max(q.x for q in points)
                ymin, ymax = min(q.y for q in points), max(q.y for q in points)
                for o in [vessel] + objects:
                    o.hide_viewport = True
                bpy.context.view_layer.update()
                dg = bpy.context.evaluated_depsgraph_get()
                solution = None
                side = Vector((-away.y, away.x, 0))
                for forward in [0, -0.3, 0.3, 0.6]:
                    for lateral in [0, -0.25, 0.25, -0.5, 0.5]:
                        delta = away * (rmin * forward) + side * (rmin * lateral)
                        hits = []
                        for x, y in [
                            ((xmin + xmax) / 2, (ymin + ymax) / 2),
                            (xmin, ymin),
                            (xmin, ymax),
                            (xmax, ymin),
                            (xmax, ymax),
                        ]:
                            ok, loc, normal, _, hit, _ = s.ray_cast(
                                dg,
                                Vector((x + delta.x, y + delta.y, low + 0.04 / scale)),
                                Vector((0, 0, -1)),
                            )
                            if not ok or normal.z < 0.7:
                                break
                            hits.append((loc.z, hit.name))
                        if (
                            len(hits) < 5
                            or (max(v[0] for v in hits) - min(v[0] for v in hits))
                            * scale
                            > 0.004
                        ):
                            continue
                        shift = max(v[0] for v in hits) + 0.0002 / scale - low
                        if abs(shift) * scale > 0.035:
                            continue
                        # Approximate projected containment with real triangle ray tests before rendering.
                        shiftvec = delta + Vector((0, 0, shift))
                        sampled = points[:: max(1, len(points) // 128)]
                        covered = 0
                        for q in sampled:
                            q = q + shiftvec
                            ray = q - s.camera.location
                            h, _, _, _ = bvh.ray_cast(
                                inv @ s.camera.location,
                                (inv.to_3x3() @ ray).normalized(),
                            )
                            covered += int(
                                h is not None
                                and (vessel.matrix_world @ h - s.camera.location).length
                                < ray.length
                            )
                        if covered / len(sampled) < 0.97:
                            continue
                        solution = (delta, shift, hits)
                        break
                    if solution:
                        break
                if not solution:
                    raise ValueError(
                        "No fully covered supported behind placement after20 cheap probes"
                    )
                delta, shift, hits = solution
                for o in [vessel] + objects:
                    o.hide_viewport = False
                for o in objects:
                    o.location += delta + Vector((0, 0, shift))
                support = {
                    "support_objects": sorted({n for z, n in hits}),
                    "vertical_shift_m": shift * scale,
                    "horizontal_shift_m": [delta.x * scale, delta.y * scale],
                    "footprint_rays": 5,
                    "floor_clearance_m": 0.0002,
                }
                physical = {"behind_container": True}
            bpy.context.view_layer.update()
            for o in s.objects:
                o.pass_index = 0
            vessel.pass_index = 1
            for o in objects:
                o.pass_index = 2
            layout = layout_screen(s, [vessel], objects, out)
            signature = paired_signature(s, [vessel])
            fx = 640 * s.camera.data.lens / s.camera.data.sensor_width
            meta = dict(
                preview_only=False,
                source_blend=parent["record"]["source_blend"],
                source_scene_id=a.scene_id,
                scene_group=parent["row"]["scene_group"],
                inherited_split=parent["row"]["split"],
                parent_sample_id=parent["row"]["sample_id"],
                mode=item["category"],
                content_family=item["family"],
                container_variant=variant,
                seed=item["seed"],
                meters_per_world_unit=scale,
                camera={"fx": fx, "fy": fx, "cx": 320.0, "cy": 180.0},
                camera_matrix=[list(r) for r in s.camera.matrix_world],
                lens_mm=s.camera.data.lens,
                resolution=[640, 360],
                samples=a.samples,
                glass_roughness=rough,
                glass_ior=ior,
                physical_check=physical,
                support_audit=support,
                paired_lighting=lighting,
                render_seconds=time.monotonic() - start,
                generator_revision="fast_v2",
                layout_preflight=layout,
                opaque_retained_in_clean=True,
                removed_objects=[vessel.name],
                retained_objects=[o.name for o in objects],
                job_manifest=str(a.job),
                target_policy="Remove container only; retain opaque contents and original room",
            )
            (out / "render_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
            vessel.hide_render = vessel.hide_viewport = True
            bpy.context.view_layer.update()
            demo.outputs(s, out, "without")
            bpy.ops.render.render()
            normalize(out)
            result = validator.call("preflight", out)
            if not result["eligible"]:
                raise ValueError("Clean-first rejection: " + str(result["reasons"]))
            vessel.hide_render = vessel.hide_viewport = False
            bpy.context.view_layer.update()
            demo.outputs(s, out, "with")
            bpy.ops.render.render()
            normalize(out)
            meta["paired_scene_integrity"] = signature == paired_signature(s, [vessel])
            meta["render_seconds"] = time.monotonic() - start
            (out / "render_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
            quality = validator.call("finalize", out)
            print(
                "CONTENTS_QUALITY",
                out.name,
                quality["valid"],
                quality["rejection_reasons"],
                flush=True,
            )
        except Exception as e:
            (out / "quality.json").write_text(
                json.dumps({"valid": False, "reason": str(e)}) + "\n"
            )
            for f in out.iterdir():
                if f.suffix in [".exr", ".npy"]:
                    f.unlink()
            print("CONTENTS_REJECTED", out.name, str(e), flush=True)
        finally:
            for o in objects:
                if o.name in bpy.data.objects:
                    bpy.data.objects.remove(o, do_unlink=True)
            for mat, original, _ in reversed(changed):
                restore_glass_material(mat, original)
            bpy.context.view_layer.update()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--job", type=Path, required=True)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--postprocess-python", required=True)
    run(p.parse_args(sys.argv[sys.argv.index("--") + 1 :]))

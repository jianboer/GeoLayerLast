"""Seeded room-related content, with real geometry and reproducible appearance."""

import colorsys
import importlib.util
import random
from pathlib import Path

import bpy
from mathutils import Matrix

p = (
    Path(__file__).resolve().parents[1]
    / "layeredflow_contents_preview_20261023/diverse_contents.py"
)
s = importlib.util.spec_from_file_location("preview_assets", p)
base = importlib.util.module_from_spec(s)
s.loader.exec_module(base)
FAMILIES = [
    "stationery",
    "books",
    "plant",
    "grapes",
    "stones",
    "citrus",
    "cosmetics",
    "candles",
    "utensils",
]


def cylinder(name, r, h, z, m, xy=(0, 0)):
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=32, radius=r, depth=h, location=(*xy, z)
    )
    o = bpy.context.object
    o.name = name
    o.data.materials.append(m)
    return o


def create(family, seed):
    rng = random.Random(seed)
    if family in FAMILIES[:5]:
        out = base.create(family)
    elif family == "citrus":
        out = []
        m = base.mat("Citrus rind", (0.65, 0.24, 0.012), 0.6)
        for i in range(rng.randint(3, 5)):
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=24,
                ring_count=16,
                radius=0.021,
                location=((i % 2 - 0.5) * 0.035, 0, 0.023 + (i // 2) * 0.037),
            )
            o = bpy.context.object
            o.name = "Small citrus fruit"
            o.scale = (1, 0.86, 1.15)
            o.data.materials.append(m)
            out.append(o)
    elif family == "cosmetics":
        out = []
        for i in range(rng.randint(3, 5)):
            h = rng.uniform(0.065, 0.105)
            x = (i - 1.5) * 0.016
            m = base.mat(
                "Cosmetic opaque packaging" + str(i),
                [(0.13, 0.22, 0.28), (0.65, 0.40, 0.26), (0.25, 0.14, 0.20)][i % 3],
                0.3,
            )
            out += [
                cylinder("Opaque cosmetic tube", 0.0065, h, h / 2, m, (x, 0)),
                cylinder(
                    "Cosmetic cap",
                    0.0075,
                    0.012,
                    h + 0.006,
                    base.mat("Dark cap" + str(i), (0.035, 0.04, 0.045), 0.35),
                    (x, 0),
                ),
            ]
    elif family == "candles":
        out = []
        m = base.mat("Unlit cream candle wax", (0.78, 0.69, 0.50), 0.55)
        dark = base.mat("Unlit cotton wick", (0.035, 0.025, 0.016), 0.9)
        for i in range(rng.randint(3, 5)):
            h = rng.uniform(0.065, 0.11)
            xy = ((i % 2 - 0.5) * 0.028, (i // 2 - 0.5) * 0.025)
            out += [
                cylinder("Unlit wax candle", 0.011, h, h / 2, m, xy),
                cylinder("Candle wick", 0.0008, 0.005, h + 0.0025, dark, xy),
            ]
    elif family == "utensils":
        out = []
        m = base.mat("Wooden kitchen utensils", (0.37, 0.19, 0.065), 0.65)
        for i in range(rng.randint(3, 5)):
            x = (i - 1.5) * 0.014
            h = rng.uniform(0.09, 0.12)
            out.append(cylinder("Wooden spoon handle", 0.0025, h, h / 2, m, (x, 0)))
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=20, ring_count=12, radius=1, location=(x, 0, h + 0.012)
            )
            o = bpy.context.object
            o.name = "Wooden spoon bowl"
            o.scale = (0.007, 0.003, 0.014)
            o.data.materials.append(m)
            out.append(o)
    else:
        raise ValueError(family)
    # Preserve parts' relative transforms; change assembly proportions and palette.
    bpy.context.view_layer.update()
    transform = Matrix.Diagonal(
        (rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.15), rng.uniform(0.9, 1.16), 1)
    )
    for o in out:
        o.matrix_world = transform @ o.matrix_world
    seen = set()
    for o in out:
        for m in o.data.materials:
            if not m or m.name in seen or not m.use_nodes:
                continue
            seen.add(m.name)
            n = m.node_tree.nodes.get("Principled BSDF")
            if n:
                c = n.inputs["Base Color"].default_value
                h, s, v = colorsys.rgb_to_hsv(*c[:3])
                c[:3] = colorsys.hsv_to_rgb(
                    (h + rng.uniform(-0.035, 0.035)) % 1,
                    min(1, s * rng.uniform(0.8, 1.15)),
                    min(0.9, v * rng.uniform(0.8, 1.1)),
                )
    return out

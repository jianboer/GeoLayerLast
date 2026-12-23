import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys

import bmesh
import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

sys.path.insert(0, os.path.dirname(__file__))
from pair import (
    aim_camera,
    configure_cycles,
    descendants,
    file_output,
    render_layers_node,
    setup_visible_nodes,
)

TARGET_POLICY_NAME = "transparent_vessel_whitelist_v3"
TARGET_MATERIAL_POLICY_NAME = "colorless_clear_glass_v1"
BACKGROUND_POLICY_NAME = "texture_preserving_diffuse_background_v3_safe_albedo"
TARGET_CATEGORY_TERMS = {
    "bottle": {"bottle", "botella", "flask", "beaker", "vial", "decanter", "carafe"},
    "cup": {
        "cup",
        "mug",
        "goblet",
        "tumbler",
        "glass",
        "wineglass",
        "copa",
        "vaso",
        "taza",
    },
    "bowl": {"bowl", "cuenco"},
    "vase": {"vase", "vazo", "jarron"},
    "container": {
        "container",
        "jar",
        "pitcher",
        "jug",
        "vessel",
        "frasco",
        "jarra",
        "recipiente",
    },
}

# Semantic vessel collections shipped with LayeredFlow's kitchen asset library.
# The fixed allow-list prevents arbitrary movable meshes (chairs, taps, lamps,
# etc.) from becoming transparent merely because of a generic object name.
TARGET_ASSET_SPECS = {
    "BigBowl": ("bowl", ("cleanable_movable.005",)),
    "Bottle.001": ("bottle", ("movable.033",)),
    "Bottle.002": ("bottle", ("movable.022",)),
    "Bottle.003": ("bottle", ("movable.059",)),
    "Bowl": ("bowl", ("cleanable_movable.022",)),
    "Bowl.001": ("bowl", ("cleanable_movable.003",)),
    "Bowl.002": ("bowl", ("cleanable_movable.002",)),
    "Bowl1": ("bowl", ("Bowl_Stack_Cubic",)),
    "Bowl2": ("bowl", ("BOWLS",)),
    "Container": ("container", ("cleanable_Plane.017",)),
    "Cup": ("cup", ("movable.050",)),
    "Cup.001": ("cup", ("movable.028",)),
    "Cup.002": ("cup", ("movable.023",)),
    "Cup.003": ("cup", ("movable_Coffe Cup",)),
    "Cup1": ("cup", ("Cup-Large-White",)),
    "Cup2": ("cup", ("Cup-Small-Glass",)),
    "Cup3": ("cup", ("Dishes.002",)),
    "Glass": ("cup", ("Drinking_Glass",)),
    "Jar1": ("container", ("kitchen.preserving.jar.small",)),
    "Jar2": ("container", ("kitchen.preserving.jar.angled",)),
    "Jar3": ("container", ("kitchen.preserving.jar.large",)),
    "Jar4": ("container", ("Glas Jar_Round_Poly",)),
    "Jar5": ("container", ("Glas Jar_roundwithCorners_empty",)),
    "Jar6": ("container", ("GlassJar_roundwithCorners_&_Filling",)),
    "Jar7": ("container", ("Glas Jar_Round_Procedural",)),
    "Jar8": ("container", ("Storage-Glass-1",)),
    "Vase": ("vase", ("cleanable_movable.001",)),
    "Vase.001": ("vase", ("movable.002",)),
    "Vase.002": ("vase", ("movable.004",)),
    "Vase.003": ("vase", ("movable_cleanable_vazo.001",)),
    "Vase.004": ("vase", ("movable_Gold Vase",)),
}


def normalized_words(value):
    value = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", value or "")
    value = re.sub(r"(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])", " ", value)
    return set(re.sub(r"[^a-z0-9]+", " ", value.lower()).split())


def collection_names(obj):
    names = []

    def visit(collection, ancestors):
        path = ancestors + [collection.name]
        if collection.objects.get(obj.name) is not None:
            names.extend(path)
        for child in collection.children:
            visit(child, path)

    visit(bpy.context.scene.collection, [])
    return sorted(set(names))


def object_ancestors(obj):
    result = []
    current = obj.parent
    while current is not None:
        result.append(current)
        current = current.parent
    return result


def target_semantics(obj):
    if obj.get("counterfactual_category"):
        category = obj["counterfactual_category"]
        source = obj.get("counterfactual_source_collection", obj.name)
        return {
            category: [{"source": f"asset_collection:{source}", "terms": [category]}]
        }
    descriptors = []
    current = obj
    while current is not None:
        descriptors.append(f"object:{current.name}")
        if getattr(current, "data", None) is not None:
            descriptors.append(f"data:{current.data.name}")
        current = current.parent
    for child in descendants(obj)[1:]:
        descriptors.append(f"descendant:{child.name}")
        if getattr(child, "data", None) is not None:
            descriptors.append(f"descendant_data:{child.data.name}")
    descriptors.extend(f"collection:{name}" for name in collection_names(obj))

    matches = {}
    for descriptor in descriptors:
        words = normalized_words(descriptor.split(":", 1)[1])
        for category, terms in TARGET_CATEGORY_TERMS.items():
            matched = sorted(words & terms)
            if matched:
                matches.setdefault(category, []).append(
                    {"source": descriptor, "terms": matched}
                )
    return matches


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :]
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--scene-id", type=int, required=True)
    parser.add_argument("--scene-config", required=True)
    parser.add_argument("--num-samples", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20240905)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=576)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--adaptive-threshold", type=float, default=0.005)
    parser.add_argument("--pixel-filter-width", type=float, default=0.5)
    parser.add_argument("--min-mask-fraction", type=float, default=0.03)
    parser.add_argument("--max-mask-fraction", type=float, default=0.30)
    parser.add_argument("--max-attempt-factor", type=int, default=30)
    parser.add_argument("--postprocess-python")
    parser.add_argument("--dilation-kernel", type=int, default=21)
    parser.add_argument("--dilation-iterations", type=int, default=1)
    parser.add_argument("--max-depth-m", type=float, default=100.0)
    parser.add_argument("--use-fill-light", action="store_true")
    return parser.parse_args(argv)


def socket_by_names(node, names):
    for name in names:
        socket = node.inputs.get(name)
        if socket is not None:
            return socket
    return None


def copy_socket_source(tree, source_socket, destination_socket, fallback=None):
    if source_socket is not None and source_socket.is_linked:
        tree.links.new(source_socket.links[0].from_socket, destination_socket)
        return
    if source_socket is not None and fallback is not None:
        try:
            destination_socket.default_value = tuple(source_socket.default_value)
            return
        except (TypeError, ValueError):
            pass
    if fallback is not None:
        destination_socket.default_value = fallback


def set_unlinked_scalar(tree, socket, value):
    if socket is None:
        return False
    for link in list(socket.links):
        tree.links.remove(link)
    socket.default_value = value
    return True


def safe_constant_albedo(value):
    """Keep source hue while preventing flat numerical black/white surfaces."""
    channels = []
    for channel in tuple(value)[:3]:
        channel = float(channel)
        if not math.isfinite(channel):
            channel = 0.5
        channels.append(min(max(channel, 0.035), 0.94))
    while len(channels) < 3:
        channels.append(0.5)
    return tuple(channels) + (1.0,)


def preserve_or_sanitize_color(
    tree, source_socket, destination_socket, fallback, stats
):
    if source_socket is not None and source_socket.is_linked:
        tree.links.new(source_socket.links[0].from_socket, destination_socket)
        stats["texture_color_links_preserved"] += 1
        return
    source = source_socket.default_value if source_socket is not None else fallback
    safe = safe_constant_albedo(source)
    original = tuple(float(channel) for channel in tuple(source)[:3])
    destination_socket.default_value = safe
    stats["constant_albedos_checked"] += 1
    if any(abs(a - b) > 1e-7 for a, b in zip(original, safe[:3])):
        stats["constant_albedos_remapped"] += 1


def replace_reflective_shader(tree, node, fallback_color, stats):
    """Replace one reflective closure without flattening the surrounding graph."""
    diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.label = "Counterfactual matte replacement"
    preserve_or_sanitize_color(
        tree,
        socket_by_names(node, ("Color", "Base Color")),
        diffuse.inputs["Color"],
        fallback_color,
        stats,
    )
    copy_socket_source(
        tree,
        socket_by_names(node, ("Normal",)),
        diffuse.inputs["Normal"],
    )
    diffuse.inputs["Roughness"].default_value = 0.65
    shader_output = next(
        (output for output in node.outputs if output.type == "SHADER"), None
    )
    if shader_output is not None:
        for link in list(shader_output.links):
            tree.links.new(diffuse.outputs["BSDF"], link.to_socket)
    tree.nodes.remove(node)


def sanitize_node_tree(tree, fallback_color, visited, stats):
    if tree is None or tree.as_pointer() in visited:
        return
    visited.add(tree.as_pointer())
    for node in list(tree.nodes):
        if node.type == "GROUP" and node.node_tree is not None:
            sanitize_node_tree(node.node_tree, fallback_color, visited, stats)
            continue
        if node.type == "BSDF_PRINCIPLED":
            base_color = socket_by_names(node, ("Base Color",))
            if base_color is not None:
                if base_color.is_linked:
                    stats["texture_color_links_preserved"] += 1
                else:
                    safe = safe_constant_albedo(base_color.default_value)
                    original = tuple(
                        float(channel) for channel in base_color.default_value[:3]
                    )
                    base_color.default_value = safe
                    stats["constant_albedos_checked"] += 1
                    if any(abs(a - b) > 1e-7 for a, b in zip(original, safe[:3])):
                        stats["constant_albedos_remapped"] += 1
            changed = 0
            changed += int(
                set_unlinked_scalar(tree, socket_by_names(node, ("Metallic",)), 0.0)
            )
            changed += int(
                set_unlinked_scalar(
                    tree,
                    socket_by_names(node, ("Transmission Weight", "Transmission")),
                    0.0,
                )
            )
            changed += int(
                set_unlinked_scalar(
                    tree, socket_by_names(node, ("Coat Weight", "Clearcoat")), 0.0
                )
            )
            changed += int(
                set_unlinked_scalar(
                    tree, socket_by_names(node, ("Specular IOR Level", "Specular")), 0.0
                )
            )
            changed += int(
                set_unlinked_scalar(tree, socket_by_names(node, ("Roughness",)), 0.75)
            )
            stats["principled_inputs_sanitized"] += changed
        elif node.type in {
            "BSDF_GLOSSY",
            "BSDF_ANISOTROPIC",
            "BSDF_GLASS",
            "BSDF_REFRACTION",
        }:
            stats["closures_replaced"][node.type] = (
                stats["closures_replaced"].get(node.type, 0) + 1
            )
            replace_reflective_shader(tree, node, fallback_color, stats)
        elif node.type == "BSDF_DIFFUSE":
            set_unlinked_scalar(tree, socket_by_names(node, ("Roughness",)), 0.65)
            stats["diffuse_closures_normalized"] += 1
        elif node.type == "EMISSION":
            stats["emission_nodes_preserved"] += 1
        elif node.type == "BSDF_TRANSPARENT":
            stats["transparent_nodes_preserved"] += 1
        elif node.type == "HOLDOUT":
            stats["holdout_nodes_preserved"] += 1


def make_material_diffuse_only(material, visited, stats):
    """Remove reflective closures while retaining textures, alpha and emission."""
    material.use_nodes = True
    fallback = tuple(material.diffuse_color[:3]) + (1.0,)
    if material.node_tree is None:
        return
    before = (
        stats["principled_inputs_sanitized"],
        sum(stats["closures_replaced"].values()),
        stats["diffuse_closures_normalized"],
    )
    sanitize_node_tree(material.node_tree, fallback, visited, stats)
    after = (
        stats["principled_inputs_sanitized"],
        sum(stats["closures_replaced"].values()),
        stats["diffuse_closures_normalized"],
    )
    if after != before:
        stats["materials_modified"] += 1


def sanitize_source_scene(scene):
    """Make source surfaces matte without destroying colour/alpha node graphs."""
    source_objects = list(scene.objects)
    for obj in source_objects:
        obj.pass_index = 0

    materials = {}
    for obj in source_objects:
        if obj.type not in {"MESH", "CURVE", "SURFACE", "FONT", "META"}:
            continue
        for slot in obj.material_slots:
            if slot.material is not None:
                materials[slot.material.name_full] = slot.material

    stats = {
        "principled_inputs_sanitized": 0,
        "closures_replaced": {},
        "diffuse_closures_normalized": 0,
        "emission_nodes_preserved": 0,
        "transparent_nodes_preserved": 0,
        "holdout_nodes_preserved": 0,
        "materials_modified": 0,
        "texture_color_links_preserved": 0,
        "constant_albedos_checked": 0,
        "constant_albedos_remapped": 0,
    }
    visited = set()
    for material in materials.values():
        make_material_diffuse_only(material, visited, stats)
    bpy.context.view_layer.update()
    return {
        "policy": BACKGROUND_POLICY_NAME,
        "source_object_count": len(source_objects),
        "material_count": len(materials),
        **stats,
        "source_pass_indices_cleared": True,
    }


def setup_removed_nodes_with_residual_mask(scene, output_dir):
    tree = scene.node_tree
    tree.nodes.clear()
    layers = render_layers_node(scene, tree)
    rgb = file_output(
        tree.nodes, "without_rgb", output_dir, "without_rgb_", "PNG", "RGB", "8"
    )
    depth = file_output(
        tree.nodes,
        "without_depth",
        output_dir,
        "without_depth_",
        "OPEN_EXR",
        "RGB",
        "32",
    )
    depth.format.exr_codec = "ZIP"
    residual = file_output(
        tree.nodes,
        "removed_target_mask",
        output_dir,
        "removed_target_mask_",
        "PNG",
        "BW",
        "8",
    )
    threshold = tree.nodes.new("CompositorNodeMath")
    threshold.operation = "GREATER_THAN"
    threshold.inputs[1].default_value = 0.5
    tree.links.new(layers.outputs["Image"], rgb.inputs[0])
    tree.links.new(layers.outputs["Depth"], depth.inputs[0])
    tree.links.new(layers.outputs["IndexOB"], threshold.inputs[0])
    tree.links.new(threshold.outputs[0], residual.inputs[0])


def candidate_objects(scene):
    pattern = re.compile(r"(?:cleanable|clearable|movable)", re.IGNORECASE)
    all_candidates = []
    preferred = []
    for obj in sorted(scene.objects, key=lambda item: len(object_ancestors(item))):
        if obj.type not in {"MESH", "CURVE"}:
            continue
        if obj.hide_render or not pattern.search(obj.name):
            continue
        if any(pattern.search(parent.name) for parent in object_ancestors(obj)):
            continue
        dims = Vector(obj.dimensions)
        longest = max(dims)
        aspect = longest / max(min(dims), 1e-5)
        if min(dims) <= 1e-5 or aspect > 80:
            continue
        all_candidates.append(obj)
        if 0.03 <= longest <= 1.50 and aspect <= 30:
            preferred.append(obj)
    return preferred or all_candidates


def category_for_label(label):
    words = normalized_words(label)
    for category, terms in TARGET_CATEGORY_TERMS.items():
        if words & terms:
            return category
    return None


def hierarchy_bounds(objects):
    points = []
    for obj in objects:
        if obj.type not in {"MESH", "CURVE"}:
            continue
        points.extend(obj.matrix_world @ Vector(corner) for corner in obj.bound_box)
    if not points:
        raise RuntimeError("Target hierarchy has no renderable geometry")
    lower = Vector(tuple(min(point[axis] for point in points) for axis in range(3)))
    upper = Vector(tuple(max(point[axis] for point in points) for axis in range(3)))
    return lower, upper


def hierarchy_center_and_extent(objects):
    lower, upper = hierarchy_bounds(objects)
    return (lower + upper) * 0.5, upper - lower


def create_asset_root(scene, name, category, source_collection, members, all_members):
    root = bpy.data.objects.new(name, None)
    root["counterfactual_category"] = category
    root["counterfactual_source_collection"] = source_collection
    root["counterfactual_components"] = [obj.name for obj in members]
    scene.collection.objects.link(root)

    member_set = set(members)
    for obj in all_members:
        obj.hide_render = True
        obj.pass_index = 0
        if obj not in member_set and obj.parent in member_set:
            matrix_world = obj.matrix_world.copy()
            obj.parent = None
            obj.matrix_world = matrix_world

    top_level = [obj for obj in members if obj.parent not in member_set]
    for obj in top_level:
        matrix_world = obj.matrix_world.copy()
        obj.parent = root
        obj.matrix_world = matrix_world
    for obj in descendants(root):
        obj.hide_render = True
    bpy.context.view_layer.update()
    center, _ = hierarchy_center_and_extent(descendants(root))
    root.location -= center
    bpy.context.view_layer.update()
    return root


def load_target_assets(scene):
    asset_root = os.path.join(
        os.path.dirname(__file__),
        "LayeredFlow",
        "syn_datagen",
        "external_blends",
        "assets",
    )
    kitchen_path = os.path.join(asset_root, "kitchen_assets.blend")
    with bpy.data.libraries.load(kitchen_path, link=False) as (data_from, data_to):
        selected_names = [
            name for name in data_from.collections if name in TARGET_ASSET_SPECS
        ]
        data_to.collections = selected_names

    assets = []
    for collection in data_to.collections:
        if collection is None:
            continue
        scene.collection.children.link(collection)
        all_members = list(collection.all_objects)
        category, component_names = TARGET_ASSET_SPECS[collection.name]
        by_name = {obj.name: obj for obj in all_members}

        def resolve_component(expected):
            exact = by_name.get(expected)
            if exact is not None:
                return exact
            canonical = re.sub(r"\.\d{3}$", "", expected)
            matches = [
                obj
                for obj in all_members
                if re.sub(r"\.\d{3}$", "", obj.name) == canonical
            ]
            return matches[0] if len(matches) == 1 else None

        resolved = [resolve_component(name) for name in component_names]
        missing = [name for name, obj in zip(component_names, resolved) if obj is None]
        if missing:
            print(
                json.dumps(
                    {
                        "warning": "target_asset_components_missing",
                        "collection": collection.name,
                        "missing": missing,
                        "available": [obj.name for obj in all_members],
                    }
                ),
                flush=True,
            )
            for obj in all_members:
                obj.hide_render = True
            continue
        members = resolved
        if not members or not any(obj.type in {"MESH", "CURVE"} for obj in members):
            continue
        assets.append(
            create_asset_root(
                scene,
                f"cf_asset_{category}_{collection.name}",
                category,
                collection.name,
                members,
                all_members,
            )
        )

    if not assets:
        raise RuntimeError("No whitelisted transparent vessel assets could be loaded")
    return assets


def fit_asset_to_anchor(asset_root, anchor, rng):
    asset_root.location = (0.0, 0.0, 0.0)
    asset_root.rotation_euler = (0.0, 0.0, rng.uniform(-math.pi, math.pi))
    asset_root.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()

    anchor_objects = descendants(anchor)
    target_objects = descendants(asset_root)
    anchor_lower, anchor_upper = hierarchy_bounds(anchor_objects)
    asset_lower, asset_upper = hierarchy_bounds(target_objects)
    anchor_extent = anchor_upper - anchor_lower
    asset_extent = asset_upper - asset_lower

    # Preserve the asset library's plausible physical size.  The anchor only
    # supplies a support location; its size ratio is clamped so a tap/toilet can
    # never turn into a two-metre glass cup.
    anchor_ratio = max(anchor_extent) / max(max(asset_extent), 1e-6)
    scale = min(max(anchor_ratio, 0.70), 1.60) * rng.uniform(0.85, 1.15)
    asset_root.scale = (scale, scale, scale)
    bpy.context.view_layer.update()

    asset_lower, asset_upper = hierarchy_bounds(target_objects)
    anchor_center = (anchor_lower + anchor_upper) * 0.5
    asset_center = (asset_lower + asset_upper) * 0.5
    asset_root.location += Vector(
        (
            anchor_center.x - asset_center.x,
            anchor_center.y - asset_center.y,
            anchor_lower.z - asset_lower.z,
        )
    )
    bpy.context.view_layer.update()


def target_geometry_audit(objects):
    audit = []
    for obj in objects:
        if obj.type == "MESH":
            mesh = obj.data
            bm = bmesh.new()
            bm.from_mesh(mesh)
            boundary_edges = sum(1 for edge in bm.edges if edge.is_boundary)
            non_manifold_edges = sum(1 for edge in bm.edges if not edge.is_manifold)
            bm.free()
            audit.append(
                {
                    "name": obj.name,
                    "type": obj.type,
                    "vertices": len(mesh.vertices),
                    "polygons": len(mesh.polygons),
                    "solidify_modifier": any(
                        mod.type == "SOLIDIFY" for mod in obj.modifiers
                    ),
                    "boundary_edges": boundary_edges,
                    "non_manifold_edges": non_manifold_edges,
                }
            )
        elif obj.type == "CURVE":
            audit.append(
                {
                    "name": obj.name,
                    "type": obj.type,
                    "dimensions": list(obj.dimensions),
                    "bevel_depth": float(obj.data.bevel_depth),
                    "extrude": float(obj.data.extrude),
                }
            )
    return audit


def isolated_glass(objects, rng):
    material = bpy.data.materials.new("counterfactual_glass")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    glass = nodes.new("ShaderNodeBsdfGlass")
    # Strictly colourless glass: no RGB tint and no volume absorption.
    glass_color = (1.0, 1.0, 1.0, 1.0)
    glass.inputs["Color"].default_value = glass_color
    glass.inputs["Roughness"].default_value = rng.uniform(0.03, 0.12)
    glass.inputs["IOR"].default_value = rng.uniform(1.40, 1.55)
    absorption_density = 0.0
    output = nodes.new("ShaderNodeOutputMaterial")
    material.node_tree.links.new(glass.outputs["BSDF"], output.inputs["Surface"])
    original_data = []
    for obj in objects:
        if not hasattr(obj.data, "materials"):
            continue
        old_data = obj.data
        obj.data = old_data.copy()
        original_data.append((obj, old_data, obj.data))
        obj.data.materials.clear()
        obj.data.materials.append(material)
    return (
        material,
        original_data,
        glass.inputs["IOR"].default_value,
        glass.inputs["Roughness"].default_value,
        list(glass_color),
        absorption_density,
    )


def restore_data(material, original_data):
    for obj, old_data, copied_data in original_data:
        obj.data = old_data
        if copied_data.users == 0:
            if isinstance(copied_data, bpy.types.Mesh):
                bpy.data.meshes.remove(copied_data)
            elif isinstance(copied_data, bpy.types.Curve):
                bpy.data.curves.remove(copied_data)
    if material.users == 0:
        bpy.data.materials.remove(material)


def create_controlled_fill_light(scene):
    data = bpy.data.lights.new("CounterfactualFill", type="AREA")
    data.shape = "DISK"
    data.color = (1.0, 0.96, 0.92)
    light = bpy.data.objects.new("CounterfactualFill", data)
    light["counterfactual_helper"] = True
    scene.collection.objects.link(light)
    return light


def position_controlled_fill_light(light, camera_location, center, target_objects):
    _, extent = hierarchy_center_and_extent(target_objects)
    diameter = max(max(extent), 1e-3)
    distance = max((Vector(camera_location) - center).length, diameter)
    light.location = Vector(camera_location)
    light.data.energy = min(max(10.0 * distance * distance, 25.0), 1200.0)
    light.data.size = max(diameter * 2.0, 0.5)
    aim_camera(light, center)


def sample_camera(scene, target_objects, base_location, rng):
    center, extent = hierarchy_center_and_extent(target_objects)
    diameter = max(max(extent), 1e-3)
    base_vector = Vector(base_location) - center
    if base_vector.length < 1e-4:
        base_vector = Vector((0.0, -1.0, 0.2))
    base_direction = base_vector.normalized()

    directions = []
    for _ in range(4):
        azimuth = rng.uniform(-0.35, 0.35)
        cos_a, sin_a = math.cos(azimuth), math.sin(azimuth)
        directions.append(
            Vector(
                (
                    cos_a * base_direction.x - sin_a * base_direction.y,
                    sin_a * base_direction.x + cos_a * base_direction.y,
                    base_direction.z + rng.uniform(-0.10, 0.25),
                )
            ).normalized()
        )
    for _ in range(20):
        azimuth = rng.uniform(-math.pi, math.pi)
        elevation = rng.uniform(0.05, 0.50)
        horizontal = math.sqrt(max(1.0 - elevation * elevation, 0.0))
        directions.append(
            Vector(
                (
                    math.cos(azimuth) * horizontal,
                    math.sin(azimuth) * horizontal,
                    elevation,
                )
            )
        )

    for direction in directions:
        distance = diameter * rng.uniform(2.5, 5.0)
        location = center + direction * distance
        if visible_from(scene, location, target_objects):
            return location, center
    return None, center


def projected_bbox_span(scene, camera, target_objects):
    lower, upper = hierarchy_bounds(target_objects)
    corners = [
        Vector((x, y, z))
        for x in (lower.x, upper.x)
        for y in (lower.y, upper.y)
        for z in (lower.z, upper.z)
    ]
    coords = [world_to_camera_view(scene, camera, point) for point in corners]
    if not coords or any(coord.z <= 0.0 for coord in coords):
        return 0.0
    return max(
        max(coord.x for coord in coords) - min(coord.x for coord in coords),
        max(coord.y for coord in coords) - min(coord.y for coord in coords),
    )


def frame_camera_to_target(scene, camera, center, target_objects, desired_span):
    direction = (camera.location - center).normalized()
    _, extent = hierarchy_center_and_extent(target_objects)
    diameter = max(max(extent), 1e-3)
    for _ in range(5):
        aim_camera(camera, center)
        bpy.context.view_layer.update()
        span = projected_bbox_span(scene, camera, target_objects)
        if span <= 1e-6:
            break
        distance = max((camera.location - center).length, 1e-5)
        adjusted = max(distance * span / desired_span, diameter * 1.75)
        camera.location = center + direction * adjusted
    aim_camera(camera, center)
    bpy.context.view_layer.update()
    return projected_bbox_span(scene, camera, target_objects)


def visible_from(scene, camera_location, target_objects, depsgraph=None):
    if depsgraph is None:
        depsgraph = bpy.context.evaluated_depsgraph_get()
    target_names = {obj.name for obj in target_objects}
    lower, upper = hierarchy_bounds(target_objects)
    center = (lower + upper) * 0.5
    corners = [
        Vector((x, y, z))
        for x in (lower.x, upper.x)
        for y in (lower.y, upper.y)
        for z in (lower.z, upper.z)
    ]
    probes = [center] + [center.lerp(corner, 0.45) for corner in corners]
    for point in probes:
        ray = point - camera_location
        distance = ray.length
        if distance <= 1e-5:
            continue
        hit, _, _, _, hit_obj, _ = scene.ray_cast(
            depsgraph, camera_location, ray.normalized(), distance=distance * 1.02
        )
        if hit and hit_obj and hit_obj.original.name in target_names:
            return True
    return False


def normalize_one(output_dir, stem, extension):
    destination = os.path.join(output_dir, stem + extension)
    candidates = [
        os.path.join(output_dir, name)
        for name in os.listdir(output_dir)
        if name.startswith(stem + "_") and name.endswith(extension)
    ]
    if not candidates:
        raise RuntimeError(f"Missing output {stem} in {output_dir}")
    os.replace(sorted(candidates)[-1], destination)
    return destination


def mask_fraction(path):
    image = bpy.data.images.load(path, check_existing=False)
    try:
        pixels = np.asarray(image.pixels[:], dtype=np.float32).reshape(
            -1, image.channels
        )
        return float((pixels[:, 0] > 0.5).mean())
    finally:
        bpy.data.images.remove(image)


def write_metadata(
    path,
    args,
    config,
    target,
    target_objects,
    camera,
    mask_area,
    ior,
    roughness,
    glass_color,
    absorption_density,
    attempt,
    anchor,
    background_sanitization,
    fill_light,
):
    width, height = args.width, args.height
    pixel_aspect = (
        bpy.context.scene.render.pixel_aspect_y
        / bpy.context.scene.render.pixel_aspect_x
    )
    sensor_fit = camera.data.sensor_fit
    if sensor_fit == "AUTO":
        sensor_fit = "HORIZONTAL" if width >= height else "VERTICAL"
    if sensor_fit == "VERTICAL":
        fy = camera.data.lens / camera.data.sensor_height * height
        fx = fy / pixel_aspect
    else:
        fx = camera.data.lens / camera.data.sensor_width * width
        fy = fx * pixel_aspect
    payload = {
        "dataset": "LayeredFlow",
        "scene_id": args.scene_id,
        "source_blend": bpy.data.filepath,
        "source_config": config,
        "target": target.name,
        "target_objects": [obj.name for obj in target_objects],
        "target_policy": TARGET_POLICY_NAME,
        "target_categories": target_semantics(target),
        "target_asset_collection": target.get("counterfactual_source_collection"),
        "target_asset_components": list(target.get("counterfactual_components", [])),
        "target_geometry": target_geometry_audit(target_objects),
        "target_transform": {
            "location": list(target.location),
            "rotation_euler": list(target.rotation_euler),
            "scale": list(target.scale),
        },
        "replaced_scene_anchor": anchor.name,
        "background_sanitization": background_sanitization,
        "controlled_fill_light": (
            {
                "enabled": True,
                "name": fill_light.name,
                "energy": fill_light.data.energy,
                "size": fill_light.data.size,
                "location": list(fill_light.location),
            }
            if fill_light is not None
            else {"enabled": False}
        ),
        "glass": {
            "material_policy": TARGET_MATERIAL_POLICY_NAME,
            "color_mode": "neutral_white_no_absorption",
            "ior": ior,
            "roughness": roughness,
            "color": glass_color,
            "volume_absorption_density": absorption_density,
        },
        "camera": {
            "name": camera.name,
            "target_bbox_span": projected_bbox_span(
                bpy.context.scene, camera, target_objects
            ),
            "location": list(camera.location),
            "rotation_euler": list(camera.rotation_euler),
            "lens_mm": camera.data.lens,
            "sensor_width_mm": camera.data.sensor_width,
            "sensor_height_mm": camera.data.sensor_height,
            "fx": fx,
            "fy": fy,
            "cx": width / 2.0,
            "cy": height / 2.0,
            "pixel_center_convention": "cx/cy are half-pixel ray coordinates",
            "matrix_world": [list(row) for row in camera.matrix_world],
        },
        "scene_units": {
            "system": bpy.context.scene.unit_settings.system,
            "scale_length": bpy.context.scene.unit_settings.scale_length,
            "depth_unit": "metre-equivalent LayeredFlow world unit",
        },
        "resolution": [width, height],
        "cycles_samples": args.samples,
        "adaptive_threshold": args.adaptive_threshold,
        "pixel_filter_width": args.pixel_filter_width,
        "mask_fraction_before_dilation": mask_area,
        "attempt": attempt,
        "seed": args.seed,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def main():
    args = parse_args()
    rng = random.Random(args.seed + args.scene_id * 100003)
    with open(args.scene_config, encoding="utf-8") as handle:
        config = json.load(handle)
    scene = bpy.context.scene
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.use_multiview = False
    for look in ("AgX - Medium High Contrast", "Medium High Contrast", "None"):
        try:
            scene.view_settings.look = look
            break
        except TypeError:
            continue
    configure_cycles(scene, args.samples)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = args.adaptive_threshold
    scene.cycles.use_denoising = True
    scene.render.filter_size = args.pixel_filter_width
    scene.cycles.seed = args.seed + args.scene_id
    view_layer = bpy.context.view_layer
    view_layer.use_pass_object_index = True
    view_layer.use_pass_z = True
    camera = scene.camera
    if camera is None:
        camera_data = bpy.data.cameras.new("CounterfactualCamera")
        camera = bpy.data.objects.new("CounterfactualCamera", camera_data)
        scene.collection.objects.link(camera)
        scene.camera = camera
    camera.data.sensor_width = 36.0
    camera.data.shift_x = 0.0
    camera.data.shift_y = 0.0
    camera.data.clip_start = 0.05
    camera.data.clip_end = 1000.0
    camera.data.dof.use_dof = False
    if hasattr(scene.render, "use_motion_blur"):
        scene.render.use_motion_blur = False

    background_sanitization = sanitize_source_scene(scene)
    fill_light = create_controlled_fill_light(scene) if args.use_fill_light else None
    anchors = candidate_objects(scene)
    if not anchors:
        raise RuntimeError(
            f"No movable/cleanable placement anchors in scene {args.scene_id}"
        )
    target_assets = load_target_assets(scene)
    assets_by_category = {}
    for asset in target_assets:
        assets_by_category.setdefault(asset["counterfactual_category"], []).append(
            asset
        )
    target_categories = sorted(assets_by_category)
    scene_root = os.path.join(
        os.path.abspath(args.output_root), f"scene_{args.scene_id:02d}"
    )
    os.makedirs(scene_root, exist_ok=True)
    required = {
        "with_rgb.png",
        "without_rgb.png",
        "transparent_mask.png",
        "without_depth.exr",
        "render_metadata.json",
    }
    existing = []
    previous_attempts = []
    for name in sorted(os.listdir(scene_root)):
        sample_dir = os.path.join(scene_root, name)
        if not name.startswith("sample_") or not os.path.isdir(sample_dir):
            continue
        if required.issubset(set(os.listdir(sample_dir))):
            existing.append(name)
            try:
                with open(
                    os.path.join(sample_dir, "render_metadata.json"), encoding="utf-8"
                ) as handle:
                    previous_attempts.append(int(json.load(handle).get("attempt", 0)))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass
    accepted = len(existing)
    attempt_state_path = os.path.join(scene_root, "attempt_state.json")
    persisted_attempt = 0
    try:
        with open(attempt_state_path, encoding="utf-8") as handle:
            persisted_attempt = int(json.load(handle).get("last_attempt", 0))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass
    attempts = max(max(previous_attempts, default=0), persisted_attempt)
    next_index = max((int(name.rsplit("_", 1)[1]) for name in existing), default=-1) + 1
    max_attempts = (
        attempts + max(args.num_samples - accepted, 0) * args.max_attempt_factor
    )
    base_location = config["camera"]["loc"]
    while accepted < args.num_samples and attempts < max_attempts:
        attempts += 1
        attempt_state_tmp = attempt_state_path + ".tmp"
        with open(attempt_state_tmp, "w", encoding="utf-8") as handle:
            json.dump({"last_attempt": attempts}, handle)
        os.replace(attempt_state_tmp, attempt_state_path)
        rng = random.Random(args.seed + args.scene_id * 100003 + attempts)
        scene.cycles.seed = args.seed + args.scene_id * 100003 + attempts
        category = target_categories[(attempts - 1) % len(target_categories)]
        category_assets = assets_by_category[category]
        category_round = (attempts - 1) // len(target_categories)
        target = category_assets[category_round % len(category_assets)]
        anchor = rng.choice(anchors)
        target_objects = descendants(target)
        anchor_objects = descendants(anchor)
        target_transform = (
            target.location.copy(),
            target.rotation_euler.copy(),
            target.scale.copy(),
        )
        target_hidden_states = [
            (obj, obj.hide_render, obj.pass_index) for obj in target_objects
        ]
        anchor_hidden_states = [
            (obj, obj.hide_render, obj.pass_index) for obj in anchor_objects
        ]
        fit_asset_to_anchor(target, anchor, rng)
        for obj, _, _ in target_hidden_states:
            obj.hide_render = False
            obj.pass_index = 1
        for obj, _, _ in anchor_hidden_states:
            obj.hide_render = True
        bpy.context.view_layer.update()
        camera_location, center = sample_camera(
            scene, target_objects, base_location, rng
        )
        if camera_location is None:
            target.location, target.rotation_euler, target.scale = target_transform
            for obj, hidden, index in target_hidden_states:
                obj.hide_render, obj.pass_index = hidden, index
            for obj, hidden, index in anchor_hidden_states:
                obj.hide_render, obj.pass_index = hidden, index
            bpy.context.view_layer.update()
            continue
        camera.location = camera_location
        camera.data.lens = rng.uniform(36.0, 58.0)
        aim_camera(camera, center)
        frame_span = frame_camera_to_target(
            scene, camera, center, target_objects, rng.uniform(0.32, 0.52)
        )
        camera_location = camera.location.copy()
        if not visible_from(scene, camera_location, target_objects):
            target.location, target.rotation_euler, target.scale = target_transform
            for obj, hidden, index in target_hidden_states:
                obj.hide_render, obj.pass_index = hidden, index
            for obj, hidden, index in anchor_hidden_states:
                obj.hide_render, obj.pass_index = hidden, index
            bpy.context.view_layer.update()
            continue
        if fill_light is not None:
            position_controlled_fill_light(
                fill_light, camera_location, center, target_objects
            )
        material = None
        original_data = []
        sample_dir = os.path.join(scene_root, f"sample_{next_index:04d}")
        try:
            (
                material,
                original_data,
                ior,
                roughness,
                glass_color,
                absorption_density,
            ) = isolated_glass(target_objects, rng)
            os.makedirs(sample_dir, exist_ok=True)
            setup_visible_nodes(scene, sample_dir)
            bpy.ops.render.render()
            normalize_one(sample_dir, "with_rgb", ".png")
            mask_path = normalize_one(sample_dir, "transparent_mask", ".png")
            area = mask_fraction(mask_path)
            if not (args.min_mask_fraction <= area <= args.max_mask_fraction):
                print(
                    json.dumps(
                        {
                            "scene_id": args.scene_id,
                            "rejected_attempt": attempts,
                            "reason": "mask_fraction_out_of_range",
                            "mask_fraction": area,
                            "target_bbox_span": frame_span,
                            "target": target.name,
                        }
                    ),
                    flush=True,
                )
                shutil.rmtree(sample_dir)
                continue
            for obj in target_objects:
                obj.hide_render = True
            setup_removed_nodes_with_residual_mask(scene, sample_dir)
            bpy.ops.render.render()
            normalize_one(sample_dir, "without_rgb", ".png")
            normalize_one(sample_dir, "without_depth", ".exr")
            normalize_one(sample_dir, "removed_target_mask", ".png")
            write_metadata(
                os.path.join(sample_dir, "render_metadata.json"),
                args,
                config,
                target,
                target_objects,
                camera,
                area,
                ior,
                roughness,
                glass_color,
                absorption_density,
                attempts,
                anchor,
                background_sanitization,
                fill_light,
            )
            if args.postprocess_python:
                subprocess.run(
                    [
                        args.postprocess_python,
                        os.path.join(os.path.dirname(__file__), "finalize.py"),
                        sample_dir,
                        "--kernel",
                        str(args.dilation_kernel),
                        "--iterations",
                        str(args.dilation_iterations),
                        "--max-depth-m",
                        str(args.max_depth_m),
                    ],
                    check=True,
                )
            accepted += 1
            next_index += 1
            print(
                json.dumps(
                    {
                        "scene_id": args.scene_id,
                        "accepted": accepted,
                        "requested": args.num_samples,
                        "attempts": attempts,
                        "target": target.name,
                        "mask_fraction": area,
                    }
                )
            )
        finally:
            if material is not None:
                restore_data(material, original_data)
            target.location, target.rotation_euler, target.scale = target_transform
            for obj, hidden, index in target_hidden_states:
                obj.hide_render, obj.pass_index = hidden, index
            for obj, hidden, index in anchor_hidden_states:
                obj.hide_render, obj.pass_index = hidden, index
            bpy.context.view_layer.update()
    summary = {
        "scene_id": args.scene_id,
        "requested": args.num_samples,
        "accepted": accepted,
        "attempts": attempts,
        "target_policy": TARGET_POLICY_NAME,
        "background_sanitization": background_sanitization,
        "placement_anchor_count": len(anchors),
        "target_assets": [
            {
                "name": obj.name,
                "source_collection": obj.get("counterfactual_source_collection"),
                "categories": target_semantics(obj),
            }
            for obj in target_assets
        ],
    }
    with open(
        os.path.join(scene_root, "render_summary.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))
    if accepted < args.num_samples:
        raise RuntimeError(
            f"Only generated {accepted}/{args.num_samples} accepted samples"
        )


if __name__ == "__main__":
    main()

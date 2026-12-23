#!/usr/bin/env python3
"""Render counterfactual pairs from curated, source-native LayeredFlow objects."""

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(__file__))
from pair import aim_camera, configure_cycles, setup_visible_nodes
from scene import (
    mask_fraction,
    normalize_one,
    sanitize_source_scene,
    setup_removed_nodes_with_residual_mask,
    target_geometry_audit,
)

TARGET_POLICY_NAME = "source_native_component_manifest_v2_empty"
TARGET_MATERIAL_POLICY_NAME = "colorless_clear_glass_v1"
COLLISION_SUPPORT_BAND_FRACTION = 0.06
CATEGORY_MAX_DIMENSION_M = {
    "cup": (0.03, 0.35),
    "bottle": (0.05, 0.50),
    "bowl": (0.03, 0.50),
    "vase": (0.06, 0.65),
    "container": (0.04, 0.50),
}


LIQUID_LABEL_PATTERNS = (
    re.compile(
        r"(?:^|[^a-z])(liquid|water|wine|beer|juice|milk|ethanol|contents?)"
        r"(?:[^a-z]|$)"
    ),
    re.compile(r"bottiglia[ _-]*piena"),
    re.compile(r"glass[ _.-]*liquid"),
)


def is_liquid_label(value):
    normalized = re.sub(r"\s+", " ", (value or "").strip().lower())
    # Product labels often contain beverage names (for example "White Wine
    # Label Gold") but are surface decoration, not vessel contents.
    if re.search(r"(?:^|[^a-z])(label|etichetta)(?:[^a-z]|$)", normalized):
        return False
    return any(pattern.search(normalized) for pattern in LIQUID_LABEL_PATTERNS)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :]
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--scene-id", type=int, required=True)
    parser.add_argument("--scene-config", required=True)
    parser.add_argument("--target-manifest", required=True)
    parser.add_argument("--num-samples", type=int, default=2)
    parser.add_argument("--samples-per-target", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20240905)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=576)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--adaptive-threshold", type=float, default=0.01)
    parser.add_argument("--pixel-filter-width", type=float, default=0.5)
    parser.add_argument("--min-mask-fraction", type=float, default=0.003)
    parser.add_argument("--max-mask-fraction", type=float, default=0.20)
    parser.add_argument("--min-background-support-fraction", type=float, default=0.75)
    parser.add_argument("--min-frame-geometry-fraction", type=float, default=0.55)
    parser.add_argument("--max-attempt-factor", type=int, default=80)
    parser.add_argument("--postprocess-python")
    parser.add_argument("--dilation-kernel", type=int, default=21)
    parser.add_argument("--dilation-iterations", type=int, default=1)
    parser.add_argument("--max-depth-m", type=float, default=100.0)
    return parser.parse_args(argv)


def object_bounds(objects):
    points = []
    for obj in objects:
        if obj.type not in {"MESH", "CURVE", "SURFACE", "FONT", "META"}:
            continue
        points.extend(obj.matrix_world @ Vector(corner) for corner in obj.bound_box)
    if not points:
        raise RuntimeError("Target component group has no renderable geometry")
    lower = Vector(tuple(min(point[axis] for point in points) for axis in range(3)))
    upper = Vector(tuple(max(point[axis] for point in points) for axis in range(3)))
    return lower, upper


def target_probe_points(objects):
    lower, upper = object_bounds(objects)
    center = (lower + upper) * 0.5
    corners = [
        Vector((x, y, z))
        for x in (lower.x, upper.x)
        for y in (lower.y, upper.y)
        for z in (lower.z, upper.z)
    ]
    return [center] + [center.lerp(corner, 0.45) for corner in corners]


def projected_bbox_span(scene, camera, objects):
    lower, upper = object_bounds(objects)
    corners = [
        Vector((x, y, z))
        for x in (lower.x, upper.x)
        for y in (lower.y, upper.y)
        for z in (lower.z, upper.z)
    ]
    from bpy_extras.object_utils import world_to_camera_view

    projected = [world_to_camera_view(scene, camera, point) for point in corners]
    if any(point.z <= 0.0 for point in projected):
        return 0.0
    return max(
        max(point.x for point in projected) - min(point.x for point in projected),
        max(point.y for point in projected) - min(point.y for point in projected),
    )


def ray_cast_skipping(scene, depsgraph, origin, direction, skip_names, distance=1000.0):
    origin = Vector(origin)
    direction = Vector(direction).normalized()
    remaining = distance
    epsilon = 1e-5
    for _ in range(48):
        hit, location, normal, face_index, obj, matrix = scene.ray_cast(
            depsgraph, origin, direction, distance=remaining
        )
        if not hit or obj is None:
            return None
        travelled = max((location - origin).length, 0.0)
        remaining -= travelled + epsilon
        portal = False
        if obj.type == "MESH" and 0 <= face_index < len(obj.data.polygons):
            index = obj.data.polygons[face_index].material_index
            mat = (
                obj.material_slots[index].material
                if index < len(obj.material_slots)
                else None
            )
            portal = bool(mat and mat.get("cf_light_portal"))
        if (obj.original.name not in skip_names and not portal) or remaining <= 0.0:
            return hit, location, normal, face_index, obj, matrix
        origin = location + direction * epsilon
    return None


def target_visibility_and_background(
    scene, camera_location, target_objects, ignored_names
):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    target_names = {obj.name for obj in target_objects}
    probes = target_probe_points(target_objects)
    visible = 0
    background = 0
    lower, upper = object_bounds(target_objects)
    epsilon = max((upper - lower).length * 1e-4, 1e-5)
    for point in probes:
        ray = point - camera_location
        if ray.length <= 1e-6:
            continue
        direction = ray.normalized()
        origin = Vector(camera_location)
        remaining = 1000.0
        target_seen = False
        for _ in range(64):
            result = ray_cast_skipping(
                scene, depsgraph, origin, direction, ignored_names, remaining
            )
            if result is None:
                break
            _, location, _, _, obj, _ = result
            travelled = max((location - origin).length, 0.0)
            remaining -= travelled + epsilon
            name = obj.original.name
            if name in target_names:
                target_seen = True
                origin = location + direction * epsilon
                continue
            if target_seen:
                background += 1
            break
        if target_seen:
            visible += 1
    visible_fraction = visible / len(probes)
    background_fraction = background / visible if visible else 0.0
    return float(visible_fraction), float(background_fraction), visible, len(probes)


def direction_within_sampling_cone(direction, lower, upper):
    """Return whether a normalized direction can arise from the config box."""
    scale_lower = 0.0
    scale_upper = float("inf")
    for component, bound_lower, bound_upper in zip(direction, lower, upper):
        if abs(component) <= 1e-9:
            if not bound_lower <= 0.0 <= bound_upper:
                return False
            continue
        first = bound_lower / component
        second = bound_upper / component
        interval_lower = min(first, second)
        interval_upper = max(first, second)
        scale_lower = max(scale_lower, interval_lower, 1e-9)
        scale_upper = min(scale_upper, interval_upper)
        if scale_lower > scale_upper:
            return False
    return scale_upper > 0.0 and scale_lower <= scale_upper


def frame_geometry_audit(scene, camera, ignored_names):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    width = scene.render.resolution_x
    height = scene.render.resolution_y
    lens = camera.data.lens
    sensor_width = camera.data.sensor_width
    sensor_height = sensor_width * height / width
    rotation = camera.matrix_world.to_quaternion()
    distances = []
    total = 0
    for u in (0.1, 0.5, 0.9):
        for v in (0.1, 0.5, 0.9):
            local = Vector(
                (
                    (u - 0.5) * sensor_width / lens,
                    (0.5 - v) * sensor_height / lens,
                    -1.0,
                )
            )
            direction = rotation @ local.normalized()
            result = ray_cast_skipping(
                scene, depsgraph, camera.location, direction, ignored_names
            )
            if result is not None:
                distances.append(float((result[1] - camera.location).length))
            total += 1
    return {
        "hit_fraction": len(distances) / total,
        "hit_count": len(distances),
        "probe_count": total,
        "min_hit_distance_world": min(distances) if distances else None,
        "max_hit_distance_world": max(distances) if distances else None,
        "hit_distances_world": distances,
    }


def sample_camera_pose(scene, camera, target_objects, ignored_names, config, rng, args):
    camera_range = config["camera_range"]
    lower = camera_range["loc_lower_bound"]
    upper = camera_range["loc_upper_bound"]
    lens_lower = camera_range["focus_lower_bound"]
    lens_upper = camera_range["focus_upper_bound"]
    direction_lower = camera_range["dir_lower_bound"]
    direction_upper = camera_range["dir_upper_bound"]
    distance_lower = float(camera_range["distance_lower_bound"])
    distance_upper = float(camera_range["distance_upper_bound"])
    target_lower, target_upper = object_bounds(target_objects)
    target_center = (target_lower + target_upper) * 0.5
    target_extent = target_upper - target_lower
    min_span = max(math.sqrt(args.min_mask_fraction) * 0.55, 0.025)
    max_span = min(math.sqrt(args.max_mask_fraction) * 1.8, 0.80)
    preferred_span = min(max(0.22, min_span), max_span)
    best_candidate = None
    valid_candidate_count = 0

    for _ in range(96):
        camera.location = Vector(
            tuple(rng.uniform(lower[i], upper[i]) for i in range(3))
        )
        to_target = target_center - camera.location
        if to_target.length <= max(target_extent) * 1.2:
            continue
        direction = to_target.normalized()
        right = direction.cross(Vector((0.0, 0.0, 1.0)))
        if right.length <= 1e-6:
            right = Vector((1.0, 0.0, 0.0))
        else:
            right.normalize()
        up = right.cross(direction).normalized()
        look_at = (
            target_center
            + right * rng.uniform(-0.35, 0.35) * max(target_extent.x, target_extent.y)
            + up * rng.uniform(-0.25, 0.25) * target_extent.z
        )
        camera.data.lens = rng.uniform(lens_lower, lens_upper)
        aim_camera(camera, look_at)
        bpy.context.view_layer.update()
        forward = camera.matrix_world.to_quaternion() @ Vector((0.0, 0.0, -1.0))
        if not direction_within_sampling_cone(
            forward, direction_lower, direction_upper
        ):
            continue

        span = projected_bbox_span(scene, camera, target_objects)
        if not min_span <= span <= max_span:
            continue
        visible, background, probe_count, probe_total = (
            target_visibility_and_background(
                scene, camera.location, target_objects, ignored_names
            )
        )
        if visible < 0.55 or background < args.min_background_support_fraction:
            continue
        frame_audit = frame_geometry_audit(scene, camera, ignored_names)
        distances = frame_audit["hit_distances_world"]
        if frame_audit["hit_fraction"] < args.min_frame_geometry_fraction:
            continue
        if any(distance < distance_lower for distance in distances):
            continue
        if distance_upper > 0.0 and (
            frame_audit["hit_count"] != frame_audit["probe_count"]
            or any(distance > distance_upper for distance in distances)
        ):
            continue
        compliance = {
            "location_within_official_range": all(
                lower[i] <= camera.location[i] <= upper[i] for i in range(3)
            ),
            "lens_within_official_range": lens_lower <= camera.data.lens <= lens_upper,
            "direction_within_official_sampling_cone": True,
            "frame_distances_within_official_range": True,
            "official_location_lower": lower,
            "official_location_upper": upper,
            "official_direction_lower": direction_lower,
            "official_direction_upper": direction_upper,
            "official_lens_range_mm": [lens_lower, lens_upper],
            "official_distance_range_world": [distance_lower, distance_upper],
        }
        frame_audit.pop("hit_distances_world")
        audit = {
            "target_bbox_span": float(span),
            "target_visibility_probe_fraction": visible,
            "background_support_probe_fraction": background,
            "visible_target_probes": probe_count,
            "total_target_probes": probe_total,
            "frame_geometry_probe_fraction": float(frame_audit["hit_fraction"]),
            "frame_geometry_audit": frame_audit,
            "constraint_compliance": compliance,
        }
        valid_candidate_count += 1
        score = (
            -abs(float(span) - preferred_span),
            float(visible),
            float(background),
        )
        if best_candidate is None or score > best_candidate["score"]:
            best_candidate = {
                "score": score,
                "matrix_world": camera.matrix_world.copy(),
                "lens_mm": float(camera.data.lens),
                "audit": audit,
            }

    if best_candidate is None:
        return None
    camera.matrix_world = best_candidate["matrix_world"]
    camera.data.lens = best_candidate["lens_mm"]
    bpy.context.view_layer.update()
    best_candidate["audit"].update(
        {
            "camera_candidate_selection": "closest_to_preferred_bbox_span",
            "preferred_target_bbox_span": preferred_span,
            "valid_camera_candidates": valid_candidate_count,
        }
    )
    return best_candidate["audit"]


def mesh_geometry(obj, depsgraph):
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        matrix = evaluated.matrix_world
        vertices = [matrix @ vertex.co for vertex in mesh.vertices]
        polygons = [tuple(poly.vertices) for poly in mesh.polygons]
        centers = [
            sum((vertices[index] for index in polygon), Vector()) / len(polygon)
            for polygon in polygons
        ]
        return vertices, polygons, centers
    finally:
        evaluated.to_mesh_clear()


def combined_mesh_geometry(objects, depsgraph):
    vertices = []
    polygons = []
    centers = []
    for obj in objects:
        obj_vertices, obj_polygons, obj_centers = mesh_geometry(obj, depsgraph)
        offset = len(vertices)
        vertices.extend(obj_vertices)
        polygons.extend(
            tuple(index + offset for index in polygon) for polygon in obj_polygons
        )
        centers.extend(obj_centers)
    return vertices, polygons, centers


def vertex_bounds(vertices):
    return (
        [min(vertex[i] for vertex in vertices) for i in range(3)],
        [max(vertex[i] for vertex in vertices) for i in range(3)],
    )


def bounds_overlap(first, second, padding=1e-6):
    return all(
        first[0][axis] <= second[1][axis] + padding
        and second[0][axis] <= first[1][axis] + padding
        for axis in range(3)
    )


def collision_audit(scene, target_objects, excluded_names):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh_targets = [obj for obj in target_objects if obj.type == "MESH"]
    if not mesh_targets:
        return {
            "hard_collision": True,
            "reason": "no_mesh_target_components",
            "contacts": [],
        }
    vertices, polygons, centers = combined_mesh_geometry(mesh_targets, depsgraph)
    target_bounds = vertex_bounds(vertices)
    target_bvh = BVHTree.FromPolygons(vertices, polygons, all_triangles=False)
    height = max(target_bounds[1][2] - target_bounds[0][2], 1e-9)
    contacts = []
    max_relative = -1.0
    for other in scene.objects:
        if other.name in excluded_names or other.type != "MESH" or other.hide_render:
            continue
        try:
            other_vertices, other_polygons, _ = mesh_geometry(other, depsgraph)
        except (RuntimeError, ValueError):
            continue
        if not other_vertices or not other_polygons:
            continue
        other_bounds = vertex_bounds(other_vertices)
        if not bounds_overlap(target_bounds, other_bounds):
            continue
        other_bvh = BVHTree.FromPolygons(
            other_vertices, other_polygons, all_triangles=False
        )
        pairs = target_bvh.overlap(other_bvh)
        if not pairs:
            continue
        relative = max(
            (centers[target_face].z - target_bounds[0][2]) / height
            for target_face, _ in pairs
        )
        max_relative = max(max_relative, relative)
        contacts.append(
            {
                "object": other.name,
                "triangle_pairs": len(pairs),
                "max_target_relative_z": float(relative),
            }
        )
    contacts.sort(key=lambda row: row["max_target_relative_z"], reverse=True)
    return {
        "hard_collision": max_relative > COLLISION_SUPPORT_BAND_FRACTION,
        "allowed_support_band_fraction": COLLISION_SUPPORT_BAND_FRACTION,
        "max_target_intersection_relative_z": float(max_relative),
        "contacts": contacts,
    }


def empty_interior_audit(scene, spec, target_objects, always_hidden):
    """Reject unaccounted geometry/materials that could be vessel contents."""
    hidden_names = {obj.name for obj in always_hidden}
    target_names = {obj.name for obj in target_objects}
    liquid_materials = set(spec.get("liquid_materials", []))
    source_materials = sorted(
        {
            slot.material.name
            for name in spec["glass_components"]
            for slot in scene.objects[name].material_slots
            if slot.material is not None
        }
    )
    suspicious_materials = sorted(
        name for name in source_materials if is_liquid_label(name)
    )
    unresolved_materials = sorted(set(suspicious_materials) - liquid_materials)

    lower, upper = object_bounds(target_objects)
    extent = upper - lower
    interior_candidates = []
    if min(extent.x, extent.y, extent.z) > 1e-6:
        for other in scene.objects:
            if (
                other.name in target_names
                or other.name in hidden_names
                or other.type != "MESH"
                or other.hide_render
                or len(other.data.vertices) == 0
            ):
                continue
            other_lower, other_upper = object_bounds([other])
            other_center = (other_lower + other_upper) * 0.5
            horizontally_inside = (
                lower.x - 0.03 * extent.x <= other_center.x <= upper.x + 0.03 * extent.x
                and lower.y - 0.03 * extent.y
                <= other_center.y
                <= upper.y + 0.03 * extent.y
                and other_upper.x - other_lower.x <= 1.10 * extent.x
                and other_upper.y - other_lower.y <= 1.10 * extent.y
            )
            vertically_inside = (
                other_center.z >= lower.z + 0.08 * extent.z
                and other_lower.z <= upper.z + 0.02 * extent.z
            )
            if horizontally_inside and vertically_inside:
                interior_candidates.append(
                    {
                        "object": other.name,
                        "materials": sorted(
                            {
                                slot.material.name
                                for slot in other.material_slots
                                if slot.material is not None
                            }
                        ),
                    }
                )

    unresolved_objects = sorted(row["object"] for row in interior_candidates)
    removed_liquid_materials = sorted(liquid_materials & set(source_materials))
    missing_liquid_materials = sorted(liquid_materials - set(source_materials))
    valid = not (unresolved_materials or unresolved_objects or missing_liquid_materials)
    return {
        "valid": valid,
        "policy": "empty_vessel_geometry_and_material_audit_v1",
        "source_materials": source_materials,
        "suspicious_liquid_materials": suspicious_materials,
        "removed_liquid_materials": removed_liquid_materials,
        "missing_liquid_materials": missing_liquid_materials,
        "always_hidden_components": sorted(hidden_names),
        "unresolved_liquid_materials": unresolved_materials,
        "unresolved_interior_objects": unresolved_objects,
        "interior_geometry_candidates": interior_candidates,
    }


def validate_physical_size(spec, target_objects, meters_per_world_unit):
    lower, upper = object_bounds(target_objects)
    dimensions = [
        float((upper[axis] - lower[axis]) * meters_per_world_unit) for axis in range(3)
    ]
    lower_limit, upper_limit = CATEGORY_MAX_DIMENSION_M[spec["category"]]
    longest = max(dimensions)
    valid = lower_limit <= longest <= upper_limit and min(dimensions) > 0.002
    return valid, dimensions, [lower_limit, upper_limit]


def make_glass_material(rng):
    material = bpy.data.materials.new("counterfactual_native_glass")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    # Principled transmission is more stable than the standalone Glass BSDF
    # for thin bottoms and zero-thickness authored window panes.  It keeps the
    # target colourless while avoiding the black total-internal-reflection
    # pockets produced by the old shader under indoor lighting.
    glass = nodes.new("ShaderNodeBsdfPrincipled")
    color = (1.0, 1.0, 1.0, 1.0)
    roughness = rng.uniform(0.08, 0.16)
    ior = rng.uniform(1.40, 1.55)
    glass.inputs["Base Color"].default_value = color
    glass.inputs["Roughness"].default_value = roughness
    glass.inputs["IOR"].default_value = ior
    transmission = glass.inputs.get("Transmission Weight") or glass.inputs.get(
        "Transmission"
    )
    transmission.default_value = 1.0
    if glass.inputs.get("Specular IOR Level"):
        glass.inputs["Specular IOR Level"].default_value = 0.35
    elif glass.inputs.get("Specular"):
        glass.inputs["Specular"].default_value = 0.35
    output = nodes.new("ShaderNodeOutputMaterial")
    material.node_tree.links.new(glass.outputs["BSDF"], output.inputs["Surface"])
    return material, {
        "material_policy": TARGET_MATERIAL_POLICY_NAME,
        "color_mode": "neutral_white_no_absorption_principled_transmission",
        "ior": ior,
        "roughness": roughness,
        "color": list(color),
        "volume_absorption_density": 0.0,
    }


def apply_glass_material(spec, scene, rng):
    material, glass_metadata = make_glass_material(rng)
    selected_material_names = set(spec.get("glass_materials", []))
    original_data = []
    glassified_slots = []
    removed_liquid_faces = []
    requested_liquid_materials = set(spec.get("liquid_materials", []))
    for name in spec["glass_components"]:
        obj = scene.objects[name]
        if not hasattr(obj.data, "materials"):
            continue
        old_data = obj.data
        old_slot_links = [(s.link, s.material) for s in obj.material_slots]
        obj.data = old_data.copy()
        original_data.append((obj, old_data, obj.data, old_slot_links))
        # Object-linked slots override mesh slots. Copy their effective material
        # into the private mesh before replacing glass, never into shared data.
        for slot, (_, original) in zip(obj.material_slots, old_slot_links):
            slot.link = "DATA"
            slot.material = original
        slots = obj.data.materials
        liquid_indices = {
            index
            for index, original in enumerate(list(slots))
            if original is not None and original.name in requested_liquid_materials
        }
        if liquid_indices:
            face_count = sum(
                polygon.material_index in liquid_indices
                for polygon in obj.data.polygons
            )
            if face_count == 0:
                raise RuntimeError(
                    f"Requested liquid material has no faces on {obj.name}"
                )
            import bmesh

            mesh = bmesh.new()
            mesh.from_mesh(obj.data)
            doomed = [
                face for face in mesh.faces if face.material_index in liquid_indices
            ]
            bmesh.ops.delete(mesh, geom=doomed, context="FACES")
            mesh.to_mesh(obj.data)
            mesh.free()
            obj.data.update()
            removed_liquid_faces.append(
                {
                    "object": obj.name,
                    "materials": sorted(
                        requested_liquid_materials
                        & {
                            original.name
                            for index, original in enumerate(list(slots))
                            if index in liquid_indices and original is not None
                        }
                    ),
                    "material_slots": sorted(liquid_indices),
                    "face_count": int(face_count),
                }
            )
        if selected_material_names:
            matched = 0
            for index, original in enumerate(list(slots)):
                if original is not None and original.name in selected_material_names:
                    glassified_slots.append(
                        {
                            "object": obj.name,
                            "slot": index,
                            "source_material": original.name,
                        }
                    )
                    slots[index] = material
                    matched += 1
            if matched == 0:
                raise RuntimeError(
                    f"No requested material slots matched on {obj.name}: "
                    f"{sorted(selected_material_names)}"
                )
        else:
            if len(slots) == 0:
                slots.append(material)
                glassified_slots.append(
                    {
                        "object": obj.name,
                        "slot": 0,
                        "source_material": None,
                    }
                )
            else:
                for index, original in enumerate(list(slots)):
                    glassified_slots.append(
                        {
                            "object": obj.name,
                            "slot": index,
                            "source_material": original.name if original else None,
                        }
                    )
                    slots[index] = material
    glass_metadata["glass_components"] = list(spec["glass_components"])
    glass_metadata["glassified_material_slots"] = glassified_slots
    glass_metadata["removed_liquid_faces"] = removed_liquid_faces
    for entry in glassified_slots:
        actual = scene.objects[entry["object"]].material_slots[entry["slot"]].material
        if actual != material:
            raise RuntimeError(f"Glass slot override survived: {entry}")
    output = next(n for n in material.node_tree.nodes if n.type == "OUTPUT_MATERIAL")
    glass = next(
        n
        for n in material.node_tree.nodes
        if n.type in {"BSDF_GLASS", "BSDF_PRINCIPLED"}
    )
    if glass.type == "BSDF_GLASS":
        colour_socket = glass.inputs["Color"]
        transmission_ok = True
    else:
        colour_socket = glass.inputs["Base Color"]
        transmission_socket = glass.inputs.get(
            "Transmission Weight"
        ) or glass.inputs.get("Transmission")
        transmission_ok = (
            transmission_socket is not None
            and transmission_socket.default_value >= 0.99
        )
    if (
        output.inputs["Volume"].is_linked
        or colour_socket.is_linked
        or tuple(colour_socket.default_value) != (1.0, 1.0, 1.0, 1.0)
        or not transmission_ok
    ):
        raise RuntimeError("Target glass must be colorless, without volume tint")
    glass_metadata["effective_slots_colorless_verified"] = True
    return material, original_data, glass_metadata


def restore_glass_material(material, original_data):
    for obj, old_data, copied_data, old_slot_links in original_data:
        obj.data = old_data
        for slot, (link, original) in zip(obj.material_slots, old_slot_links):
            slot.link = link
            if link == "OBJECT":
                slot.material = original
        if copied_data.users == 0:
            if isinstance(copied_data, bpy.types.Mesh):
                bpy.data.meshes.remove(copied_data)
            elif isinstance(copied_data, bpy.types.Curve):
                bpy.data.curves.remove(copied_data)
    if material is not None and material.users == 0:
        bpy.data.materials.remove(material)


def camera_intrinsics(scene, camera, width, height):
    pixel_aspect = scene.render.pixel_aspect_y / scene.render.pixel_aspect_x
    sensor_fit = camera.data.sensor_fit
    if sensor_fit == "AUTO":
        sensor_fit = "HORIZONTAL" if width >= height else "VERTICAL"
    if sensor_fit == "VERTICAL":
        fy = camera.data.lens / camera.data.sensor_height * height
        fx = fy / pixel_aspect
    else:
        fx = camera.data.lens / camera.data.sensor_width * width
        fy = fx * pixel_aspect
    return float(fx), float(fy), width / 2.0, height / 2.0


def write_metadata(
    path,
    args,
    config,
    manifest_path,
    scene_spec,
    target_spec,
    target_objects,
    always_hidden,
    camera,
    camera_audit,
    mask_area,
    glass_metadata,
    background_sanitization,
    collision,
    physical_dimensions,
    empty_interior,
    attempt,
):
    scene = bpy.context.scene
    fx, fy, cx, cy = camera_intrinsics(scene, camera, args.width, args.height)
    target_component_names = set(target_spec["target_components"])
    glass_component_names = set(target_spec["glass_components"])
    payload = {
        "dataset": "LayeredFlow",
        "scene_id": args.scene_id,
        "source_blend": bpy.data.filepath,
        "source_config": config,
        "target": target_spec["id"],
        "target_policy": TARGET_POLICY_NAME,
        "target_categories": {
            target_spec["category"]: [
                {
                    "source": "curated_source_native_manifest",
                    "terms": [target_spec["category"]],
                }
            ]
        },
        "target_components": target_spec["target_components"],
        "glass_components": target_spec["glass_components"],
        "opaque_target_components": sorted(
            target_component_names - glass_component_names
        ),
        "always_hidden_components": [obj.name for obj in always_hidden],
        "target_manifest": os.path.abspath(manifest_path),
        "target_geometry": target_geometry_audit(target_objects),
        "target_original_transforms": {
            obj.name: {
                "location": list(obj.location),
                "rotation_euler": list(obj.rotation_euler),
                "scale": list(obj.scale),
                "matrix_world": [list(row) for row in obj.matrix_world],
            }
            for obj in target_objects
        },
        "target_physical_dimensions_m": physical_dimensions,
        "target_transform_policy": "preserve_source_transform_exactly",
        "empty_interior": empty_interior,
        "collision_audit": collision,
        "background_sanitization": background_sanitization,
        "lighting_policy": "preserve_source_lights_no_added_fill",
        "color_management": {
            "view_transform": scene.view_settings.view_transform,
            "look": scene.view_settings.look,
            "source_exposure_ev": (
                float(scene.view_settings.exposure)
                - float(scene_spec.get("exposure_compensation_ev", 0.0))
            ),
            "exposure_compensation_ev": float(
                scene_spec.get("exposure_compensation_ev", 0.0)
            ),
            "final_exposure_ev": float(scene.view_settings.exposure),
            "pairing": "identical_for_transparent_and_clean_branches",
        },
        "glass": glass_metadata,
        "camera": {
            "name": camera.name,
            "location": list(camera.location),
            "rotation_euler": list(camera.rotation_euler),
            "matrix_world": [list(row) for row in camera.matrix_world],
            "lens_mm": camera.data.lens,
            "sensor_width_mm": camera.data.sensor_width,
            "sensor_height_mm": camera.data.sensor_height,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "pixel_center_convention": "cx/cy are half-pixel ray coordinates",
            **camera_audit,
        },
        "scene_units": {
            "source_system": scene.unit_settings.system,
            "source_scale_length": scene.unit_settings.scale_length,
            "meters_per_world_unit": scene_spec["meters_per_world_unit"],
            "calibration_method": scene_spec["scale_method"],
            "calibration_confidence": scene_spec["scale_confidence"],
        },
        "resolution": [args.width, args.height],
        "cycles_samples": args.samples,
        "adaptive_threshold": args.adaptive_threshold,
        "pixel_filter_width": args.pixel_filter_width,
        "mask_fraction_before_dilation": mask_area,
        "attempt": attempt,
        "seed": args.seed,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def resolve_targets(scene, scene_spec):
    usable = []
    rejected = []
    for spec in scene_spec["targets"]:
        names = set(spec["target_components"]) | set(spec.get("always_hide", []))
        missing = sorted(name for name in names if scene.objects.get(name) is None)
        target_objects = [
            scene.objects[name]
            for name in spec["target_components"]
            if scene.objects.get(name) is not None
        ]
        always_hidden = [
            scene.objects[name]
            for name in spec.get("always_hide", [])
            if scene.objects.get(name) is not None
        ]
        if missing or not target_objects:
            rejected.append(
                {
                    "target": spec["id"],
                    "reason": "missing_manifest_components",
                    "missing": missing,
                }
            )
            continue
        valid_size, physical_dimensions, size_range = validate_physical_size(
            spec, target_objects, scene_spec["meters_per_world_unit"]
        )
        excluded_names = {obj.name for obj in target_objects + always_hidden}
        collision = collision_audit(scene, target_objects, excluded_names)
        empty_interior = empty_interior_audit(
            scene, spec, target_objects, always_hidden
        )
        if not valid_size:
            rejected.append(
                {
                    "target": spec["id"],
                    "reason": "implausible_physical_size",
                    "physical_dimensions_m": physical_dimensions,
                    "allowed_max_dimension_m": size_range,
                }
            )
            continue
        if collision["hard_collision"]:
            rejected.append(
                {
                    "target": spec["id"],
                    "reason": "hard_geometry_collision",
                    "collision_audit": collision,
                }
            )
            continue
        if not empty_interior["valid"]:
            rejected.append(
                {
                    "target": spec["id"],
                    "reason": "unverified_or_nonempty_vessel_interior",
                    "empty_interior": empty_interior,
                }
            )
            continue
        usable.append(
            {
                "spec": spec,
                "target_objects": target_objects,
                "always_hidden": always_hidden,
                "physical_dimensions_m": physical_dimensions,
                "collision_audit": collision,
                "empty_interior": empty_interior,
            }
        )
    return usable, rejected


def select_data_view_layer(scene):
    """Avoid auxiliary patio/shadow layers that render the room indirectly."""

    def directly_visible_meshes(layer):
        names = set()

        def visit(node, hidden=False):
            hidden = (
                hidden
                or node.exclude
                or node.holdout
                or node.indirect_only
                or node.collection.hide_render
            )
            if hidden:
                return
            names.update(
                o.name
                for o in node.collection.objects
                if o.type == "MESH" and not o.hide_render
            )
            for child in node.children:
                visit(child, hidden)

        visit(layer.layer_collection)
        return len(names)

    selected = max(
        scene.view_layers,
        key=lambda layer: (
            directly_visible_meshes(layer),
            int(layer.use),
            int(layer == bpy.context.view_layer),
        ),
    )
    if bpy.context.window is not None:
        bpy.context.window.view_layer = selected
    return selected


def configure_scene(scene, args):
    select_data_view_layer(scene)
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.use_multiview = False
    scene.render.use_compositing = True
    scene.render.use_sequencer = False
    scene.render.use_border = False
    scene.render.use_crop_to_border = False
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0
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
    active_layer = bpy.context.view_layer
    for layer in scene.view_layers:
        layer.use = layer == active_layer
    active_layer.pass_alpha_threshold = 0.5
    active_layer.use_pass_object_index = True
    active_layer.use_pass_z = True
    if hasattr(scene.render, "use_motion_blur"):
        scene.render.use_motion_blur = False


def ensure_camera(scene, args):
    # Authored cameras may track a fixed object, inherit animation or use an
    # orthographic projection. Sampling needs an unconstrained pinhole camera.
    original = scene.camera
    camera = scene.objects.get("CounterfactualNativeCamera")
    if camera is None:
        camera_data = bpy.data.cameras.new("CounterfactualNativeCamera")
        camera = bpy.data.objects.new("CounterfactualNativeCamera", camera_data)
        scene.collection.objects.link(camera)
        if original is not None:
            camera.matrix_world = original.matrix_world.copy()
    scene.camera = camera
    for marker in scene.timeline_markers:
        marker.camera = None
    camera.rotation_mode = "XYZ"
    camera.parent = None
    camera.scale = (1.0, 1.0, 1.0)
    camera.data.type = "PERSP"
    camera.data.sensor_width = 36.0
    camera.data.sensor_height = 36.0 * args.height / args.width
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.shift_x = 0.0
    camera.data.shift_y = 0.0
    camera.data.clip_start = 0.01
    camera.data.clip_end = 1000.0
    camera.data.dof.use_dof = False
    return camera


def raw_sample_complete(sample_dir):
    required = {
        "with_rgb.png",
        "without_rgb.png",
        "transparent_mask.png",
        "without_depth.exr",
        "render_metadata.json",
    }
    return os.path.isdir(sample_dir) and required.issubset(set(os.listdir(sample_dir)))


def main():
    args = parse_args()
    with open(args.scene_config, encoding="utf-8") as handle:
        config = json.load(handle)
    with open(args.target_manifest, encoding="utf-8") as handle:
        manifest = json.load(handle)
    scene_spec = manifest["scenes"].get(str(args.scene_id))
    if scene_spec is None:
        raise RuntimeError(
            f"Scene {args.scene_id} is not approved in {args.target_manifest}"
        )

    scene = bpy.context.scene
    configure_scene(scene, args)
    scene.view_settings.exposure = float(scene.view_settings.exposure) + float(
        scene_spec.get("exposure_compensation_ev", 0.0)
    )
    camera = ensure_camera(scene, args)
    background_sanitization = sanitize_source_scene(scene)
    usable_targets, rejected_targets = resolve_targets(scene, scene_spec)
    if not usable_targets:
        raise RuntimeError(
            f"No collision-free curated targets in scene {args.scene_id}"
        )

    scene_root = os.path.join(
        os.path.abspath(args.output_root), f"scene_{args.scene_id:02d}"
    )
    os.makedirs(scene_root, exist_ok=True)
    existing = [
        name
        for name in sorted(os.listdir(scene_root))
        if name.startswith("sample_")
        and raw_sample_complete(os.path.join(scene_root, name))
    ]
    previous_attempts = []
    accepted_by_target = {item["spec"]["id"]: 0 for item in usable_targets}
    for name in existing:
        try:
            with open(
                os.path.join(scene_root, name, "render_metadata.json"),
                encoding="utf-8",
            ) as handle:
                metadata = json.load(handle)
            previous_attempts.append(int(metadata.get("attempt", 0)))
            target_id = metadata.get("target")
            if target_id in accepted_by_target:
                accepted_by_target[target_id] += 1
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    attempt_state_path = os.path.join(scene_root, "attempt_state.json")
    persisted_attempt = 0
    try:
        with open(attempt_state_path, encoding="utf-8") as handle:
            persisted_attempt = int(json.load(handle).get("last_attempt", 0))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass

    if args.samples_per_target < 0:
        raise ValueError("samples_per_target must be non-negative")
    requested_samples = (
        len(usable_targets) * args.samples_per_target
        if args.samples_per_target > 0
        else args.num_samples
    )
    if requested_samples <= 0:
        raise ValueError("The requested sample count must be positive")

    accepted = len(existing)
    attempts = max(max(previous_attempts, default=0), persisted_attempt)
    next_index = max((int(name.rsplit("_", 1)[1]) for name in existing), default=-1) + 1

    def generation_complete():
        if args.samples_per_target > 0:
            return all(
                count >= args.samples_per_target
                for count in accepted_by_target.values()
            )
        return accepted >= requested_samples

    if args.samples_per_target > 0:
        remaining_slots = sum(
            max(args.samples_per_target - count, 0)
            for count in accepted_by_target.values()
        )
    else:
        remaining_slots = max(requested_samples - accepted, 0)
    max_attempts = attempts + remaining_slots * args.max_attempt_factor

    while not generation_complete() and attempts < max_attempts:
        attempts += 1
        state_tmp = attempt_state_path + ".tmp"
        with open(state_tmp, "w", encoding="utf-8") as handle:
            json.dump({"last_attempt": attempts}, handle)
        os.replace(state_tmp, attempt_state_path)

        rng = random.Random(args.seed + args.scene_id * 100003 + attempts)
        scene.cycles.seed = args.seed + args.scene_id * 100003 + attempts
        if args.samples_per_target > 0:
            under_quota = [
                item
                for item in usable_targets
                if accepted_by_target[item["spec"]["id"]] < args.samples_per_target
            ]
            target = under_quota[(attempts - 1) % len(under_quota)]
        else:
            target = usable_targets[(attempts - 1) % len(usable_targets)]
        spec = target["spec"]
        target_objects = target["target_objects"]
        always_hidden = target["always_hidden"]
        empty_interior = target["empty_interior"]
        affected = {obj.name: obj for obj in target_objects + always_hidden}
        visibility_states = {
            name: (obj.hide_render, obj.hide_viewport, obj.pass_index)
            for name, obj in affected.items()
        }
        for obj in target_objects:
            obj.hide_render = False
            obj.hide_viewport = False
            obj.pass_index = 1
        for obj in always_hidden:
            obj.hide_render = True
            obj.hide_viewport = True
            obj.pass_index = 0
        bpy.context.view_layer.update()

        ignored_names = {obj.name for obj in always_hidden}
        camera_audit = sample_camera_pose(
            scene, camera, target_objects, ignored_names, config, rng, args
        )
        if camera_audit is None:
            for name, (
                hide_render,
                hide_viewport,
                pass_index,
            ) in visibility_states.items():
                obj = affected[name]
                obj.hide_render = hide_render
                obj.hide_viewport = hide_viewport
                obj.pass_index = pass_index
            bpy.context.view_layer.update()
            print(
                json.dumps(
                    {
                        "scene_id": args.scene_id,
                        "rejected_attempt": attempts,
                        "target": spec["id"],
                        "reason": "no_valid_camera_in_official_range",
                    }
                ),
                flush=True,
            )
            continue

        material = None
        original_data = []
        sample_dir = os.path.join(scene_root, f"sample_{next_index:04d}")
        try:
            material, original_data, glass_metadata = apply_glass_material(
                spec, scene, rng
            )
            os.makedirs(sample_dir, exist_ok=True)
            setup_visible_nodes(scene, sample_dir)
            bpy.ops.render.render()
            normalize_one(sample_dir, "with_rgb", ".png")
            mask_path = normalize_one(sample_dir, "transparent_mask", ".png")
            area = mask_fraction(mask_path)
            if not args.min_mask_fraction <= area <= args.max_mask_fraction:
                print(
                    json.dumps(
                        {
                            "scene_id": args.scene_id,
                            "rejected_attempt": attempts,
                            "target": spec["id"],
                            "reason": "mask_fraction_out_of_range",
                            "mask_fraction": area,
                            "target_bbox_span": camera_audit["target_bbox_span"],
                        }
                    ),
                    flush=True,
                )
                shutil.rmtree(sample_dir)
                continue

            for obj in target_objects:
                obj.hide_render = True
                obj.hide_viewport = True
            bpy.context.view_layer.update()
            setup_removed_nodes_with_residual_mask(scene, sample_dir)
            bpy.ops.render.render()
            normalize_one(sample_dir, "without_rgb", ".png")
            normalize_one(sample_dir, "without_depth", ".exr")
            normalize_one(sample_dir, "removed_target_mask", ".png")
            write_metadata(
                os.path.join(sample_dir, "render_metadata.json"),
                args,
                config,
                args.target_manifest,
                scene_spec,
                spec,
                target_objects,
                always_hidden,
                camera,
                camera_audit,
                area,
                glass_metadata,
                background_sanitization,
                target["collision_audit"],
                target["physical_dimensions_m"],
                empty_interior,
                attempts,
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
            accepted_by_target[spec["id"]] += 1
            next_index += 1
            print(
                json.dumps(
                    {
                        "scene_id": args.scene_id,
                        "accepted": accepted,
                        "requested": requested_samples,
                        "attempts": attempts,
                        "target": spec["id"],
                        "mask_fraction": area,
                    }
                ),
                flush=True,
            )
        finally:
            restore_glass_material(material, original_data)
            for name, (
                hide_render,
                hide_viewport,
                pass_index,
            ) in visibility_states.items():
                obj = affected[name]
                obj.hide_render = hide_render
                obj.hide_viewport = hide_viewport
                obj.pass_index = pass_index
            bpy.context.view_layer.update()

    summary = {
        "scene_id": args.scene_id,
        "requested": requested_samples,
        "accepted": accepted,
        "attempts": attempts,
        "samples_per_target": args.samples_per_target,
        "accepted_by_target": accepted_by_target,
        "target_policy": TARGET_POLICY_NAME,
        "meters_per_world_unit": scene_spec["meters_per_world_unit"],
        "usable_targets": [
            {
                "id": item["spec"]["id"],
                "category": item["spec"]["category"],
                "target_components": item["spec"]["target_components"],
                "physical_dimensions_m": item["physical_dimensions_m"],
                "collision_audit": item["collision_audit"],
                "empty_interior": item["empty_interior"],
            }
            for item in usable_targets
        ],
        "rejected_manifest_targets": rejected_targets,
        "background_sanitization": background_sanitization,
    }
    with open(
        os.path.join(scene_root, "render_summary.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if not generation_complete():
        raise RuntimeError(
            f"Only generated {accepted}/{requested_samples} accepted native samples; "
            f"per-target counts={accepted_by_target}"
        )


if __name__ == "__main__":
    main()

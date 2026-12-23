import argparse
import glob
import json
import os
import sys

import bpy
from mathutils import Vector


def descendants(root):
    result = [root]
    queue = list(root.children)
    while queue:
        obj = queue.pop(0)
        result.append(obj)
        queue.extend(obj.children)
    return result


def world_bbox_center(obj):
    points = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    return sum(points, Vector()) / len(points)


def aim_camera(camera, point):
    camera.rotation_euler = (
        (Vector(point) - camera.location).to_track_quat("-Z", "Y").to_euler()
    )


def set_glass_material(objects, ior, roughness):
    material = bpy.data.materials.new("layeredflow_counterfactual_glass")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    glass = nodes.new("ShaderNodeBsdfGlass")
    glass.inputs["Color"].default_value = (0.97, 0.99, 1.0, 1.0)
    glass.inputs["Roughness"].default_value = roughness
    glass.inputs["IOR"].default_value = ior
    output = nodes.new("ShaderNodeOutputMaterial")
    material.node_tree.links.new(glass.outputs["BSDF"], output.inputs["Surface"])
    for obj in objects:
        if hasattr(obj.data, "materials"):
            obj.data.materials.clear()
            obj.data.materials.append(material)


def configure_cycles(scene, samples):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    # Transparent shells need enough internal transmission paths for their
    # bottoms and stems.  The lower defaults produced black caustic pockets in
    # otherwise well exposed cups.
    scene.cycles.max_bounces = 32
    scene.cycles.diffuse_bounces = 6
    scene.cycles.glossy_bounces = 8
    scene.cycles.transmission_bounces = 24
    scene.cycles.transparent_max_bounces = 24
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False
    scene.cycles.seed = 20240905
    scene.cycles.use_denoising = True
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                devices = [d for d in prefs.devices if d.type in {backend, "CPU"}]
                if any(d.type == backend for d in devices):
                    for device in devices:
                        device.use = device.type == backend
                    scene.cycles.device = "GPU"
                    print(f"Cycles backend: {backend}")
                    return
            except Exception as exc:
                print(f"Cycles backend {backend} unavailable: {exc}")
    except Exception as exc:
        print(f"Cycles device discovery failed, using CPU: {exc}")
    scene.cycles.device = "CPU"


def file_output(
    nodes, name, base_path, slot_path, file_format, color_mode, color_depth
):
    node = nodes.new("CompositorNodeOutputFile")
    node.name = name
    node.base_path = base_path
    node.file_slots[0].path = slot_path
    node.format.file_format = file_format
    node.format.color_mode = color_mode
    node.format.color_depth = color_depth
    return node


def render_layers_node(scene, tree):
    """Use the geometry-audited view layer, not a blend's default first layer."""
    node = tree.nodes.new("CompositorNodeRLayers")
    node.scene = scene
    node.layer = bpy.context.view_layer.name
    return node


def setup_visible_nodes(scene, output_dir):
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    layers = render_layers_node(scene, tree)
    rgb = file_output(
        tree.nodes, "with_rgb", output_dir, "with_rgb_", "PNG", "RGB", "8"
    )
    mask = file_output(
        tree.nodes,
        "transparent_mask",
        output_dir,
        "transparent_mask_",
        "PNG",
        "BW",
        "8",
    )
    threshold = tree.nodes.new("CompositorNodeMath")
    threshold.operation = "GREATER_THAN"
    threshold.inputs[1].default_value = 0.5
    tree.links.new(layers.outputs["Image"], rgb.inputs[0])
    tree.links.new(layers.outputs["IndexOB"], threshold.inputs[0])
    tree.links.new(threshold.outputs[0], mask.inputs[0])


def setup_removed_nodes(scene, output_dir):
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
    tree.links.new(layers.outputs["Image"], rgb.inputs[0])
    tree.links.new(layers.outputs["Depth"], depth.inputs[0])


def normalize_outputs(output_dir):
    names = ("with_rgb", "transparent_mask", "without_rgb", "without_depth")
    for name in names:
        matches = sorted(glob.glob(os.path.join(output_dir, f"{name}_*")))
        if not matches:
            raise RuntimeError(f"Missing compositor output for {name}")
        source = matches[-1]
        extension = os.path.splitext(source)[1]
        destination = os.path.join(output_dir, name + extension)
        os.replace(source, destination)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :]
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--target", default="cleanable_movable.001")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--ior", type=float, default=1.45)
    parser.add_argument("--roughness", type=float, default=0.02)
    parser.add_argument(
        "--camera-location", type=float, nargs=3, default=(0.0, -15.0, 5.0)
    )
    parser.add_argument("--lens", type=float, default=42.0)
    return parser.parse_args(argv)


def main():
    args = parse_args()
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    scene = bpy.context.scene
    target = scene.objects.get(args.target)
    if target is None:
        raise RuntimeError(f"Target object not found: {args.target}")
    target_objects = descendants(target)
    for obj in target_objects:
        obj.hide_render = False
        obj.pass_index = 1
    set_glass_material(target_objects, args.ior, args.roughness)

    camera = scene.camera
    if camera is None:
        camera_data = bpy.data.cameras.new("CounterfactualCamera")
        camera = bpy.data.objects.new("CounterfactualCamera", camera_data)
        scene.collection.objects.link(camera)
        scene.camera = camera
    camera.location = args.camera_location
    camera.data.lens = args.lens
    aim_camera(camera, world_bbox_center(target))

    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.render.use_file_extension = True
    scene.render.use_multiview = False
    scene.view_settings.look = "Medium High Contrast"
    configure_cycles(scene, args.samples)
    view_layer = bpy.context.view_layer
    view_layer.use_pass_object_index = True
    view_layer.use_pass_z = True

    setup_visible_nodes(scene, output_dir)
    bpy.ops.render.render()

    for obj in target_objects:
        obj.hide_render = True
    setup_removed_nodes(scene, output_dir)
    bpy.ops.render.render()
    normalize_outputs(output_dir)

    scale = scene.render.resolution_percentage / 100.0
    width = int(scene.render.resolution_x * scale)
    height = int(scene.render.resolution_y * scale)
    sensor_fit = camera.data.sensor_fit
    sensor_width = camera.data.sensor_width
    sensor_height = camera.data.sensor_height
    pixel_aspect = scene.render.pixel_aspect_y / scene.render.pixel_aspect_x
    if sensor_fit == "VERTICAL":
        fy = camera.data.lens / sensor_height * height
        fx = fy / pixel_aspect
    else:
        fx = camera.data.lens / sensor_width * width
        fy = fx * pixel_aspect
    metadata = {
        "source_blend": bpy.data.filepath,
        "target": args.target,
        "target_objects": [obj.name for obj in target_objects],
        "glass": {"ior": args.ior, "roughness": args.roughness},
        "camera": {
            "name": camera.name,
            "location": list(camera.location),
            "rotation_euler": list(camera.rotation_euler),
            "lens_mm": camera.data.lens,
            "sensor_width_mm": sensor_width,
            "sensor_height_mm": sensor_height,
            "fx": fx,
            "fy": fy,
            "cx": width / 2.0,
            "cy": height / 2.0,
        },
        "resolution": [width, height],
        "samples": args.samples,
        "depth_pass": "Blender radial Z pass; finalize.py converts it to optical-axis metric depth",
    }
    with open(
        os.path.join(output_dir, "render_metadata.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    print(
        json.dumps(
            {
                "output_dir": output_dir,
                "target": args.target,
                "resolution": [width, height],
            }
        )
    )


if __name__ == "__main__":
    main()

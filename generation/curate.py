#!/usr/bin/env python3
"""Freeze a balanced release, correctly convert depth range, add double glass."""

import argparse
import copy
import json
import os
import runpy
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image


def convert_depth(raw, source_far):
    """Decode old meters first. Values outside task range become invalid zero."""
    meters = raw.astype(np.float64) * (float(source_far) / 65535.0)
    valid = (raw > 0) & (raw < 65535) & (meters >= 0.001) & (meters < 20)
    output = np.zeros(raw.shape, np.uint16)
    output[valid] = np.clip(np.rint(meters[valid] * 65535 / 20), 1, 65534).astype(
        np.uint16
    )
    reconstructed = output.astype(np.float64) * (20 / 65535.0)
    error = (
        float(np.max(np.abs(reconstructed[valid] - meters[valid])))
        if valid.any()
        else 0.0
    )
    # The only new error is <=half a 20m bin (or one bin next to endpoint).
    assert error <= 20 / 65535 + 1e-9
    return output, dict(
        source_far_meters=float(source_far),
        target_far_meters=20.0,
        source_valid_pixels=int(((raw > 0) & (raw < 65535)).sum()),
        target_valid_pixels=int(valid.sum()),
        over_range_invalidated_pixels=int(
            ((raw > 0) & (raw < 65535) & (meters >= 20)).sum()
        ),
        under_range_invalidated_pixels=int(
            ((raw > 0) & (raw < 65535) & (meters < 0.001)).sum()
        ),
        max_added_quantization_error_m=error,
        source_quantization_step_m=float(source_far) / 65535,
        target_quantization_step_m=20 / 65535,
        policy="decode_original_metric_range_then_reencode_20m; out-of-range invalid, no scene scaling",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--output", default="unified_v2_20261019")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--audit-root", type=Path)
    p.add_argument("--release-version", default="2.0.0")
    p.add_argument("--expected-total", type=int)
    p.add_argument(
        "--reuse-depth-from",
        type=Path,
        help="Reuse canonical PNG only when original depth SHA and metric range match",
    )
    args = p.parse_args()
    project = args.project.resolve()
    base = project / "data/layeredflow_counterfactual"
    source = base / "unified_v1_20261019"
    out = base / args.output
    if out.exists():
        raise FileExistsError(out)
    out.mkdir()
    (out / "provenance").mkdir()
    helper = runpy.run_path(str(project / "tools/consolidate_layeredflow.py"))
    dump = helper["dump"]
    sha = helper["digest"]
    write = helper["write_jsonl"]
    stats = helper["stats"]
    cache_root = args.reuse_depth_from.resolve() if args.reuse_depth_from else None
    depth_cache = (
        {
            r["sample_id"]: r
            for r in (json.loads(l) for l in (cache_root / "all.jsonl").open())
        }
        if cache_root
        else {}
    )
    audit = (
        args.audit_root.resolve() if args.audit_root else base / "curation_v2_20261019"
    )
    selection_config = json.loads((audit / "selection_config.json").read_text())
    recent_mode = selection_config.get("mode") == "recent_source_batches_only"
    expanded_mode = selection_config.get("mode") == "expanded_quality_sources"
    selected = {
        json.loads(l)["sample_id"] for l in (audit / "selected_legacy.jsonl").open()
    }
    quality = {
        r["sample_id"]: r
        for r in (json.loads(l) for l in (audit / "background_metrics.jsonl").open())
        if r["sample_id"] in selected
    }
    rows = [json.loads(l) for l in (source / "all.jsonl").open()]
    nonvessel_manifest = audit / "selected_nonvessels.jsonl"
    nonvessel_ids = (
        {json.loads(l)["sample_id"] for l in nonvessel_manifest.open()}
        if nonvessel_manifest.exists()
        else None
    )
    rows = [
        r
        for r in rows
        if (
            r["sample_id"] in selected
            if r["cohort"] == "legacy_vessel"
            else nonvessel_ids is None or r["sample_id"] in nonvessel_ids
        )
    ]
    image_metrics_path = audit / "image_metrics_selected.jsonl"
    image_quality = (
        {r["sample_id"]: r for r in (json.loads(l) for l in image_metrics_path.open())}
        if image_metrics_path.exists()
        else {}
    )
    new_quality_path = audit / "new_image_metrics.jsonl"
    new_quality = (
        {
            (r["batch"], r["sample"]): r
            for r in (json.loads(l) for l in new_quality_path.open())
        }
        if new_quality_path.exists()
        else {}
    )
    for r in rows:
        r["_source_release"] = str(source)
        if r["sample_id"] in image_quality:
            r["image_quality_audit"] = image_quality[r["sample_id"]]
        if r["cohort"] == "legacy_vessel":
            r["background_complexity"] = quality[r["sample_id"]]
            r["background_quality_tier"] = quality[r["sample_id"]].get(
                "quality_tier", "strict_geometry"
            )
            if recent_mode or (
                expanded_mode
                and r["original_batch"] in selection_config["recent_source_batches"]
            ):
                assert r["original_batch"] in selection_config["source_batches_allowed"]
                r["cohort"] = "recent_vessel"
                r["quality_cohort"] = "recent_source_acceptance"
    assignments = json.loads((source / "scene_split_assignment.json").read_text())
    generated = selection_config.get(
        "generated_batches",
        [
            dict(
                batch="batch_double_planar_500_20261019",
                cohort="double_planar",
                snapshot="double_records_snapshot.jsonl",
            )
        ],
    )
    for entry in generated:
        batch = base / entry["batch"]
        cohort = entry["cohort"]
        batch_config = json.loads((batch / "dataset_info.json").read_text())
        inventory = {r["scene_id"]: r for r in batch_config["scene_inventory"]}
        records = {}
        snapshot = audit / entry["snapshot"]
        if snapshot.exists():
            records = {
                r["sample"]: r for r in (json.loads(line) for line in snapshot.open())
            }
        else:
            for f in sorted((batch / "records").glob("*.jsonl")):
                for num, line in enumerate(f.open(), 1):
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    r["_journal"] = str(f.relative_to(batch))
                    r["_line"] = num
                    records[r["sample"]] = r
        required = ["with_rgb.png", "without_rgb.png", "mask.png", "without_depth.png"]
        if cohort == "double_planar":
            required += [
                "glass_layer_1_amodal.png",
                "glass_layer_2_amodal.png",
                "double_layer_mask.png",
            ]
        for raw in sorted(records.values(), key=lambda r: r["sample"]):
            if not raw.get("valid"):
                continue
            if cohort == "double_planar":
                assert (
                    raw.get("target_count") == 2 and raw["double_layer_audit"]["valid"]
                )
            elif cohort == "liquid_vessel":
                q = raw["liquid_quality"]
                assert (
                    q["valid"] and q["replay_eligible"] and q["liquid_effect_eligible"]
                )
                assert q["residual_target_pixels"] == 0 and any(
                    l["valid"] for l in raw["liquid"]
                )
                assert all(l["watertight"] for l in raw["liquid"] if l["valid"])
            elif cohort == "fresh_vessel":
                assert raw.get("empty_vessel") and raw["texture_quality"]["eligible"]
                assert (
                    raw["pixel_exposure_quality"]["eligible"]
                    and raw["exposure_ok"]
                    and raw["texture_ok"]
                )
                assert not raw.get("near_duplicate") and raw["clear_fraction"] >= 0.97
            else:
                assert raw.get("background_objects_ok") and raw.get(
                    "surface_visibility_ok"
                )
            folder = batch / raw["sample"]
            assert all((folder / name).exists() for name in required)
            sid = int(raw["sample"].split("/")[0].split("_")[1])
            scene = inventory[sid]
            group = scene["physical_scene_group"]
            assert group in assignments
            key = (
                ("double" if cohort == "double_planar" else cohort)
                + "_"
                + sha(folder / "with_rgb.png")[:20]
            )
            # Start with schema fields from an already verified observation.
            r = {
                k: v
                for k, v in rows[0].items()
                if k.startswith("canonical_")
                or k
                in [
                    "manifest_schema_version",
                    "depth_encoding",
                    "depth_definition",
                    "source_depth_definition",
                    "annotation_kind",
                ]
            }
            r.update(
                sample_id=f"layeredflow_unified/scene_{sid:02d}/{key}",
                source="layeredflow_unified",
                scene_group=group,
                canonical_scene_id=sid,
                source_scene_id=sid,
                cohort=cohort,
                split=assignments[group],
                original_batch=batch.name,
                original_sample=raw["sample"],
                depth_far_meters=20.0,
                provenance=dict(
                    batch=batch.name,
                    sample=raw["sample"],
                    journal=raw["_journal"],
                    journal_line=raw["_line"],
                ),
                native_size=[640, 360],
                visible_target_count=raw["target_count"],
                original_mask_fraction=raw["original_mask_fraction"],
                objects=helper["classify_objects"](raw, sid, {}),
                camera=helper["camera_info"](raw, raw["meters_per_world_unit"]),
                lighting=raw["paired_lighting"],
                exposure_ev=raw["exposure_ev"],
                clean_mean_luma=raw["without_rgb_mean_luma"],
                optical_surface=raw["optical_surface"],
                glass=raw["glass"],
                cycles_samples=batch_config["cycles_samples"],
                declared_batch_cycles_samples=batch_config["cycles_samples"],
                cycles_samples_evidence="source_batch_configuration",
                source_blend=helper["source_asset"](raw["source_blend"]),
                quality_cohort=cohort + "_source_acceptance",
                source_storage_provenance=str(
                    batch_config.get("source_root", "double_planar_v1")
                ),
                layer_placement=raw["placement_audit"],
                _source_release=str(batch),
                _double_raw={k: v for k, v in raw.items() if not k.startswith("_")},
            )
            if (batch.name, raw["sample"]) in new_quality:
                r["image_quality_audit"] = new_quality[(batch.name, raw["sample"])]
            r["camera"]["meters_per_world_unit_evidence"] = "sample_record"
            for field, name in [
                ("with_rgb", "with_rgb.png"),
                ("without_rgb", "without_rgb.png"),
                ("mask", "mask.png"),
                ("without_depth", "without_depth.png"),
            ]:
                r[field] = raw["sample"] + "/" + name
            if cohort == "double_planar":
                r["double_layer_audit"] = raw["double_layer_audit"]
                for i in [1, 2]:
                    r[f"glass_layer_{i}_amodal"] = (
                        raw["sample"] + f"/glass_layer_{i}_amodal.png"
                    )
                r["double_layer_mask"] = raw["sample"] + "/double_layer_mask.png"
            if cohort == "liquid_vessel":
                assert raw["inherited_split"] == assignments[group]
                r.update(
                    liquid=raw["liquid"],
                    liquid_quality=raw["liquid_quality"],
                    parent_sample_id=raw["parent_sample_id"],
                    parent_source_release=raw["parent_release"],
                    clean_policy=raw["clean_policy"],
                )
            r["audit"] = dict(
                with_rgb_sha256=sha(folder / "with_rgb.png"), all_images_decoded=True
            )
            rows.append(r)
    if args.expected_total is not None:
        assert len(rows) == args.expected_total, (len(rows), args.expected_total)
    dump(
        out / "build_status.json",
        dict(status="converting_depth_and_linking", samples=len(rows)),
    )

    def build(row):
        r = copy.deepcopy(row)
        src = Path(r.pop("_source_release"))
        raw = r.pop("_double_raw", None)
        relative = (
            Path("samples")
            / f"scene_{r['canonical_scene_id']:02d}"
            / r["sample_id"].split("/")[-1]
        )
        folder = out / relative
        folder.mkdir(parents=True)
        for field in [
            "with_rgb",
            "without_rgb",
            "mask",
            "glass_layer_1_amodal",
            "glass_layer_2_amodal",
            "double_layer_mask",
        ]:
            if field not in r:
                continue
            old = src / r[field]
            dest = folder / old.name
            os.link(old, dest)
            r[field] = str(dest.relative_to(out))
        source_depth = src / r["without_depth"]
        os.link(source_depth, folder / "without_depth_original.png")
        original_sha = sha(source_depth)
        cached = depth_cache.get(r["sample_id"])
        if (
            cached
            and cached["source_depth_far_meters"] == r["depth_far_meters"]
            and cached["depth_far_meters"] == 20.0
            and cached["audit"]["source_depth_sha256"] == original_sha
        ):
            os.link(cache_root / cached["without_depth"], folder / "without_depth.png")
            converted = np.asarray(Image.open(folder / "without_depth.png"))
            conversion = copy.deepcopy(cached["depth_conversion"])
        else:
            original = np.asarray(Image.open(source_depth))
            converted, conversion = convert_depth(original, r["depth_far_meters"])
            Image.fromarray(converted).save(folder / "without_depth.png")
        r["source_depth_far_meters"] = r["depth_far_meters"]
        r["depth_far_meters"] = 20.0
        r["depth_conversion"] = conversion
        r["without_depth"] = str(relative / "without_depth.png")
        r["without_depth_original"] = str(relative / "without_depth_original.png")
        r["source_release"] = "unified_v1_20261019" if raw is None else src.name
        if raw is None:
            shutil.copy2(src / r["render_record"], folder / "render_record.json")
        else:
            dump(folder / "render_record.json", raw)
        r["render_record"] = str(relative / "render_record.json")
        r["audit"]["file_sha256"] = {
            name: sha(folder / name)
            for name in [
                "with_rgb.png",
                "without_rgb.png",
                "mask.png",
                "without_depth.png",
            ]
        }
        r["audit"]["source_depth_sha256"] = original_sha
        r["audit"]["full_depth_valid_fraction"] = float(
            ((converted > 0) & (converted < 65535)).mean()
        )
        r["edit_mask_fraction"] = float(
            (np.asarray(Image.open(folder / "mask.png")) > 127).mean()
        )
        dump(folder / "sample.json", r)
        return r

    result = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, r in enumerate(pool.map(build, rows)):
            result.append(r)
            if (i + 1) % 1000 == 0:
                print("BUILD_V2", i + 1, len(rows), flush=True)
    result.sort(key=lambda r: (r["canonical_scene_id"], r["sample_id"]))
    write(out / "all.jsonl", result)
    for key, values in [
        ("split", ["train", "val", "test"]),
        ("cohort", sorted({r["cohort"] for r in result})),
    ]:
        for value in values:
            write(out / (value + ".jsonl"), [r for r in result if r[key] == value])
    total = stats(result)
    if selection_config.get("texture_report"):
        total["texture_quality"] = dict(
            thresholds=selection_config["texture_report"]["thresholds"],
            metrics={
                k: helper["summary"](
                    [r["image_quality_audit"]["texture"][k] for r in result]
                )
                for k in selection_config["texture_report"]["thresholds"]
            },
        )
    total["cohort_percent"] = {
        k: 100 * v / len(result) for k, v in total["cohorts"].items()
    }
    liquid_rows = [r for r in result if r["cohort"] == "liquid_vessel"]
    liquid_stats = dict(
        samples=len(liquid_rows),
        physical_rooms=len({r["scene_group"] for r in liquid_rows}),
        parent_families=len({r["parent_sample_id"] for r in liquid_rows}),
        filled_instances=sum(l["valid"] for r in liquid_rows for l in r["liquid"]),
        materials=dict(
            Counter(
                l["material"] for r in liquid_rows for l in r["liquid"] if l["valid"]
            )
        ),
        fill_height_fractions=dict(
            Counter(
                str(l["fill_height_fraction"])
                for r in liquid_rows
                for l in r["liquid"]
                if l["valid"]
            )
        ),
    )
    total["liquid_augmentation"] = liquid_stats
    total["historical_quality_tiers"] = dict(
        Counter(
            r["background_quality_tier"]
            for r in result
            if r["cohort"] == "legacy_vessel"
        )
    )
    total["vessel_quality_tiers"] = dict(
        Counter(
            r["background_quality_tier"]
            for r in result
            if r["cohort"] in ["legacy_vessel", "recent_vessel"]
        )
    )
    total["by_cohort"] = {
        c: stats([r for r in result if r["cohort"] == c]) for c in total["cohorts"]
    }
    total["depth_conversion"] = dict(
        original_far_distribution=dict(
            Counter(str(r["source_depth_far_meters"]) for r in result)
        ),
        over_range_pixels_invalidated=sum(
            r["depth_conversion"]["over_range_invalidated_pixels"] for r in result
        ),
        max_added_quantization_error_m=max(
            r["depth_conversion"]["max_added_quantization_error_m"] for r in result
        ),
    )
    dump(out / "statistics.json", total)
    scene_catalog = {
        g: stats([r for r in result if r["scene_group"] == g])
        for g in sorted({r["scene_group"] for r in result})
    }
    for group, entry in scene_catalog.items():
        rr = [r for r in result if r["scene_group"] == group]
        entry["source_scene_ids"] = sorted({r["source_scene_id"] for r in rr})
        entry["recorded_blends"] = sorted(
            {r["source_blend"] for r in rr if r["source_blend"]}
        )
    dump(out / "scene_catalog.json", scene_catalog)
    catalog = {}
    for r in result:
        for obj in r["objects"]:
            entry = catalog.setdefault(
                obj["model_key"],
                dict(
                    category=obj["category"],
                    variant=obj["variant"],
                    instances=0,
                    samples=set(),
                    scenes=set(),
                    donor=obj["donor"],
                ),
            )
            entry["instances"] += 1
            entry["samples"].add(r["sample_id"])
            entry["scenes"].add(r["scene_group"])
    for entry in catalog.values():
        entry["samples"] = len(entry["samples"])
        entry["scenes"] = sorted(entry["scenes"])
    dump(out / "object_catalog.json", catalog)
    cfg = json.loads((source / "dataset_config.json").read_text())
    cfg.update(
        version=args.release_version,
        sample_count=len(result),
        created=helper["now"](),
        source_release="unified_v1_20261019",
        additional_source_batch="batch_double_planar_500_20261019",
        additional_source_batches=[e["batch"] for e in generated],
        depth=dict(
            unit="meter",
            definition="optical_axis",
            encoding="uint16_linear_far",
            far_meters=20.0,
            invalid=[0, 65535],
            valid_range_m=[0.001, 20],
            original_encoding_preserved="without_depth_original.png + source_depth_far_meters",
            policy="Decode original meters then reencode; out-of-range invalid; no rescaling of the scene",
        ),
        curation=dict(
            historical_vessel_limit=selection_config.get("legacy_limit", 3000),
            selection_config="provenance/curation/selection_config.json",
            complexity="Native clean RGB edges + depth discontinuities + inverse-depth plane residual in edit ROI",
            no_model_predictions_used=True,
            original_v1_preserved=True,
            quality_tier_counts=total["vessel_quality_tiers"],
            target_total=selection_config.get("target_total"),
            mode=selection_config.get("mode", "geometry_tiers"),
            vessel_cohort=selection_config.get("cohort_name", "legacy_vessel"),
        ),
        double_layer=dict(
            actual_in_this_frozen_release=total["cohorts"].get("double_planar", 0),
            batch_target=500,
            layers="two separated glass objects, not surfaces of one slab",
            air_gap_m=[0.10, 0.28],
            overlap_min_frame_fraction=0.16,
            extra_labels=[
                "glass_layer_1_amodal",
                "glass_layer_2_amodal",
                "double_layer_mask",
            ],
            generation_continues_independently=True,
            frozen_release_not_modified_by_background_generation=True,
        ),
        manifests={
            name: name + ".jsonl"
            for name in ["all", "train", "val", "test"] + sorted(total["cohorts"])
        },
        liquid_augmentation=dict(
            liquid_stats,
            split_policy="inherit parent and physical-room split",
            clean_policy="remove parent vessels and all added liquid; render both branches anew",
            geometry="watertight inner-cavity radial profiles, upright closed-bottom assets only",
            fill_definition="fraction of effective cavity height, not volume",
            fluid_dynamics=False,
        ),
    )
    if recent_mode:
        cfg["source_batches"] = sorted({r["original_batch"] for r in result})
        cfg["excluded_source_batches"] = selection_config["source_batches_excluded"]
        cfg["curation"].update(
            source_batches_allowed=selection_config["source_batches_allowed"],
            source_batches_excluded=selection_config["source_batches_excluded"],
            complexity="Recent source accepted data per user preference; structural measures are diagnostic, not an added strict-complexity inclusion gate",
            fixed_total=False,
            minimum_requested_total=15000,
        )
    if expanded_mode:
        cfg["source_batches"] = sorted({r["original_batch"] for r in result})
        cfg["excluded_source_batches"] = []
        cfg["curation"].update(
            recent_source_batches=selection_config["recent_source_batches"],
            earlier_source_batches=selection_config["earlier_source_batches"],
            earlier_strict_thresholds=selection_config["strict_thresholds"],
            earlier_selected=selection_config["earlier_selected"],
            fixed_total=False,
        )
        cfg["fresh_generation_batches"] = generated
        if selection_config.get("target_total"):
            cfg["curation"].update(
                earlier_per_room_cap=selection_config["earlier_per_room_cap"],
                earlier_quality_tiers=selection_config["earlier_quality_tiers"],
                image_audit_report=selection_config["image_audit_report"],
                future_policy=selection_config["future_policy"],
            )
            cfg["image_quality_policy"] = (
                "Native RGB clipping/contrast screening and paired native-image near-duplicate verification; see provenance/curation"
            )
            cfg["curation"]["fixed_total"] = True
    if selection_config.get("texture_report"):
        cfg["requested_total"] = selection_config["requested_total"]
        cfg["release_state"] = (
            f"complete_fixed{selection_config['requested_total']}"
            if len(result) == selection_config["requested_total"]
            else "quality_screened_partial_generation_continues"
        )
        cfg["texture_quality"] = selection_config["texture_report"]
        cfg["generation_plan"] = json.loads(
            (audit / "generation_plan.json").read_text()
        )
        cfg["double_layer"]["batch_target"] = 2000
        cfg["curation"].update(
            earlier_quality_tiers=selection_config["earlier_quality_tiers"],
            earlier_per_room_cap=selection_config["earlier_per_room_cap"],
            fixed_total=selection_config["exact_total_required"],
        )
    dump(out / "dataset_config.json", cfg)
    dump(out / "scene_split_assignment.json", assignments)
    shutil.copytree(audit, out / "provenance/curation")
    for entry in generated:
        shutil.copy2(
            base / entry["batch"] / "dataset_info.json",
            out / "provenance" / (entry["batch"] + "_dataset_info.json"),
        )
        execution = base / entry["batch"] / "fast_execution_profile.json"
        if execution.exists():
            shutil.copy2(
                execution,
                out / "provenance" / (entry["batch"] + "_fast_execution_profile.json"),
            )
            snapshot = base / entry["batch"] / "code_snapshot/fast_execution_v2"
            if snapshot.exists():
                shutil.copytree(
                    snapshot,
                    out / "provenance" / (entry["batch"] + "_fast_execution_v2"),
                )
        if entry["cohort"] in ["liquid_vessel", "fresh_vessel"]:
            shutil.copytree(
                base / entry["batch"] / "code_snapshot",
                out / "provenance" / (entry["batch"] + "_code_snapshot"),
            )
    for name in ["dataset_config.json", "validation_report.json"]:
        shutil.copy2(source / name, out / "provenance" / ("v1_" + name))
    for name in [
        "build_curated_layeredflow.py",
        "screen_layeredflow_backgrounds.py",
        "refine_layeredflow_backgrounds.py",
    ]:
        shutil.copy2(project / "tools" / name, out / "provenance" / name)
    # Keep full native accepted metadata and source paths per observation.
    dump(
        out / "provenance/source_release.json",
        dict(path=str(source), all_manifest_sha256=sha(source / "all.jsonl")),
    )
    lines = [
        f"# LayeredFlow Counterfactual 统一数据集 v{args.release_version}",
        "",
        f"实际已冻结 **{len(result):,} 对，{total['physical_rooms']} 个物理场景**。",
        "",
        "| 类型 | 数据对数 | 占比 |",
        "|---|---:|---:|",
    ]
    labels = {
        "legacy_vessel": "分级筛选历史容器",
        "recent_vessel": "新生成容器（10月17/18日）",
        "planar": "单层平面玻璃",
        "irregular": "不规则透明物体",
        "double_planar": "双层平面玻璃",
        "liquid_vessel": "含液体容器（原样本增广）",
        "fresh_vessel": "新增近期空容器（10月20日）",
    }
    for k, v in total["cohorts"].items():
        lines.append(f"| {labels[k]} | {v:,} | {total['cohort_percent'][k]:.2f}% |")
    lines += [
        "",
        "## 深度：统一 20 米编码",
        "",
        "100m 是旧 uint16 PNG 的编码量程。先按原来的量程还原米制深度，再重新编码为 20m，不能直接改量程参数而保留原像素值，否则真实距离会缩小五倍。所有当前 without_depth.png 均按 `float32(raw) * 20 / 65535` 解码，原始值 0、65535 无效。低于 1mm 或达到/超过 20m 的原有效值写为无效 0，不把它们截成 20m 平面。",
        "",
        "每条记录保存 source_depth_far_meters、depth_conversion；without_depth_original.png 保留原始编码。旧 100m 编码原始量化步长约 1.526mm；换成 20m 只能统一存储，不能恢复原来已丢失的精度。新增重编码误差不超过一个 20m 编码格，绝大多数值不超过半格约 0.153mm。",
        "",
        f"本次最大新增深度量化误差 {total['depth_conversion']['max_added_quantization_error_m']:.9f}m；超出 20m 而置无效的原有效像素共 {total['depth_conversion']['over_range_pixels_invalidated']:,} 个。",
        "",
        "## 历史数据筛选",
        "",
        f"扫描全部 42,120 对历史容器数据，本版保留 {total['cohorts'].get('legacy_vessel', 0):,} 对。检查玻璃编辑区域中的 clean RGB 和正确解码的 GT：RGB/深度联合边界、深度跨度、空间网格中的几何边界，以及逆深度对单平面的偏离。单纯桌面花纹、平墙纹理不能只凭 RGB 纹理通过。",
        "",
        f"本版房间配额上限 {selection_config.get('per_room_cap', 250)} 对。质量等级与数量：{total['historical_quality_tiers']}。strict_geometry 达到上一版最严格门槛；structured_geometry 达到初轮完整结构门槛；extended_geometry 通过配置中较宽的真实几何门槛，不能称为全部满足最严格复杂背景标准。若此版本只有一个等级，以实际配置为准。",
        "",
        "优先保留上一版严格核心与较高质量等级，再按房间和物体类别组合均衡取样。指标是几何复杂度代理，不等于语义分割或逐张人工确认。阈值、全部候选指标、保留ID在 provenance/curation/，不使用模型预测或模型评测指标挑选数据。未选样本仍在v1与原始批次中，当前核心集不收录。",
        "",
        "## 真正的双层平面玻璃",
        "",
        f"本发布已实际包含 {total['cohorts'].get('double_planar', 0)} 对。后台独立批次目标见dataset_config的generation_plan或double_layer；目标数没有被算成实际样本数，也不会改写本冻结发布。",
        "",
        "两个独立玻璃实体置于原场景硬质支撑上，法向间隔10–28cm，允许横向错位和小角度差。每层独立九点支撑检查、与房间的碰撞检查及两层互穿检查。不是把一块玻璃的前后表面当成两层。",
        "",
        "联合玻璃占全图40–70%；每层几何投影至少28%，两层重叠至少16%，每层独有区域至少0.8%。粗细两级光线检测要求经过两个独立玻璃实体，交点层间距至少5cm；重叠区域后方也必须有具体物体内容。clean分支同时去掉两片玻璃，保留支撑与夹具。",
        "",
        "新增 glass_layer_1_amodal.png、glass_layer_2_amodal.png、double_layer_mask.png 是几何投影标签；amodal包含被另一层遮挡的部分，不能冒充可见实例分割。原训练 mask.png 仍是联合膨胀编辑区。每对保留双层间隔、形态、光线审计及材质参数。",
        "",
        "## 使用与统计",
        "",
        "`train.jsonl`、`val.jsonl`、`test.jsonl` 可直接由现有 GeoLayerLast42K 加载，原生GT定义保持光轴米深度。按同一物理房间继承v1划分，旧2100张评测协议保持原样。",
        "",
        f"划分数量：{total['splits']}。实际类别、模型/目标身份、每房间覆盖、相机和光照参数见 statistics.json、object_catalog.json、scene_catalog.json；每条 sample.json 与 render_record.json 保留完整参数。",
        "",
        "所有文件路径相对发布根目录，样本在 samples/scene_XX/ 下。RGB、mask 和原始深度使用硬链接；重新编码的 depth 单独新写，原始硬链接从未原地修改。previews/ 保存统一 turbo 对数0.3–8m 的少量对比图，显示裁剪不改变数值。",
        "",
        "构建与验证脚本归档于 provenance/。原始 v1 配置归档于 provenance/v1_dataset_config.json；旧资产和全部源版本仍可从 v1 追溯。",
    ]
    if selection_config.get("target_total"):
        lines += [
            "",
            "## 固定总量",
            "",
            f"用户指定目标 {selection_config['target_total']:,} 组。本版使用构建前冻结的已完成双层记录计算历史容器预算，实际总量严格等于目标。后续双层生成完成时另建新版本，以新双层样本替换部分较低等级历史容器，保持总量，不重复采样凑数，也不改写本冻结清单。",
        ]
    if recent_mode:
        start = lines.index("## 历史数据筛选")
        end = lines.index("## 真正的双层平面玻璃")
        lines[start:end] = [
            "## 只收录平面玻璃之前的新容器批次",
            "",
            "用户指定使用平面玻璃之前新生成的容器，排除更早的formal/diversity。容器来源仅为 batch_latest_7000_20261017 和 batch_scene_coverage_7000_20261018；前者保留5,151对，后者保留5,950对，共11,101对。",
            "",
            "原始批次名中的7000是生成目标，不代表排除不合格房间后的可用数量。继续沿用用户排除的00、05、06、14、15及同物理房间别名，保留来源日志判定合格、模态文件完整且可解码的新样本。更早的batch_formal_12000、batch_diversity_20000在本发布中均为0条。",
            "",
            "部分新容器记录中的generator_version仍沿用diversity_v11，这是复用生成器代码的版本标签，不代表图像取自更早diversity批次。每条original_batch、original_sample、render_record、seed和输入SHA256可追溯实际来源。",
            "",
            "不再为凑齐15,000组从早期批次补样，也不再把新批次裁到旧的严格复杂背景子集。新容器以原批次合格门槛入选；background_complexity/structural_proxy_pass保留诊断值，可能为false，不能把全部新容器描述成满足最严格复杂背景要求。",
            "",
            "总量允许超过15,000组。后续合格双层玻璃继续追加到新的冻结版本，保留这些新容器，不再替换容器来维持固定总量。",
            "",
        ]
    if expanded_mode:
        start = lines.index("## 历史数据筛选")
        end = lines.index("## 真正的双层平面玻璃")
        lines[start:end] = (
            [
                "## 来源与复杂背景筛选",
                "",
                f"保留10月17/18日容器 {selection_config['recent_selected']:,} 对；从更早 formal/diversity 共31,019对中补入 {selection_config['earlier_selected']:,} 对。更早数据独立标记 legacy_vessel，新容器标记 recent_vessel。历史筛选等级与阈值见配置，不能把extended_geometry称为全部满足strict_geometry。近期容器按来源合格门槛与本版图像检查保留，背景结构指标保留作诊断。",
                "",
                "早期筛选依据是编辑区域内正确解码的clean GT与RGB：逆深度单平面残差、深度跨度、联合边界及4×4网格分布。各等级阈值见provenance/curation/selection_config.json。优先严格/标准结构，再按房间和物体类别均衡补充extended_geometry。几何代理不等于逐张人工审查；模型预测和评测分数没有参与筛选。",
                "",
                "继续排除用户不合格房间00、05、06、14、15及同物理房间别名。旧100米数据先正确还原米制，再重编码20米。房间划分继承v1，不跨集合混入同房间。",
                "",
                "## 新增生成批次",
                "",
                "新增批次使用独立随机种子与输出目录，保留已批准的玻璃面积、表面细节、背景物体和支撑碰撞门槛。每次发布只统计已完成且合格的真实样本；与已有图像重复的结果不纳入。当前后台批次目标见generation_plan；用户总目标为20,000对，生成目标不会被算成完成数量。",
                "",
                "| 批次 | 当前冻结数量 |",
                "|---|---:|",
            ]
            + [f"| {e['batch']} | {e['accepted']} |" for e in generated]
            + [
                "",
                "每个批次的完整配置与代码快照保留于原始目录，发布快照归档于provenance/curation。后续结果通过验证后发布新冻结版本并切换current，不改写已发布清单。总量遵循本版selection_config的target_total；如无此字段，则按实际合格数量发布。",
                "",
            ]
        )
    if selection_config.get("image_audit_report"):
        ia = selection_config["image_audit_report"]
        lines += (
            [
                "",
                "## 实际图像检查与重复审计",
                "",
                "高亮饱和按原生RGB三通道均≥250统计，检查全图和玻璃编辑ROI。全图或ROI超过35%，或ROI均值>220且饱和超过25%，判为本版不合格；另查黑场与低对比。这是像素代理，不等于人工标定的曝光真值。带玻璃/clean两图都检查。",
                "",
                "| 来源 | 审计数 | 像素质量不合格 |",
                "|---|---:|---:|",
            ]
            + [
                f"| {k} | {v['audited']} | {v['exposure_rejected']} |"
                for k, v in ia["batches"].items()
            ]
            + [
                "",
                f"统一v1候选中的精确输入SHA重复 {ia['exact_input_duplicate_count']}；严格成对近重复 {ia['near_duplicate_pairs']}。更宽的相似内容复查及最终排除数见provenance/curation。重复判定联合with/clean图和mask，并用原图SSIM/像素差复核。近似候选搜索无法证明没有遗漏的相似样本。",
                "",
                f"早期入选分级：{selection_config['earlier_quality_tiers']}。未满20,000时通过新生成补足；达到目标后，后续合格新样本通过新的冻结版本替换较低等级早期数据，维持20,000对。",
            ]
        )
    if selection_config.get("texture_report"):
        lines += [
            "",
            "## 弱纹理筛选与20000对进度",
            "",
            f"用户目标 **20,000对**，本冻结版当前实际 **{len(result):,}对**，尚差 **{max(0, 20000 - len(result)):,}对**。新增生成采用相同纹理/曝光门槛；补足后发布固定20,000对版本，不用不合格图像凑数。",
            "",
            "纹理在原生640×360 clean RGB、向内腐蚀1像素的编辑ROI内测量，排除mask轮廓造成的假边缘。Gaussian0.8抑制渲染噪声，联合Canny边缘、Sobel梯度、高通能量与4×4网格中细节的空间覆盖；单纯玻璃高光、单条桌沿和全图方差不能单独通过。",
            "",
            f"具体门槛：{selection_config['texture_report']['thresholds']}。每条image_quality_audit.texture保留局部网格测量，完整历史审计见 {selection_config['texture_audit_root']}。这是可复现的细节代理，不等于逐张人工审查。",
            "",
            "新生成器在入库前直接执行同一套原生图像纹理与曝光检查；此前暂停的宽松批次只取通过新检查的存量。generation_progress_20000.md与后台状态文件反映实际进度。",
        ]
    if liquid_rows:
        lines += [
            "",
            "## 含液体容器增广",
            "",
            f"本发布含 {len(liquid_rows)} 对，来自 {liquid_stats['parent_families']} 个父样本、{liquid_stats['physical_rooms']} 个物理场景。液体材质实例数 {liquid_stats['materials']}；有效内腔高度液位分布 {liquid_stats['fill_height_fractions']}（不是体积占比）。",
            "",
            "复用已筛选近期容器的相机、摆放、背景与配对灯光，原空容器保留；parent_sample_id可追溯来源，变体继承同一物理房间及父样本划分。带液体与clean两图均重新渲染，clean同时移除容器和液体，重新生成20m编码光轴深度。",
            "",
            "液体为内腔截面构造的封闭网格，检查穿壁、底部、自由液面和光学变化；本批只支持底部完整的宽口杯、圆瓶，缺底资产保持为空。使用折射、透射和体积吸收，微小液壁空气间隙属于渲染近似；未做流体动力学。继承的原目标可见性加上背景复现检查用于固定视角审计，不冒称通过平面玻璃的语义背景门槛。每张仍执行原生纹理/曝光/去重检查。",
        ]
    if selection_config.get("append_only_empty_vessels"):
        cfg["append_only_empty_vessels"] = {
            k: selection_config[k]
            for k in [
                "preserved_release",
                "preserved_samples",
                "preserved_manifest_sha256",
                "additional_empty_vessels",
            ]
        }
        dump(out / "dataset_config.json", cfg)
        lines += [
            "",
            "## 在已发布数据上追加空容器",
            "",
            f"完整保留 {selection_config['preserved_samples']} 对旧发布，追加 {selection_config['additional_empty_vessels']} 对空容器，总量 {len(result)} 对。新近期空容器标记fresh_vessel，历史补选仍标记legacy_vessel。相机、光照、物体类别/数量和物理房间划分全部可追溯。质量门槛和原有场景排除规则不变。",
        ]
    requested = selection_config.get(
        "requested_total", selection_config.get("target_total") or 20000
    )
    if requested != 20000:
        lines = [
            line.replace("20,000", f"{requested:,}").replace("20000", str(requested))
            for line in lines
        ]
        lines = [
            line.replace(
                f"尚差 **{max(0, 20000 - len(result)):,}对**",
                f"尚差 **{max(0, requested - len(result)):,}对**",
            )
            for line in lines
        ]
    (out / "README.md").write_text("\n".join(lines) + "\n")
    if expanded_mode:
        (out / "USAGE.md").write_text("""# 使用统一数据集

在 Depth-Anything-V2-main/metric_depth 目录运行：

```python
from pathlib import Path
from dataset.gl42k import GeoLayerLast42K
release = Path('../../data/layeredflow_counterfactual/current').resolve()
dataset = GeoLayerLast42K(release / 'train.jsonl', image_size=518, return_native=True)
```

清单中的文件路径相对于发布根目录。train/val/test继承物理房间划分；all是全部样本。legacy_vessel为按strict/structured/extended几何等级筛选的早期容器，recent_vessel为10月17/18日容器，其他为planar、irregular、double_planar。original_batch区分旧批次和此次新生成批次。

主GT按float32(raw)*20/65535还原光轴米深度，0、65535无效。原始深度及source_depth_far_meters保留；早期100m必须先按100m还原，不能直接乘20。重新编码不能恢复原先损失的量化精度。

双层附加标签glass_layer_1_amodal、glass_layer_2_amodal、double_layer_mask为几何投影。mask仍为膨胀编辑区域。预览统一turbo、对数0.3–8m，显示范围不修改GT。

后续生成通过新的冻结发布并验证后切换current；固定20000版本以新样本替换较低等级历史样本。新训练若需固定版本，请保存current.resolve()的路径。旧评测协议没有改动。
""")
        for name in [
            "select_expanded_layeredflow.py",
            "prepare_layeredflow_supplement.py",
            "run_layeredflow_supplement_queue.py",
            "select_audited_layeredflow_20000.py",
            "audit_layeredflow_images.py",
            "review_layeredflow_similarity.py",
            "audit_layeredflow_texture.py",
            "prepare_layeredflow_texture_batches.py",
            "run_layeredflow_texture_queue.py",
            "watch_layeredflow_texture_20000.py",
        ]:
            shutil.copy2(project / "tools" / name, out / "provenance" / name)
    dump(
        out / "build_status.json",
        dict(
            status="built_pending_validation",
            sample_count=len(result),
            cohorts=total["cohorts"],
        ),
    )
    print("BUILT_V2", len(result), total["cohorts"], flush=True)


if __name__ == "__main__":
    main()

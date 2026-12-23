import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from dataset.gl42k import GeoLayerLast42K
from generation.finalize import build_manifest, finalize
from generation.masks import annotate


class GenerationTest(unittest.TestCase):
    def test_render_to_dataset(self):

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            pair = root / "scene_01" / "001"
            pair.mkdir(parents=True)
            for name in ("with_rgb", "without_rgb"):
                Image.new("RGB", (5, 5)).save(pair / (name + ".png"))
            mask = np.zeros((5, 5), np.uint8)
            mask[2, 2] = 255
            Image.fromarray(mask).save(pair / "transparent_mask.png")
            meta = dict(
                scene_id=1,
                camera=dict(fx=2, fy=2, cx=2.5, cy=2.5),
                scene_units=dict(meters_per_world_unit=2),
            )
            (pair / "render_metadata.json").write_text(json.dumps(meta))
            depth = np.full((5, 5), 2, np.float32)
            depth[0, 0] = np.inf
            if os.environ.get("OPENCV_IO_ENABLE_OPENEXR") == "1":
                self.assertTrue(cv2.imwrite(str(pair / "without_depth.exr"), depth))
            else:
                reader = patch("generation.finalize.cv2.imread", return_value=depth)
                reader.start()
                self.addCleanup(reader.stop)
            finalize(pair, 3, 1, 20)
            manifest = root / "train.jsonl"
            build_manifest(root, manifest)
            with self.assertRaisesRegex(ValueError, "sam3_mask"):
                GeoLayerLast42K(manifest, image_size=28)
            with patch(
                "generation.masks.predict_mask", return_value=Image.new("L", (5, 5))
            ) as predict:
                annotate(manifest, root / "sam", None, dict(prompt="glass", radius=0))
                predict.assert_called_once()
            ds = GeoLayerLast42K(
                root / "sam" / manifest.name, image_size=28, return_native=True
            )
            self.assertFalse(ds[0]["transparent_mask"].any())
            self.assertTrue(ds[0]["native_edit_mask"].any())
            self.assertEqual(ds[0]["transparent_image"].shape, (3, 28, 28))
            z = np.array(Image.open(ds.samples[0]["without_depth"])) * 20.0 / 65535
            self.assertEqual(z[0, 0], 0)
            self.assertAlmostEqual(z[2, 2], 4, places=3)
            self.assertAlmostEqual(z[2, 4], 4 / np.sqrt(2), places=3)
            self.assertEqual(
                np.count_nonzero(np.array(Image.open(ds.samples[0]["mask"]))), 5
            )

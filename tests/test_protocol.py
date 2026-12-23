import unittest
from types import SimpleNamespace

import torch
from PIL import Image

from dataset.gl42k import check_paper_split
from generation.masks import predict_mask


class ProtocolTest(unittest.TestCase):
    def test_counts(self):
        for name, count in [("train", 37800), ("val", 2100), ("test", 2100)]:
            check_paper_split(name, count)
            with self.assertRaises(ValueError):
                check_paper_split(name, count - 1)

    def test_rgb_only(self):
        masks = torch.zeros((2, 1, 5, 7), dtype=torch.bool)
        masks[0, 0, 1, 2] = True
        masks[1, 0, 2, 4] = True
        proc = SimpleNamespace(
            set_image=lambda image: image,
            set_text_prompt=lambda state, prompt: {"masks": masks},
        )
        rgb = Image.new("RGB", (7, 5))
        self.assertEqual(sum(predict_mask(proc, rgb, "glass", 0).tobytes()), 510)
        masks.zero_()
        self.assertIsNone(predict_mask(proc, rgb, "glass", 1).getbbox())

import unittest

import torch
from PIL import Image

from geolayerlast import predict_depth


class DummyDepth(torch.nn.Module):
    def forward(self, image, mask, valid):
        assert image.shape == (1, 3, 644, 644)
        assert valid.dtype == torch.bool
        assert torch.equal(mask.bool(), valid)
        return valid[:, 0].float() * 2


class InferenceTest(unittest.TestCase):
    def test_native_depth(self):
        for size in [(13, 7), (7, 13), (1, 1500)]:
            depth = predict_depth(
                DummyDepth(),
                Image.new("RGB", size),
                Image.new("L", size, 255),
                device="cpu",
            )
            self.assertEqual(depth.shape, size[::-1])
            self.assertTrue((abs(depth - 2) < 1e-5).all())

    def test_size_mismatch(self):
        with self.assertRaises(ValueError):
            predict_depth(
                DummyDepth(),
                Image.new("RGB", (3, 4)),
                Image.new("L", (4, 3)),
                device="cpu",
            )

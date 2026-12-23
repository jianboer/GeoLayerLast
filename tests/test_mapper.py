import unittest

import torch

from geolayerlast.geomapper import GeoMapper


class MapperTest(unittest.TestCase):
    def test_identity_and_gradients(self):
        model = GeoMapper(8, 32, 8, 4, landmark_side=2)
        self.assertEqual(model.read_indices, {3, 7})
        source = torch.randn(2, 32, 3, 4)
        mask = torch.rand(2, 1, 3, 4)
        valid = torch.ones_like(mask, dtype=torch.bool)
        valid[:, :, :, -1] = False
        out = model(source, mask, mask, valid)
        torch.testing.assert_close(out["mapped"], source)
        torch.testing.assert_close(out["scale_log"], torch.zeros(2))
        out["mapped"].square().mean().backward()
        self.assertTrue(torch.isfinite(model.outputs[0].weight.grad).all())

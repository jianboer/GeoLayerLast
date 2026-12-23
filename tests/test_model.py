import unittest

import torch

from depth_anything_v2.dpt import DepthAnythingV2
from geolayerlast import GeoLayerLast
from geolayerlast.geomapper import GeoMapper
from geolayerlast.metrics import MODEL_CONFIGS


class RecoveryTest(unittest.TestCase):
    def test_source_only_inference_and_teacher(self):
        torch.manual_seed(7)
        model = GeoLayerLast(
            DepthAnythingV2(**MODEL_CONFIGS["vits"]),
            GeoMapper(384, 32, 8, 4, landmark_side=2),
            {"lora_rank": 2},
        ).eval()
        image = torch.randn(1, 3, 56, 56)
        mask = torch.rand(1, 1, 56, 56)
        with torch.no_grad():
            depth = model(image, mask)
            paired = model.forward_train(image, -image, mask, None)
            unpaired = model.forward_train(image, None, mask, None)
        self.assertEqual(depth.shape, (1, 56, 56))
        self.assertTrue(torch.isfinite(depth).all())
        self.assertIn("target", paired)
        self.assertNotIn("target", unpaired)
        torch.testing.assert_close(depth, unpaired["depth"])
        torch.testing.assert_close(depth, paired["depth"], atol=1e-4, rtol=1e-4)

    def test_first_joint_update(self):
        from geolayerlast.joint import (
            check_joint_gradients,
            joint_groups,
            split_weights,
        )

        torch.manual_seed(19)
        model = GeoLayerLast(
            DepthAnythingV2(**MODEL_CONFIGS["vits"]),
            GeoMapper(384, 32, 8, 4, landmark_side=2),
            {"lora_rank": 2},
        )
        model.requires_grad_(False)
        opt = torch.optim.AdamW(joint_groups(model), weight_decay=0)
        model.train()
        image = torch.randn(1, 3, 56, 56)
        mask = torch.rand(1, 1, 56, 56)
        before = [[p.detach().clone() for p in g["params"]] for g in opt.param_groups]
        model(image, mask).mean().backward()
        check_joint_gradients(opt)
        opt.step()
        for group, old in zip(opt.param_groups, before):
            self.assertTrue(
                any(not torch.equal(p, v) for p, v in zip(group["params"], old))
            )
        self.assertFalse(any(p.requires_grad for p in model.encoder.parameters()))
        self.assertTrue(
            all(
                n.endswith(("lora_A", "lora_B"))
                for n, p in model.decoder.named_parameters()
                if p.requires_grad
            )
        )
        values = {
            "feature_mapper." + n: p for n, p in model.feature_mapper.named_parameters()
        }
        values.update(
            {
                "decoder_lora." + n: p
                for n, p in model.decoder.named_parameters()
                if p.requires_grad
            }
        )
        self.assertEqual(
            set(split_weights(values)["feature_mapper"]),
            set(model.feature_mapper.state_dict()),
        )

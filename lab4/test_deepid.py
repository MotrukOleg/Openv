import unittest

import torch
import torch.nn.functional as F

from deepid_net import DeepIDNet
from defpool import DefPool2d


def brute_force(m, P, R, s):
    B, K, H, W = m.shape
    out_h, out_w = (H - 1) // s + 1, (W - 1) // s + 1
    best = torch.full((B, K, out_h, out_w), float("-inf"), dtype=m.dtype)
    arg = torch.zeros(B, K, out_h, out_w, 2, dtype=torch.long)
    for b in range(B):
        for k in range(K):
            for y in range(out_h):
                for x in range(out_w):
                    for dy in range(-R, R + 1):
                        for dx in range(-R, R + 1):
                            yy, xx = s * y + dy, s * x + dx
                            if not (0 <= yy < H and 0 <= xx < W):
                                continue
                            v = m[b, k, yy, xx] - P[k, dy + R, dx + R]
                            if v > best[b, k, y, x]:
                                best[b, k, y, x] = v
                                arg[b, k, y, x] = torch.tensor([dy, dx])
    return best, arg


class DefPoolTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_zero_penalty_is_max_pool(self):
        m = torch.randn(4, 96, 13, 13)
        layer = DefPool2d(96, R=2, stride=2)
        expected = F.max_pool2d(m, kernel_size=5, stride=2, padding=2)
        self.assertTrue(torch.equal(layer(m), expected))
        self.assertEqual(layer(m).shape, (4, 96, 7, 7))

    def test_matches_brute_force_with_penalty(self):
        m = torch.randn(2, 3, 9, 7)
        layer = DefPool2d(3, R=2, stride=2)
        layer.penalty.data = torch.rand(3, 5, 5)
        best, arg = layer(m, return_arg=True)
        expected_best, expected_arg = brute_force(m, layer.penalty.data, 2, 2)
        self.assertTrue(torch.allclose(best, expected_best))
        self.assertTrue(torch.equal(arg, expected_arg))

    def test_gradient_goes_only_through_chosen_shift(self):
        m = torch.randn(1, 1, 5, 5, requires_grad=True)
        layer = DefPool2d(1, R=1, stride=5)
        layer.penalty.data = torch.rand(1, 3, 3)
        with torch.no_grad():
            _, arg = layer(m, return_arg=True)
        layer(m)[0, 0, 0, 0].backward()
        dy, dx = arg[0, 0, 0, 0].tolist()
        expected_m = torch.zeros(5, 5)
        expected_m[dy, dx] = 1
        expected_p = torch.zeros(3, 3)
        expected_p[dy + 1, dx + 1] = -1
        self.assertTrue(torch.equal(m.grad[0, 0], expected_m))
        self.assertTrue(torch.equal(layer.penalty.grad[0], expected_p))

    def test_high_penalty_keeps_part_in_place(self):
        m = torch.zeros(1, 1, 5, 5)
        m[0, 0, 2, 3] = 1.0
        layer = DefPool2d(1, R=1, stride=1)
        self.assertEqual(layer(m)[0, 0, 2, 2].item(), 1.0)
        layer.penalty.data[0] = 10.0
        layer.penalty.data[0, 1, 1] = 0.0
        self.assertEqual(layer(m)[0, 0, 2, 2].item(), 0.0)

    def test_no_nan_gradient_from_inf_padding(self):
        m = torch.randn(2, 4, 6, 6, requires_grad=True)
        layer = DefPool2d(4)
        layer(m).sum().backward()
        self.assertTrue(torch.isfinite(m.grad).all())
        self.assertTrue(torch.isfinite(layer.penalty.grad).all())


class ModelTest(unittest.TestCase):
    def test_shapes_and_stages(self):
        crops = torch.randn(2, 3, 227, 227)
        for use_def in (False, True):
            model = DeepIDNet(5, use_def=use_def, pretrained=False)
            logits, deltas = model(crops)
            self.assertEqual(logits.shape, (2, 6))
            self.assertEqual(deltas.shape, (2, 20))

        model = DeepIDNet(5, pretrained=False)
        backbone = model.backbone
        model.set_stage(1)
        self.assertFalse(any(p.requires_grad for p in backbone.parameters()))
        self.assertTrue(model.def_pool.penalty.requires_grad)
        model.set_stage(2)
        self.assertFalse(any(p.requires_grad for p in backbone.conv1_5[:6].parameters()))
        self.assertTrue(all(p.requires_grad for p in backbone.conv1_5[6:].parameters()))
        self.assertTrue(all(p.requires_grad for p in backbone.head.parameters()))

    def test_googlenet_backbone(self):
        crops = torch.randn(2, 3, 227, 227)
        for use_def in (False, True):
            model = DeepIDNet(5, backbone="googlenet", use_def=use_def, pretrained=False)
            logits, deltas = model(crops)
            self.assertEqual(logits.shape, (2, 6))
            self.assertEqual(deltas.shape, (2, 20))

        model = DeepIDNet(5, backbone="googlenet", pretrained=False)
        batch_norms = [m for m in model.backbone.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        model.train()
        self.assertTrue(model.training)
        self.assertFalse(any(m.training for m in batch_norms))
        model.set_stage(2)
        self.assertFalse(any(p.requires_grad for p in model.backbone.early.parameters()))
        self.assertFalse(any(p.requires_grad for m in batch_norms for p in m.parameters()))
        self.assertTrue(any(p.requires_grad for p in model.backbone.late.parameters()))

    def test_frozen_penalty_stays_zero(self):
        model = DeepIDNet(5, learn_penalty=False, pretrained=False)
        self.assertFalse(model.def_pool.penalty.requires_grad)


if __name__ == "__main__":
    unittest.main()

import os
import subprocess
import sys
import tempfile
import time
import unittest

import cv2
import numpy as np
import torch

from deepid_net import DeepIDNet
from torchvision.ops import box_iou

from detection_data import (Record, RegionDataset, crop_to_tensor, decode_boxes, encode_boxes, gpu_crop_batch,
                            load_records, warp_crop)
from error_analysis import classify_errors
from proposals import compute_proposals, edge_boxes, load_proposals, proposal_path, selective_search
from train_eval import (_context_features, apply_context, average_precision, average_predictions, detect, detection_loss,
                        filter_proposals, fit_context, mean_ap, predictions_to_detections, scene_scores, select_ensemble,
                        train_detector)

CLASSES = ("red", "green")
COLORS = {"red": (0, 0, 255), "green": (0, 255, 0)}


def make_dataset(root, n, seed):
    rng = np.random.default_rng(seed)
    for d in ("img", "ann", "props"):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    ids = []
    for i in range(n):
        image_id, name = f"im{i:03d}", CLASSES[i % 2]
        img = rng.integers(0, 60, (240, 320, 3), dtype=np.uint8)
        w, h = rng.integers(60, 130, 2)
        x, y = rng.integers(0, 320 - w), rng.integers(0, 240 - h)
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), COLORS[name], -1)
        cv2.imwrite(os.path.join(root, "img", image_id + ".jpg"), img)
        with open(os.path.join(root, "ann", image_id + ".xml"), "w", encoding="utf-8") as f:
            f.write(f"<annotation><object><name>{name}</name><difficult>0</difficult><bndbox>"
                    f"<xmin>{x}</xmin><ymin>{y}</ymin><xmax>{x + w}</xmax><ymax>{y + h}</ymax>"
                    f"</bndbox></object></annotation>")
        gt = np.array([x, y, x + w, y + h], dtype=np.float32)
        jitter = gt + rng.normal(0, 6, (20, 4))
        x1, y1 = rng.uniform(0, 250, 60), rng.uniform(0, 170, 60)
        noise = np.stack([x1, y1, x1 + rng.uniform(20, 70, 60), y1 + rng.uniform(20, 70, 60)], axis=1)
        np.save(os.path.join(root, "props", image_id + ".npy"), np.concatenate([jitter, noise]).astype(np.float32))
        ids.append(image_id)
    ids_file = os.path.join(root, "ids.txt")
    with open(ids_file, "w", encoding="utf-8") as f:
        f.write("\n".join(ids))
    return load_records(os.path.join(root, "img"), os.path.join(root, "ann"), ids_file, CLASSES)


class UnitsTest(unittest.TestCase):
    def test_negative_cap_keeps_all_positives(self):
        with tempfile.TemporaryDirectory() as root:
            records = make_dataset(root, 4, 0)
            full = RegionDataset(records, os.path.join(root, "props"))
            capped = RegionDataset(records, os.path.join(root, "props"), max_neg_per_image=5)
        self.assertEqual((capped.labels > 0).sum(), (full.labels > 0).sum())
        self.assertLessEqual((capped.labels == 0).sum(), 4 * 5)
        self.assertEqual(len(capped.boxes), len(capped.labels))

    @unittest.skipUnless(torch.cuda.is_available(), "немає GPU")
    def test_gpu_crops_match_cpu_warp(self):
        rng = np.random.default_rng(0)
        img = cv2.GaussianBlur(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8), (0, 0), 3)
        boxes = np.array([[50, 40, 150, 200], [-20, -10, 60, 80], [200, 100, 319, 239], [10, 10, 30, 25]], np.float32)
        cpu = torch.stack([crop_to_tensor(warp_crop(img, b)) for b in boxes])
        gpu = gpu_crop_batch([img], boxes, np.zeros(4, np.int64), "cuda").cpu()
        self.assertEqual(gpu.shape, (4, 3, 227, 227))
        inner = (slice(None), slice(None), slice(20, 207), slice(20, 207))
        self.assertLess((cpu - gpu)[inner].abs().mean().item(), 0.05)
        two = gpu_crop_batch([img, img[::-1].copy()], boxes[:2], np.array([0, 1]), "cuda").cpu()
        self.assertTrue(torch.allclose(two[0], gpu[0], atol=1e-5))

    def test_cached_images_give_same_crops(self):
        with tempfile.TemporaryDirectory() as root:
            records = make_dataset(root, 3, 0)
            plain = RegionDataset(records, os.path.join(root, "props"))
            cached = RegionDataset(records, os.path.join(root, "props"), cache_images=True)
            for i in (0, 25, len(plain) - 1):
                self.assertTrue(torch.equal(plain[i][0], cached[i][0]))

    def test_box_roundtrip(self):
        p = np.array([[10, 20, 50, 80], [0, 0, 100, 40]], dtype=np.float32)
        g = np.array([[12, 18, 60, 70], [5, 5, 90, 50]], dtype=np.float32)
        self.assertTrue(np.allclose(decode_boxes(p, encode_boxes(p, g)), g, atol=1e-3))

    def test_warp_crop_keeps_16px_context(self):
        img = np.zeros((300, 300, 3), np.uint8)
        img[100:200, 100:200] = 255
        crop = warp_crop(img, np.array([100, 100, 200, 200], dtype=np.float32))
        self.assertEqual(crop.shape, (227, 227, 3))
        self.assertEqual(crop[113, 113, 0], 255)
        self.assertEqual(crop[5, 5, 0], 0)
        self.assertEqual(crop_to_tensor(crop).shape, (3, 227, 227))

    def test_warp_crop_outside_image(self):
        img = np.zeros((50, 50, 3), np.uint8)
        self.assertEqual(warp_crop(img, np.array([-30, -30, 10, 10], dtype=np.float32)).shape, (227, 227, 3))
        self.assertEqual(warp_crop(img, np.array([200, 200, 240, 240], dtype=np.float32)).shape, (227, 227, 3))

    def test_ap(self):
        self.assertAlmostEqual(average_precision(np.array([1, 1], dtype=np.int8), 2), 1.0)
        self.assertAlmostEqual(average_precision(np.array([0, 1], dtype=np.int8), 1), 0.5)
        self.assertAlmostEqual(average_precision(np.array([1, 0, 1], dtype=np.int8), 2), 1 / 2 + 1 / 2 * 2 / 3)
        self.assertAlmostEqual(average_precision(np.array([1, -1, 1], dtype=np.int8), 2), 1.0)
        self.assertEqual(average_precision(np.array([], dtype=np.int8), 3), 0.0)

    def test_ap_voc07_eleven_points(self):
        ap07 = lambda flags, npos: average_precision(np.array(flags, dtype=np.int8), npos, voc07=True)
        self.assertAlmostEqual(ap07([1, 1], 2), 1.0)
        self.assertAlmostEqual(ap07([0, 1], 1), 0.5)
        self.assertAlmostEqual(ap07([1, 0, 1], 2), (6 * 1 + 5 * 2 / 3) / 11)
        self.assertAlmostEqual(ap07([1, 0], 3), 4 / 11)
        self.assertAlmostEqual(ap07([1, -1, 1], 2), 1.0)
        self.assertEqual(ap07([], 3), 0.0)


EDGE_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "edgebox", "model.yml.gz")


@unittest.skipUnless(os.path.exists(EDGE_MODEL), "немає моделі для EdgeBoxes")
class ProposalsTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.records = make_dataset(self.root.name, 1, 0)
        self.img = cv2.imread(self.records[0].path)

    def covers_object(self, boxes):
        ious = box_iou(torch.from_numpy(boxes), torch.from_numpy(self.records[0].boxes))
        return ious.max().item()

    def test_edge_boxes_finds_the_object(self):
        boxes = edge_boxes(self.img, EDGE_MODEL)
        self.assertEqual(boxes.shape[1], 4)
        self.assertTrue((boxes[:, 2] >= boxes[:, 0]).all() and (boxes[:, 3] >= boxes[:, 1]).all())
        self.assertGreater(self.covers_object(boxes), 0.7)

    def test_proposal_workers_do_not_load_torch(self):
        lab4 = os.path.dirname(os.path.abspath(__file__))
        code = f"import sys; sys.path.insert(0, r'{lab4}'); import proposals; print('torch' in sys.modules)"
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), "False")

    def test_union_of_both_methods_is_cached(self):
        cache = os.path.join(self.root.name, "raw")
        compute_proposals(self.records, cache, EDGE_MODEL, n_jobs=2)
        boxes = load_proposals(cache, self.records[0])
        search = selective_search(self.img)
        edge = edge_boxes(self.img, EDGE_MODEL)
        self.assertEqual(len(boxes), len(np.unique(np.concatenate([search, edge]), axis=0)))
        self.assertGreater(self.covers_object(boxes), 0.7)


class EnsembleTest(unittest.TestCase):
    def setUp(self):
        gt = np.array([[10, 10, 50, 50]], dtype=np.float32)
        self.records = [Record(f"im{i}", "", gt, np.array([1]), np.array([False])) for i in range(4)]
        self.proposals = np.array([[10, 10, 50, 50], [100, 100, 140, 140]], dtype=np.float32)

    def prediction(self, right, wrong):
        probs = np.array([[1 - right, right], [1 - wrong, wrong]], dtype=np.float32)
        return {"proposals": self.proposals, "probs": probs, "deltas": np.zeros((2, 4), np.float32), "size": (200, 200)}

    def test_error_types(self):
        classes = ("cat", "dog", "car")
        gt = np.array([[0, 0, 100, 100], [200, 0, 300, 100], [0, 200, 100, 300]], dtype=np.float32)
        record = Record("im", "", gt, np.array([1, 2, 3]), np.zeros(3, dtype=bool))
        boxes = np.array([[0, 0, 100, 100], [0, 0, 100, 100], [0, 0, 40, 100], [200, 0, 300, 100],
                          [0, 200, 100, 300], [400, 400, 500, 500]], dtype=np.float32)
        det = {"boxes": boxes, "scores": np.linspace(0.9, 0.4, 6), "labels": np.ones(6, dtype=np.int64)}
        total, per_class = classify_errors([det], [record], classes, top_factor=6)
        self.assertEqual(per_class["cat"], {"Правильна": 1, "Локалізація": 2, "Схожий клас": 1, "Інший клас": 1, "Фон": 1})
        only_top, _ = classify_errors([det], [record], classes, top_factor=1)
        self.assertEqual(only_top, {"Правильна": 1, "Локалізація": 0, "Схожий клас": 0, "Інший клас": 0, "Фон": 0})

    def test_image_without_proposals(self):
        empty = {"proposals": np.zeros((0, 4), np.float32), "probs": np.zeros((0, 21), np.float16),
                 "deltas": np.zeros((0, 80), np.float16), "size": (200, 200)}
        d = predictions_to_detections([empty])[0]
        self.assertEqual(len(d["boxes"]), 0)
        self.assertEqual(d["class_scores"].shape, (0, 20))

    def test_average_predictions(self):
        averaged = average_predictions([[self.prediction(0.8, 0.2)], [self.prediction(0.4, 0.6)]])
        self.assertTrue(np.allclose(averaged[0]["probs"][:, 1], [0.6, 0.4]))

    def test_greedy_selection_keeps_only_useful_models(self):
        good = [self.prediction(0.9, 0.1)] * 4
        bad = [self.prediction(0.1, 0.9)] * 4
        selected, steps = select_ensemble({"bad": bad, "good": good}, self.records, 1)
        self.assertEqual(selected, ["good"])
        self.assertEqual(steps, [("good", 1.0)])

    def test_greedy_selection_combines_complementary_models(self):
        a = [self.prediction(0.9, 0.1)] * 2 + [self.prediction(0.3, 0.6)] * 2
        b = [self.prediction(0.3, 0.6)] * 2 + [self.prediction(0.9, 0.1)] * 2
        selected, steps = select_ensemble({"a": a, "b": b}, self.records, 1)
        self.assertEqual(set(selected), {"a", "b"})
        self.assertGreater(steps[1][1], steps[0][1])

    def test_binary_hinge_loss_per_class(self):
        zeros = torch.zeros(4, 3)
        labels = torch.tensor([0, 1, 2, 0])
        no_reg = torch.zeros(4, 8)
        self.assertAlmostEqual(detection_loss(zeros, no_reg, labels, torch.zeros(4, 4), 0.0, "hinge").item(), 2.0)
        confident = torch.tensor([[9.0, -2, -2], [9.0, 2, -2], [9.0, -2, 2], [9.0, -2, -2]])
        self.assertAlmostEqual(detection_loss(confident, no_reg, labels, torch.zeros(4, 4), 0.0, "hinge").item(), 0.0)
        logits = torch.randn(4, 3, requires_grad=True)
        detection_loss(logits, torch.randn(4, 8), labels, torch.zeros(4, 4), loss="hinge").backward()
        self.assertEqual(logits.grad[:, 0].abs().sum().item(), 0.0)

    def test_hinge_model_uses_zero_background_logit(self):
        model = DeepIDNet(2, pretrained=False, loss="hinge")
        probs = model.class_probs(torch.tensor([[50.0, 1.0, -1.0]]))
        self.assertTrue(torch.allclose(probs, torch.softmax(torch.tensor([[0.0, 1.0, -1.0]]), dim=1)))
        self.assertGreater(probs[0, 1].item(), probs[0, 0].item())

    def test_context_uses_scores_of_all_classes(self):
        dets = [{"boxes": np.array([[10, 10, 50, 50]], np.float32), "scores": np.array([0.9], np.float32),
                 "labels": np.array([1]), "class_scores": np.array([[0.9, 0.2]], np.float32)}]
        features = _context_features(dets[0]["class_scores"][0], np.zeros(1000, np.float32))
        self.assertEqual(features.shape, (1002,))
        self.assertAlmostEqual(features[0], np.log(0.9 / 0.1), places=5)


class PipelineTest(unittest.TestCase):
    def test_end_to_end_on_synthetic_data(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as root:
            records = make_dataset(root, 60, 0)
            props = os.path.join(root, "props")
            dataset = RegionDataset(records, props)

            model = DeepIDNet(2, pretrained=False)
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            history = train_detector(model, dataset, device, warm_iters=20, fine_iters=400, lr=0.05, threads=8, penalty_lr_mult=1.0,
                                     log_every=100)
            print(f"\n{(time.time() - t0) / 420:.3f} с/ітер")
            if device == "cuda":
                print(f"пік VRAM: {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} ГБ")
            self.assertTrue(np.isfinite(history).all())
            self.assertLess(np.mean(history[-20:]), np.mean(history[:20]))
            self.assertGreater(model.def_pool.penalty.abs().max().item(), 0)

            kept = filter_proposals(model, records, props, os.path.join(root, "kept"), device, score_thr=0.01)
            self.assertTrue(os.path.exists(proposal_path(os.path.join(root, "kept"), records[0].image_id)))
            print("боксів після відсіювання:", kept.mean())

            dets = detect(model, records, props, device)
            held_out_root = os.path.join(root, "held_out")
            held_out = make_dataset(held_out_root, 20, 1)
            held_dets = detect(model, held_out, os.path.join(held_out_root, "props"), device)
            m_ap, ap = mean_ap(held_dets, held_out, 2)
            print("mAP на окремих зображеннях:", m_ap, ap)
            self.assertGreater(m_ap, 0.75)  # синтетичний наскрізний тест: на різних GPU mAP коливається близько 0,8

            classifier = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.LazyLinear(1000))
            scene = scene_scores(records, device, classifier=classifier)
            self.assertEqual(scene.shape, (60, 1000))
            held_scene = scene_scores(held_out, device, classifier=classifier)
            refined = apply_context(held_dets, held_scene, fit_context(dets, records, scene, 2))
            self.assertEqual(sum(len(d["scores"]) for d in refined), sum(len(d["scores"]) for d in held_dets))
            context_map = mean_ap(refined, held_out, 2)[0]
            print("mAP з контекстом:", context_map)
            self.assertGreater(context_map, m_ap - 0.1)


if __name__ == "__main__":
    unittest.main()

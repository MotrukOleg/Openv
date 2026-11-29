import os
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from torchvision.ops import box_iou, roi_align

from proposals import load_proposals

VOC_CLASSES = ("aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
               "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor")

SIZE, CONTEXT = 227, 16
RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
RGB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
BOX_STD = np.array([0.1, 0.1, 0.2, 0.2], dtype=np.float32)
BGR_FILL = tuple(float(v) for v in (RGB_MEAN[::-1] * 255))


@dataclass
class Record:
    image_id: str
    path: str
    boxes: np.ndarray
    labels: np.ndarray
    difficult: np.ndarray


def _read_annotation(xml_path, class_to_label):
    boxes, labels, difficult = [], [], []
    for obj in ET.parse(xml_path).getroot().findall("object"):
        label = class_to_label.get(obj.findtext("name"))
        if label is None:
            continue
        b = obj.find("bndbox")
        boxes.append([float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")])
        labels.append(label)
        difficult.append(obj.findtext("difficult", "0") == "1")
    return (np.array(boxes, dtype=np.float32).reshape(-1, 4), np.array(labels, dtype=np.int64),
            np.array(difficult, dtype=bool))


def load_records(image_dir, ann_dir, ids_file, classes, ext=".jpg", keep_empty=True):
    class_to_label = {c: i + 1 for i, c in enumerate(classes)}
    with open(ids_file, encoding="utf-8") as f:
        ids = [line.split()[0] for line in f if line.strip()]
    records = []
    for image_id in ids:
        boxes, labels, difficult = _read_annotation(os.path.join(ann_dir, image_id + ".xml"), class_to_label)
        if len(boxes) or keep_empty:
            records.append(Record(image_id, os.path.join(image_dir, image_id + ext), boxes, labels, difficult))
    return records


def warp_crop(img, box):
    x1, y1, x2, y2 = box
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    inner = SIZE - 2 * CONTEXT
    cx, cy = CONTEXT * w / inner, CONTEXT * h / inner
    X1, Y1 = int(np.floor(x1 - cx)), int(np.floor(y1 - cy))
    X2, Y2 = max(int(np.ceil(x2 + cx)), X1 + 1), max(int(np.ceil(y2 + cy)), Y1 + 1)
    H, W = img.shape[:2]
    crop = img[max(Y1, 0):min(Y2, H), max(X1, 0):min(X2, W)]
    if crop.size == 0:
        return np.full((SIZE, SIZE, 3), BGR_FILL, dtype=np.uint8)
    crop = cv2.copyMakeBorder(crop, max(-Y1, 0), max(Y2 - H, 0), max(-X1, 0), max(X2 - W, 0),
                              cv2.BORDER_CONSTANT, value=BGR_FILL)
    interp = cv2.INTER_AREA if crop.shape[1] > SIZE or crop.shape[0] > SIZE else cv2.INTER_LINEAR
    return cv2.resize(crop, (SIZE, SIZE), interpolation=interp)


def gpu_crop_batch(images, boxes, owner, device):
    """Те саме, що warp_crop + crop_to_tensor, але на GPU через roi_align. images: BGR uint8 масиви, owner: індекс зображення для кожного бокса."""
    tensors = [torch.from_numpy(np.ascontiguousarray(im)).to(device, non_blocking=True) for im in images]
    height, width = max(t.shape[0] for t in tensors), max(t.shape[1] for t in tensors)
    mean = torch.tensor(RGB_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(RGB_STD, device=device).view(3, 1, 1)
    stack = torch.zeros(len(tensors), 3, height, width, device=device)
    for j, t in enumerate(tensors):
        stack[j, :, :t.shape[0], :t.shape[1]] = (t.flip(-1).permute(2, 0, 1).float() / 255 - mean) / std
    b = torch.as_tensor(np.asarray(boxes, dtype=np.float32), device=device)
    w, h = (b[:, 2] - b[:, 0]).clamp(min=1), (b[:, 3] - b[:, 1]).clamp(min=1)
    cx, cy = CONTEXT * w / (SIZE - 2 * CONTEXT), CONTEXT * h / (SIZE - 2 * CONTEXT)
    rois = torch.stack([torch.as_tensor(np.asarray(owner), device=device, dtype=torch.float32),
                        b[:, 0] - cx, b[:, 1] - cy, b[:, 0] + w + cx, b[:, 1] + h + cy], dim=1)
    return roi_align(stack, rois, output_size=(SIZE, SIZE), spatial_scale=1.0, sampling_ratio=-1, aligned=True)


def crop_to_tensor(crop):
    x = (crop[:, :, ::-1].astype(np.float32) / 255.0 - RGB_MEAN) / RGB_STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def encode_boxes(proposals, gt):
    pw, ph = np.maximum(proposals[:, 2] - proposals[:, 0], 1), np.maximum(proposals[:, 3] - proposals[:, 1], 1)
    gw, gh = np.maximum(gt[:, 2] - gt[:, 0], 1), np.maximum(gt[:, 3] - gt[:, 1], 1)
    t = np.stack([((gt[:, 0] + gt[:, 2]) - (proposals[:, 0] + proposals[:, 2])) / 2 / pw,
                  ((gt[:, 1] + gt[:, 3]) - (proposals[:, 1] + proposals[:, 3])) / 2 / ph,
                  np.log(gw / pw), np.log(gh / ph)], axis=1)
    return t / BOX_STD


def decode_boxes(proposals, deltas):
    d = deltas * BOX_STD
    pw, ph = np.maximum(proposals[:, 2] - proposals[:, 0], 1), np.maximum(proposals[:, 3] - proposals[:, 1], 1)
    cx = (proposals[:, 0] + proposals[:, 2]) / 2 + d[:, 0] * pw
    cy = (proposals[:, 1] + proposals[:, 3]) / 2 + d[:, 1] * ph
    w, h = pw * np.exp(np.clip(d[:, 2], -4, 4)), ph * np.exp(np.clip(d[:, 3], -4, 4))
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)


class RegionDataset(Dataset):
    def __init__(self, records, proposal_dir, pos_iou=0.5, max_neg_per_image=None, seed=0, cache_images=False):
        rng = np.random.default_rng(seed)
        self.paths = [r.path for r in records]
        self.images = None
        if cache_images:
            with ThreadPoolExecutor(8) as pool:
                self.images = list(pool.map(cv2.imread, self.paths))
        image_idx, boxes, labels, targets = [], [], [], []
        for i, r in enumerate(records):
            p = load_proposals(proposal_dir, r)
            keep = ~r.difficult
            gt, gt_labels = r.boxes[keep], r.labels[keep]
            p = np.concatenate([p, gt]).astype(np.float32)
            y = np.zeros(len(p), dtype=np.int64)
            t = np.zeros((len(p), 4), dtype=np.float32)
            if len(gt):
                best_iou, best_gt = box_iou(torch.from_numpy(p), torch.from_numpy(gt)).max(dim=1)
                best_iou, best_gt = best_iou.numpy(), best_gt.numpy()
                pos = best_iou >= pos_iou
                y[pos] = gt_labels[best_gt[pos]]
                t[pos] = encode_boxes(p[pos], gt[best_gt[pos]])
            neg = np.flatnonzero(y == 0)
            if max_neg_per_image is not None and len(neg) > max_neg_per_image:
                keep_mask = np.ones(len(p), dtype=bool)
                keep_mask[rng.choice(neg, len(neg) - max_neg_per_image, replace=False)] = False
                p, y, t = p[keep_mask], y[keep_mask], t[keep_mask]
            image_idx.append(np.full(len(p), i, dtype=np.int32))
            boxes.append(p)
            labels.append(y)
            targets.append(t)
        self.image_idx = np.concatenate(image_idx)
        self.boxes = np.concatenate(boxes)
        self.labels = np.concatenate(labels)
        self.targets = np.concatenate(targets)

    def __len__(self):
        return len(self.labels)

    def image(self, k):
        return self.images[k] if self.images is not None else cv2.imread(self.paths[k])

    def gpu_batch(self, indices, device):
        indices = np.asarray(indices)
        unique, owner = np.unique(self.image_idx[indices], return_inverse=True)
        crops = gpu_crop_batch([self.image(k) for k in unique], self.boxes[indices], owner, device)
        return crops, torch.from_numpy(self.labels[indices]), torch.from_numpy(self.targets[indices])

    def __getitem__(self, i):
        k = self.image_idx[i]
        img = self.images[k] if self.images is not None else cv2.imread(self.paths[k])
        return crop_to_tensor(warp_crop(img, self.boxes[i])), int(self.labels[i]), torch.from_numpy(self.targets[i])


class BalancedBatchSampler(Sampler):
    def __init__(self, labels, iters, n_pos=32, n_neg=96, seed=0):
        self.pos, self.neg = np.flatnonzero(labels > 0), np.flatnonzero(labels == 0)
        if not len(self.pos) or not len(self.neg):
            raise ValueError("Потрібні і позитивні, і негативні регіони")
        self.iters, self.n_pos, self.n_neg, self.seed = iters, n_pos, n_neg, seed

    def __len__(self):
        return self.iters

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        for _ in range(self.iters):
            pos = self.pos[rng.integers(len(self.pos), size=self.n_pos)]
            neg = self.neg[rng.integers(len(self.neg), size=self.n_neg)]
            yield np.concatenate([pos, neg]).tolist()

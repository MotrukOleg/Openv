import copy
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.svm import LinearSVC
from torchvision.models import AlexNet_Weights, alexnet
from torchvision.ops import box_iou, nms

from detection_data import (BalancedBatchSampler, RGB_MEAN, RGB_STD, crop_to_tensor, decode_boxes, gpu_crop_batch,
                            warp_crop)
from proposals import load_proposals, proposal_path


def detection_loss(logits, deltas, labels, targets, reg_weight=1.0, loss="softmax"):
    if loss == "softmax":
        cls_loss = F.cross_entropy(logits, labels)
    else:
        signs = F.one_hot(labels, logits.shape[1])[:, 1:].float() * 2 - 1
        cls_loss = F.relu(1 - signs * logits[:, 1:]).sum(dim=1).mean()
    pos = labels > 0
    if not pos.any():
        return cls_loss
    chosen = deltas.view(len(labels), -1, 4)[pos, labels[pos] - 1]
    return cls_loss + reg_weight * F.smooth_l1_loss(chosen, targets[pos])


def _threaded_batches(dataset, sampler, threads, prefetch=4):
    """Потоки замість процесів DataLoader: кожен процес із torch на Windows резервує кілька ГБ пам'яті."""
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max(threads, 1)) as crop_pool, ThreadPoolExecutor(1) as batch_pool:
        def load(indices):
            crops, labels, targets = zip(*crop_pool.map(dataset.__getitem__, indices))
            return torch.stack(crops), torch.tensor(labels), torch.stack(targets)

        pending = deque()
        for indices in sampler:
            pending.append(batch_pool.submit(load, indices))
            if len(pending) > prefetch:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _gpu_batches(dataset, sampler, device):
    for indices in sampler:
        yield dataset.gpu_batch(indices, device)


def _run_stage(model, dataset, opt, iters, device, history, threads, seed, decay_at, log_every, reg_weight, log_path):
    sampler = BalancedBatchSampler(dataset.labels, iters, seed=seed)
    batches = _gpu_batches(dataset, sampler, device) if device == "cuda" else _threaded_batches(dataset, sampler, threads)
    t0 = time.time()
    for it, (crops, labels, targets) in enumerate(batches, 1):
        if decay_at and it == decay_at:
            for group in opt.param_groups:
                group["lr"] *= 0.1
        crops, labels, targets = crops.to(device), labels.to(device), targets.to(device)
        logits, deltas = model(crops)
        loss = detection_loss(logits, deltas, labels, targets, reg_weight, model.loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        history.append(loss.item())
        if log_every and it % log_every == 0:
            mean_loss = np.mean(history[-log_every:])
            line = f"iter {it}/{iters}  loss {mean_loss:.4f}  {(time.time() - t0) / it:.3f} с/ітер"
            print(line)
            if log_path:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")


def train_detector(model, dataset, device, warm_iters=5000, fine_iters=15000, lr=1e-3, wd=5e-4, reg_weight=1.0,
                   threads=8, log_every=500, seed=0, penalty_lr_mult=100.0, log_path=None):
    """Штрафи def-pooling отримують lr у penalty_lr_mult разів більший: їхні градієнти на порядки менші за значення карт частин."""
    model.to(device).train()
    history = []

    groups = [{"params": model.new_parameters(), "lr": lr, "weight_decay": wd}]
    if model.use_def and model.def_pool.penalty.requires_grad:
        groups.append({"params": [model.def_pool.penalty], "lr": lr * penalty_lr_mult, "weight_decay": 0.0})

    model.set_stage(1)
    if warm_iters:
        opt = torch.optim.SGD(groups, momentum=0.9)
        _run_stage(model, dataset, opt, warm_iters, device, history, threads, seed, None, log_every,
                   reg_weight, log_path)

    model.set_stage(2)
    if fine_iters:
        groups = [dict(g) for g in groups]
        groups.append({"params": model.fine_tune_parameters(), "lr": lr * 0.1, "weight_decay": wd})
        opt = torch.optim.SGD(groups, momentum=0.9)
        _run_stage(model, dataset, opt, fine_iters, device, history, threads, seed + 1,
                   fine_iters - fine_iters // 3, log_every, reg_weight, log_path)
    return history


_CROP_POOL = ThreadPoolExecutor(8)


@torch.no_grad()
def _forward_boxes(model, img, boxes, device, batch_size):
    cv2.setNumThreads(1)
    probs, deltas = [], []
    for i in range(0, len(boxes), batch_size):
        chunk = boxes[i:i + batch_size]
        if device == "cuda":
            crops = gpu_crop_batch([img], chunk, np.zeros(len(chunk), np.int64), device)
        else:
            crops = torch.stack(list(_CROP_POOL.map(lambda b: crop_to_tensor(warp_crop(img, b)), chunk))).to(device)
        logits, d = model(crops)
        probs.append(model.class_probs(logits).cpu())
        deltas.append(d.cpu())
    return torch.cat(probs).numpy(), torch.cat(deltas).numpy()


@torch.no_grad()
def filter_proposals(model, records, src_dir, dst_dir, device, score_thr=0.05, max_keep=300, batch_size=256):
    """Bounding box rejection: лишає бокси, де оцінка хоч одного класу вища за поріг."""
    os.makedirs(dst_dir, exist_ok=True)
    model.to(device).eval()
    kept = []
    for r in records:
        path = proposal_path(dst_dir, r.image_id)
        if not os.path.exists(path):
            boxes = load_proposals(src_dir, r)
            if len(boxes):
                probs, _ = _forward_boxes(model, cv2.imread(r.path), boxes, device, batch_size)
                best = probs[:, 1:].max(axis=1)
                order = np.argsort(-best)[:max_keep]
                boxes = boxes[order[best[order] >= score_thr]]
            np.save(path, boxes)
        kept.append(len(np.load(path)))
    return np.array(kept)


@torch.no_grad()
def predict_boxes(model, records, proposal_dir, device, batch_size=256):
    model.to(device).eval()
    predictions = []
    for r in records:
        img = cv2.imread(r.path)
        proposals = load_proposals(proposal_dir, r)
        if len(proposals):
            probs, deltas = _forward_boxes(model, img, proposals, device, batch_size)
        else:
            probs = np.zeros((0, model.num_classes + 1), np.float32)
            deltas = np.zeros((0, 4 * model.num_classes), np.float32)
        predictions.append({"proposals": proposals, "probs": probs.astype(np.float16),
                            "deltas": deltas.astype(np.float16), "size": img.shape[:2]})
    return predictions


def average_predictions(members):
    averaged = []
    for per_image in zip(*members):
        averaged.append({"proposals": per_image[0]["proposals"], "size": per_image[0]["size"],
                         "probs": np.mean([p["probs"] for p in per_image], axis=0, dtype=np.float32),
                         "deltas": np.mean([p["deltas"] for p in per_image], axis=0, dtype=np.float32)})
    return averaged


def predictions_to_detections(predictions, score_thr=0.05, nms_iou=0.3, per_image=100):
    results = []
    for p in predictions:
        proposals, probs, (H, W) = p["proposals"], p["probs"].astype(np.float32), p["size"]
        num_classes = probs.shape[1] - 1
        # явна кількість класів: після відсіювання на зображенні може не лишитися жодного бокса, і тоді -1 не виводиться
        deltas = p["deltas"].astype(np.float32).reshape(len(proposals), num_classes, 4)
        all_boxes, all_scores, all_labels = [np.zeros((0, 4), np.float32)], [np.zeros(0, np.float32)], [np.zeros(0, np.int64)]
        all_class_scores = [np.zeros((0, num_classes), np.float32)]
        for c in range(1, num_classes + 1):
            idx = np.flatnonzero(probs[:, c] >= score_thr)
            if not len(idx):
                continue
            boxes = decode_boxes(proposals[idx], deltas[idx, c - 1])
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, W)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, H)
            scores = probs[idx, c]
            keep = nms(torch.from_numpy(boxes).float(), torch.from_numpy(scores), nms_iou).numpy()
            all_boxes.append(boxes[keep].astype(np.float32))
            all_scores.append(scores[keep])
            all_labels.append(np.full(len(keep), c, dtype=np.int64))
            all_class_scores.append(probs[idx[keep], 1:])
        boxes, scores, labels = np.concatenate(all_boxes), np.concatenate(all_scores), np.concatenate(all_labels)
        class_scores = np.concatenate(all_class_scores)
        top = np.argsort(-scores)[:per_image]
        results.append({"boxes": boxes[top], "scores": scores[top], "labels": labels[top],
                        "class_scores": class_scores[top]})
    return results


def detect(model, records, proposal_dir, device, score_thr=0.05, nms_iou=0.3, per_image=100, batch_size=256):
    predictions = predict_boxes(model, records, proposal_dir, device, batch_size)
    return predictions_to_detections(predictions, score_thr, nms_iou, per_image)


def select_ensemble(predictions_by_name, records, num_classes, voc07=False):
    """Жадібний відбір: додає модель, яка найбільше підвищує mAP, і зупиняється, коли приросту немає."""
    def score(names):
        averaged = average_predictions([predictions_by_name[n] for n in names])
        return mean_ap(predictions_to_detections(averaged), records, num_classes, voc07=voc07)[0]

    selected, best, steps = [], -1.0, []
    while len(selected) < len(predictions_by_name):
        candidates = {n: score(selected + [n]) for n in predictions_by_name if n not in selected}
        name = max(candidates, key=candidates.get)
        if candidates[name] <= best:
            break
        selected.append(name)
        best = candidates[name]
        steps.append((name, best))
    return selected, steps


def _match_class(detections, records, c, iou_thr):
    """Позначки по спадних оцінках: 1 — TP, 0 — FP, -1 — збіг зі складним (difficult) об'єктом, не рахується."""
    entries = [(d["scores"][j], i, j) for i, d in enumerate(detections) for j in np.flatnonzero(d["labels"] == c)]
    entries.sort(key=lambda e: -e[0])
    used = {}
    flags = np.zeros(len(entries), dtype=np.int8)
    for n, (_, i, j) in enumerate(entries):
        r = records[i]
        gt_idx = np.flatnonzero(r.labels == c)
        if not len(gt_idx):
            continue
        ious = box_iou(torch.from_numpy(detections[i]["boxes"][j:j + 1]).float(),
                       torch.from_numpy(r.boxes[gt_idx]).float())[0]
        best, pos = ious.max(dim=0)
        if best.item() < iou_thr:
            continue
        g = gt_idx[pos.item()]
        if r.difficult[g]:
            flags[n] = -1
        elif (i, g) not in used:
            used[(i, g)] = True
            flags[n] = 1
    npos = sum(int(((r.labels == c) & ~r.difficult).sum()) for r in records)
    return entries, flags, npos


def average_precision(flags, npos, voc07=False):
    """voc07=True — офіційна метрика VOC 2007: середня точність у 11 точках повноти 0, 0.1, ..., 1."""
    if npos == 0:
        return float("nan")
    flags = flags[flags >= 0]
    tp, fp = np.cumsum(flags == 1), np.cumsum(flags == 0)
    recall, precision = tp / npos, tp / np.maximum(tp + fp, 1)
    if voc07:
        return float(np.mean([precision[recall >= t].max() if (recall >= t).any() else 0.0
                              for t in np.linspace(0, 1, 11)]))
    recall = np.concatenate([[0.0], recall, [1.0]])
    precision = np.concatenate([[0.0], precision, [0.0]])
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    steps = np.flatnonzero(recall[1:] != recall[:-1])
    return float(((recall[steps + 1] - recall[steps]) * precision[steps + 1]).sum())


def mean_ap(detections, records, num_classes, iou_thr=0.5, voc07=False):
    ap = np.array([average_precision(*_match_class(detections, records, c, iou_thr)[1:], voc07=voc07)
                   for c in range(1, num_classes + 1)])
    return float(np.nanmean(ap)), ap


@torch.no_grad()
def scene_scores(records, device, classifier=None, batch_size=64):
    if classifier is None:
        classifier = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)
    classifier.to(device).eval()
    mean = torch.tensor(RGB_MEAN).view(3, 1, 1)
    std = torch.tensor(RGB_STD).view(3, 1, 1)
    out = []
    for i in range(0, len(records), batch_size):
        batch = []
        for r in records[i:i + batch_size]:
            img = cv2.resize(cv2.imread(r.path)[:, :, ::-1], (224, 224), interpolation=cv2.INTER_AREA)
            batch.append((torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255 - mean) / std)
        out.append(F.softmax(classifier(torch.stack(batch).to(device)), dim=1).cpu().numpy())
    return np.concatenate(out)


def _context_features(class_scores, scene):
    p = np.clip(class_scores, 1e-6, 1 - 1e-6)
    return np.concatenate([np.log(p / (1 - p)), scene])


def fit_context(detections, records, scene, num_classes, iou_thr=0.5):
    """Як у статті: для кожного класу SVM на [оцінки регіону для всіх класів, 1000 оцінок сцени]."""
    models = {}
    for c in range(1, num_classes + 1):
        entries, flags, _ = _match_class(detections, records, c, iou_thr)
        keep = flags >= 0
        y = flags[keep]
        if len(np.unique(y)) < 2:
            continue
        X = np.stack([_context_features(detections[i]["class_scores"][j], scene[i])
                      for (_, i, j), k in zip(entries, keep) if k])
        models[c] = LinearSVC(C=1.0, max_iter=5000).fit(X, y)
    return models


def apply_context(detections, scene, models):
    refined = copy.deepcopy(detections)
    for i, d in enumerate(refined):
        for j, c in enumerate(d["labels"]):
            if c in models:
                x = _context_features(d["class_scores"][j], scene[i])[None]
                d["scores"][j] = models[c].decision_function(x)[0]
    return refined

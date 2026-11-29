"""Аналіз помилок детектора в стилі Hoiem et al. (ECCV 2012), як у R-CNN: до якого типу належать найвпевненіші детекції."""
import numpy as np

TYPES = ("Правильна", "Локалізація", "Схожий клас", "Інший клас", "Фон")

# Групи схожих класів для VOC (як у Hoiem et al.): плутанина всередині групи — «схожий клас».
VOC_GROUPS = (("bird", "cat", "cow", "dog", "horse", "sheep"),
              ("aeroplane", "bicycle", "boat", "bus", "car", "motorbike", "train"),
              ("chair", "diningtable", "sofa"))


def _iou(box, boxes):
    if not len(boxes):
        return np.zeros(0)
    x1, y1 = np.maximum(box[0], boxes[:, 0]), np.maximum(box[1], boxes[:, 1])
    x2, y2 = np.minimum(box[2], boxes[:, 2]), np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-9)


def similar_labels(classes, groups=VOC_GROUPS):
    """Для мітки c (з 1) — множина міток схожих класів, без самої c."""
    index = {name: i + 1 for i, name in enumerate(classes)}
    out = {c: set() for c in range(1, len(classes) + 1)}
    for group in groups:
        labels = {index[n] for n in group if n in index}
        for c in labels:
            out[c] = labels - {c}
    return out


def classify_errors(detections, records, classes, top_factor=1.0, iou_hit=0.5, iou_near=0.1, groups=VOC_GROUPS):
    """Для кожного класу бере top_factor × (кількість об'єктів класу) найвпевненіших детекцій і розкладає їх на типи.

    Пріоритет як у Hoiem: правильна > локалізація (0,1 ≤ IoU < 0,5 або повторна детекція) > схожий клас > інший клас > фон.
    Детекції на складних (difficult) об'єктах не рахуються, як і в метриці VOC.
    Повертає (загальні лічильники, лічильники по класах).
    """
    similar = similar_labels(classes, groups)
    total = {t: 0 for t in TYPES}
    per_class = {}
    for c in range(1, len(classes) + 1):
        counts = {t: 0 for t in TYPES}
        entries = sorted(((d["scores"][j], i, j) for i, d in enumerate(detections) for j in np.flatnonzero(d["labels"] == c)),
                         key=lambda e: -e[0])
        npos = sum(int(((r.labels == c) & ~r.difficult).sum()) for r in records)
        used = [np.zeros(int((r.labels == c).sum()), dtype=bool) for r in records]
        budget, taken = int(round(top_factor * npos)), 0
        for _, i, j in entries:
            if taken >= budget:
                break
            r, box = records[i], detections[i]["boxes"][j]
            ious = _iou(box, r.boxes)
            same = np.flatnonzero(r.labels == c)
            kind = None
            if len(same):
                k = int(np.argmax(ious[same]))
                best = ious[same][k]
                if best >= iou_hit:
                    if r.difficult[same[k]]:
                        continue
                    if not used[i][k]:
                        used[i][k] = True
                        kind = "Правильна"
                    else:
                        kind = "Локалізація"
                elif best >= iou_near:
                    kind = "Локалізація"
            if kind is None:
                other = (r.labels != c) & (ious >= iou_near)
                if other.any():
                    kind = "Схожий клас" if set(r.labels[other].tolist()) & similar[c] else "Інший клас"
                else:
                    kind = "Фон"
            counts[kind] += 1
            taken += 1
        per_class[classes[c - 1]] = counts
        for t in TYPES:
            total[t] += counts[t]
    return total, per_class

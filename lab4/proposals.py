import os
from functools import lru_cache

import cv2
import numpy as np
from joblib import Parallel, delayed
from joblib.externals.loky import get_reusable_executor


def proposal_path(cache_dir, image_id):
    return os.path.join(cache_dir, image_id.replace("/", "_") + ".npy")


def load_proposals(cache_dir, record):
    return np.load(proposal_path(cache_dir, record.image_id))


def selective_search(img, max_boxes=2000):
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(img)
    ss.switchToSelectiveSearchFast()
    rects = ss.process()[:max_boxes].astype(np.float32)
    rects[:, 2:] += rects[:, :2]
    return rects


@lru_cache(maxsize=1)
def _edge_detector(model_path):
    return cv2.ximgproc.createStructuredEdgeDetection(model_path)


def edge_boxes(img, model_path, max_boxes=1000):
    detector = _edge_detector(model_path)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    edges = detector.detectEdges(rgb)
    orientation = detector.computeOrientation(edges)
    finder = cv2.ximgproc.createEdgeBoxes()
    finder.setMaxBoxes(max_boxes)
    found = finder.getBoundingBoxes(detector.edgesNms(edges, orientation), orientation)[0]
    if len(found) == 0:
        return np.zeros((0, 4), np.float32)
    rects = np.asarray(found, dtype=np.float32).reshape(-1, 4)
    rects[:, 2:] += rects[:, :2]
    return rects


def _propose_one(image_path, cache_path, edge_model, max_search, max_edge):
    if not os.path.exists(cache_path):
        cv2.setNumThreads(1)
        img = cv2.imread(image_path)
        boxes = np.concatenate([selective_search(img, max_search), edge_boxes(img, edge_model, max_edge)])
        np.save(cache_path, np.unique(boxes, axis=0))


def compute_proposals(records, cache_dir, edge_model, max_search=2000, max_edge=1000, n_jobs=-2):
    """Об'єднання Selective Search і EdgeBoxes: на цей спільний набір боксів спираються всі моделі ансамблю."""
    if not hasattr(cv2, "ximgproc"):
        raise RuntimeError("Для пропозицій потрібен пакет opencv-contrib-python замість opencv-python")
    os.makedirs(cache_dir, exist_ok=True)
    jobs = [(r.path, proposal_path(cache_dir, r.image_id)) for r in records]
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(_propose_one)(path, cache, edge_model, max_search, max_edge)
                                       for path, cache in jobs)
    get_reusable_executor().shutdown(wait=True)

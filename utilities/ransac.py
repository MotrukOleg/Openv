"""RANSAC (Fischler & Bolles, 1981) для оцінки геометричного перетворення за збігами.

Моделі:
  * affine     - 2x3, мінімальна вибірка 3 пари (6 ступенів свободи);
  * homography - 3x3, мінімальна вибірка 4 пари (8 ступенів свободи), нормалізований DLT.

Схема:
  1. випадкова мінімальна вибірка (вироджені та, за бажанням, з неузгодженою
     орієнтацією відкидаються) -> гіпотеза моделі;
  2. inliers - пари, у яких похибка перенесення ||dst - T(src)|| < threshold;
  3. найкраща гіпотеза - з найбільшою кількістю inliers;
  4. кількість ітерацій адаптивно зменшується: N = log(1 - p) / log(1 - w^s),
     де w - частка inliers найкращої гіпотези, s - розмір вибірки, p - довіра;
  5. фінальна модель уточнюється МНК по всіх inliers.
"""

import numpy as np

MIN_SAMPLES = {"affine": 3, "homography": 4}


# ---------------------------------------------------------------------------
# 1. Оцінка моделей за точками
# ---------------------------------------------------------------------------

def fit_affine(src, dst):
    """МНК-оцінка афінної матриці 2x3 (dst ~ A src + t) за N >= 3 парами."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    X = np.hstack([src, np.ones((len(src), 1))])
    sol, *_ = np.linalg.lstsq(X, dst, rcond=None)
    return sol.T


def _normalization(pts):
    c = pts.mean(axis=0)
    d = np.linalg.norm(pts - c, axis=1).mean()
    s = np.sqrt(2) / d if d > 1e-12 else 1.0
    return np.array([[s, 0, -s * c[0]],
                     [0, s, -s * c[1]],
                     [0, 0, 1]])


def fit_homography(src, dst):
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    T1, T2 = _normalization(src), _normalization(dst)
    s = to_homogeneous(src) @ T1.T
    d = to_homogeneous(dst) @ T2.T

    n = len(src)
    A = np.zeros((2 * n, 9))
    A[0::2, 0:3] = s
    A[0::2, 6:9] = -d[:, [0]] * s
    A[1::2, 3:6] = s
    A[1::2, 6:9] = -d[:, [1]] * s

    _, _, Vt = np.linalg.svd(A)
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(T2) @ Hn @ T1
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H


FITTERS = {"affine": fit_affine, "homography": fit_homography}

def to_homogeneous(pts):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return np.hstack([pts, np.ones((len(pts), 1))])


def project(points, T):
    T = np.asarray(T, dtype=np.float64)
    p = to_homogeneous(points) @ (T[:2] if T.shape == (2, 3) else T).T
    if T.shape == (2, 3):
        return p
    w = p[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return p[:, :2] / w


def transfer_errors(T, src, dst):
    return np.linalg.norm(project(src, T) - np.asarray(dst, dtype=np.float64).reshape(-1, 2), axis=1)


def model_error(T, T_true, shape, step=10):
    h, w = shape[:2]
    yy, xx = np.mgrid[0:h:step, 0:w:step]
    pts = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float64)
    e = np.linalg.norm(project(pts, T) - project(pts, T_true), axis=1)
    return e.mean(), e.max()

TRIPLES = np.array([[0, 1, 2], [1, 2, 3], [0, 2, 3], [0, 1, 3]])


def signed_areas(pts, triples):
    a, b, c = pts[triples[:, 0]], pts[triples[:, 1]], pts[triples[:, 2]]
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])


def valid_sample(src, dst, check_orientation=False, eps=1.0):
    tri = TRIPLES if len(src) == 4 else TRIPLES[:1]
    a1, a2 = signed_areas(src, tri), signed_areas(dst, tri)
    if (np.abs(a1) < eps).any() or (np.abs(a2) < eps).any():
        return False
    if check_orientation:
        flipped = int((a1 * a2 < 0).sum())
        return flipped in (0, len(tri))
    return True


def required_iterations(inlier_ratio, sample_size, confidence):
    good = inlier_ratio ** sample_size
    if good <= 0:
        return np.inf
    if good >= 1:
        return 0
    return np.log(1 - confidence) / np.log(1 - good)


def ransac(src, dst, model="homography", threshold=3.0, max_iters=2000,
           confidence=0.995, refine=True, check_orientation=False, max_attempts=1000, rng=None):
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    fit, s = FITTERS[model], MIN_SAMPLES[model]
    n = len(src)
    if n < s:
        return None, np.zeros(n, dtype=bool), 0

    rng = np.random.default_rng(rng)
    best_T, best_mask, best_count = None, np.zeros(n, dtype=bool), 0
    best_err = np.inf
    n_needed, it = max_iters, 0

    while it < min(n_needed, max_iters):
        for _ in range(max_attempts):
            idx = rng.choice(n, s, replace=False)
            if valid_sample(src[idx], dst[idx], check_orientation):
                break
        else:
            break
        it += 1

        T = fit(src[idx], dst[idx])
        err = transfer_errors(T, src, dst)
        mask = err < threshold
        count = int(mask.sum())
        total = err[mask].sum()
        if count > best_count or (count == best_count and total < best_err):
            best_T, best_mask, best_count, best_err = T, mask, count, total
            n_needed = required_iterations(count / n, s, confidence)

    if best_T is None:
        return None, best_mask, it

    if refine:
        for _ in range(5):
            T = fit(src[best_mask], dst[best_mask])
            mask = transfer_errors(T, src, dst) < threshold
            if mask.sum() < best_count:
                break
            best_T = T
            if np.array_equal(mask, best_mask):
                break
            best_mask, best_count = mask, int(mask.sum())

    return best_T, best_mask, it

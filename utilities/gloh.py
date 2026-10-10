"""GLOH (Gradient Location and Orientation Histogram), Mikolajczyk & Schmid, 2005.

Конвеєр:
  1. Масштабний простір Гаусса та різниці гаусіан (DoG) -> ключові точки.
  2. Домінантна орієнтація кожної точки (гістограма з 36 бінів).
  3. Дескриптор GLOH: лог-полярна сітка (3 кільця, 8 секторів у двох зовнішніх,
     центр не ділиться -> 17 просторових бінів) x 16 бінів орієнтації = 272 виміри.
  4. PCA: зменшення 272 -> 128 вимірів.
  5. Зіставлення дескрипторів (найближчий сусід + ratio-test Лоу).
"""
from dataclasses import dataclass

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from computerVision import gaussian_blur, image_gradients, apply_affine, resize


GLOH_RADII = (6, 11, 15)
GLOH_SECTORS = 8
GLOH_ORI_BINS = 16


@dataclass
class KeyPoint:
    x: float            # координати у вихідному зображенні
    y: float
    sigma: float        # масштаб у вихідному зображенні
    octave: int
    layer: float        # (дробовий) шар всередині октави
    xo: float           # координати в зображенні октави
    yo: float
    sigma_oct: float    # масштаб в пікселях октави
    response: float
    angle: float = 0.0  # домінантна орієнтація, радіани


# ---------------------------------------------------------------------------
# 1. Масштабний простір та детектор DoG
# ---------------------------------------------------------------------------

def to_unit_float(img):
    a = np.asarray(img, dtype=np.float64)
    return a / 255.0 if a.max() > 1.0 else a


def build_gaussian_pyramid(img, n_octaves=None, n_intervals=3, sigma0=1.6, assumed_blur=0.5):
    img = to_unit_float(img)
    if n_octaves is None:
        n_octaves = max(1, int(np.log2(min(img.shape))) - 3)

    k = 2.0 ** (1.0 / n_intervals)
    layer_sigmas = [sigma0 * k ** i for i in range(n_intervals + 3)]
    increments = [np.sqrt(layer_sigmas[i] ** 2 - layer_sigmas[i - 1] ** 2)
                  for i in range(1, n_intervals + 3)]

    base = gaussian_blur(img, np.sqrt(max(sigma0 ** 2 - assumed_blur ** 2, 0.01)))
    pyramid = []
    for _ in range(n_octaves):
        octave = [base]
        for inc in increments:
            octave.append(gaussian_blur(octave[-1], inc))
        pyramid.append(octave)
        base = octave[n_intervals][::2, ::2]

    return pyramid, layer_sigmas


def build_dog_pyramid(gaussian_pyramid):
    return [[octave[i + 1] - octave[i] for i in range(len(octave) - 1)]
            for octave in gaussian_pyramid]


def _localize_extremum(D, l, y, x, n_intervals, contrast_threshold, edge_threshold, border):
    L, H, W = D.shape
    for _ in range(5):
        c = D[l, y, x]
        dx = 0.5 * (D[l, y, x + 1] - D[l, y, x - 1])
        dy = 0.5 * (D[l, y + 1, x] - D[l, y - 1, x])
        ds = 0.5 * (D[l + 1, y, x] - D[l - 1, y, x])

        dxx = D[l, y, x + 1] - 2 * c + D[l, y, x - 1]
        dyy = D[l, y + 1, x] - 2 * c + D[l, y - 1, x]
        dss = D[l + 1, y, x] - 2 * c + D[l - 1, y, x]
        dxy = 0.25 * (D[l, y + 1, x + 1] - D[l, y + 1, x - 1] - D[l, y - 1, x + 1] + D[l, y - 1, x - 1])
        dxs = 0.25 * (D[l + 1, y, x + 1] - D[l + 1, y, x - 1] - D[l - 1, y, x + 1] + D[l - 1, y, x - 1])
        dys = 0.25 * (D[l + 1, y + 1, x] - D[l + 1, y - 1, x] - D[l - 1, y + 1, x] + D[l - 1, y - 1, x])

        g = np.array([dx, dy, ds])
        Hm = np.array([[dxx, dxy, dxs],
                       [dxy, dyy, dys],
                       [dxs, dys, dss]])
        try:
            offset = -np.linalg.solve(Hm, g)
        except np.linalg.LinAlgError:
            return None

        if np.all(np.abs(offset) < 0.5):
            break

        x += int(round(offset[0]))
        y += int(round(offset[1]))
        l += int(round(offset[2]))
        if l < 1 or l > L - 2 or y < border or y >= H - border or x < border or x >= W - border:
            return None
    else:
        return None

    value = c + 0.5 * g.dot(offset)
    if abs(value) * n_intervals < contrast_threshold:
        return None

    # Відкидання відгуків на ребрах: tr(H)^2 / det(H) < (r + 1)^2 / r
    tr = dxx + dyy
    det = dxx * dyy - dxy ** 2
    r = edge_threshold
    if det <= 0 or tr ** 2 * r >= (r + 1) ** 2 * det:
        return None

    return x + offset[0], y + offset[1], l + offset[2], value


def detect_dog_keypoints(img, n_intervals=3, sigma0=1.6, contrast_threshold=0.03,
                         edge_threshold=10.0, border=5, n_octaves=None, upsample=False):
    """upsample=True подвоює вхідне зображення перед побудовою пірамиди (як у SIFT):
    дає додаткову "октаву -1", тому дрібніші деталі теж породжують ключові точки.
    Координати x, y, sigma повертаються у системі ВИХІДНОГО (неподвоєного) зображення."""
    if upsample:
        img = np.asarray(img, dtype=np.float64)
        img = resize(img, None, fx=2, fy=2)
        img = np.clip(img, 0, 255).astype(np.uint8)
    coord_scale = 0.5 if upsample else 1.0

    gaussians, _ = build_gaussian_pyramid(img, n_octaves=n_octaves,
                                          n_intervals=n_intervals, sigma0=sigma0)
    dogs = build_dog_pyramid(gaussians)
    pre_threshold = 0.5 * contrast_threshold / n_intervals

    keypoints = []
    for o, dog in enumerate(dogs):
        D = np.stack(dog)
        L, H, W = D.shape
        if H <= 2 * border or W <= 2 * border:
            continue

        c = D[1:-1, 1:-1, 1:-1]
        is_max = np.ones(c.shape, dtype=bool)
        is_min = np.ones(c.shape, dtype=bool)
        for dl in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dl == dy == dx == 0:
                        continue
                    nb = D[1 + dl:L - 1 + dl, 1 + dy:H - 1 + dy, 1 + dx:W - 1 + dx]
                    is_max &= c > nb
                    is_min &= c < nb

        cand = (is_max | is_min) & (np.abs(c) > pre_threshold)
        ls, ys, xs = np.nonzero(cand)
        ls, ys, xs = ls + 1, ys + 1, xs + 1
        keep = (ys >= border) & (ys < H - border) & (xs >= border) & (xs < W - border)

        for l, y, x in zip(ls[keep], ys[keep], xs[keep]):
            res = _localize_extremum(D, int(l), int(y), int(x), n_intervals,
                                     contrast_threshold, edge_threshold, border)
            if res is None:
                continue
            xo, yo, lo, value = res
            sigma_oct = sigma0 * 2.0 ** (lo / n_intervals)
            keypoints.append(KeyPoint(x=xo * 2 ** o * coord_scale, y=yo * 2 ** o * coord_scale,
                                      sigma=sigma_oct * 2 ** o * coord_scale,
                                      octave=o, layer=lo, xo=xo, yo=yo,
                                      sigma_oct=sigma_oct, response=abs(value)))

    return keypoints, gaussians


# ---------------------------------------------------------------------------
# 2. Орієнтація ключових точок
# ---------------------------------------------------------------------------

class GradientCache:
    """Градієнти (модуль, напрям) для кожного шару пірамиди, рахуються один раз."""

    def __init__(self, gaussians):
        self.gaussians = gaussians
        self._cache = {}

    def get(self, octave, layer):
        idx = int(np.clip(round(layer), 0, len(self.gaussians[octave]) - 1))
        key = (octave, idx)
        if key not in self._cache:
            self._cache[key] = image_gradients(self.gaussians[octave][idx])
        return self._cache[key]


def _window(shape, xc, yc, radius):
    H, W = shape
    x0, y0 = int(round(xc)), int(round(yc))
    ys = np.arange(max(y0 - radius, 0), min(y0 + radius + 1, H))
    xs = np.arange(max(x0 - radius, 0), min(x0 + radius + 1, W))
    return np.meshgrid(xs, ys)


def orientation_histogram(mag, ori, xc, yc, sigma_oct, n_bins=36):
    sigma_w = 1.5 * sigma_oct
    X, Y = _window(mag.shape, xc, yc, int(round(3 * sigma_w)))
    dx, dy = X - xc, Y - yc
    w = np.exp(-(dx ** 2 + dy ** 2) / (2 * sigma_w ** 2)) * mag[Y, X]
    bins = (ori[Y, X] / (2 * np.pi) * n_bins).astype(int) % n_bins
    hist = np.bincount(bins.ravel(), weights=w.ravel(), minlength=n_bins)

    smooth = np.array([1, 4, 6, 4, 1], dtype=np.float64) / 16
    return sum(s * np.roll(hist, k) for s, k in zip(smooth, (-2, -1, 0, 1, 2)))


def assign_orientations(keypoints, grads, n_bins=36, peak_ratio=0.8):
    """Для кожного піку гістограми >= peak_ratio * max створюється окрема точка."""
    oriented = []
    for kp in keypoints:
        mag, ori = grads.get(kp.octave, kp.layer)
        hist = orientation_histogram(mag, ori, kp.xo, kp.yo, kp.sigma_oct, n_bins)
        left, right = np.roll(hist, 1), np.roll(hist, -1)
        peaks = np.nonzero((hist > left) & (hist > right) & (hist >= peak_ratio * hist.max()))[0]

        for i in peaks:
            l, c, r = hist[i - 1], hist[i], hist[(i + 1) % n_bins]
            off = 0.5 * (l - r) / (l - 2 * c + r) if (l - 2 * c + r) != 0 else 0.0
            angle = ((i + 0.5 + off) / n_bins * 2 * np.pi) % (2 * np.pi)
            oriented.append(KeyPoint(**{**kp.__dict__, "angle": angle}))
    return oriented


# ---------------------------------------------------------------------------
# 3. Дескриптор GLOH
# ---------------------------------------------------------------------------

def gloh_size(n_sectors=GLOH_SECTORS, n_rings=len(GLOH_RADII), n_ori_bins=GLOH_ORI_BINS):
    return (1 + (n_rings - 1) * n_sectors) * n_ori_bins


def gloh_location_bins(xr, yr, radii=GLOH_RADII, n_sectors=GLOH_SECTORS):
    """Номер лог-полярного просторового біна для точок (xr, yr) у нормованих
    координатах (зовнішній радіус = 1). Повертає -1 для точок поза сіткою."""
    rho = np.hypot(xr, yr)
    edges = np.asarray(radii, dtype=np.float64) / radii[-1]
    ring = np.searchsorted(edges, rho, side="right")
    sector = (np.arctan2(yr, xr) % (2 * np.pi) / (2 * np.pi) * n_sectors).astype(int) % n_sectors
    loc = np.where(ring == 0, 0, 1 + (ring - 1) * n_sectors + sector)
    return np.where(rho < 1.0, loc, -1)


def gloh_descriptor(mag, ori, xc, yc, radius, angle=0.0, radii=GLOH_RADII,
                    n_sectors=GLOH_SECTORS, n_ori_bins=GLOH_ORI_BINS, clip=0.2):
    """Дескриптор GLOH для однієї точки.

    mag, ori -- модуль та напрям градієнта; (xc, yc) -- центр; radius -- зовнішній
    радіус сітки в пікселях; angle -- орієнтація точки (для інваріантності до повороту).
    """
    n_rings = len(radii)
    n_loc = 1 + (n_rings - 1) * n_sectors
    X, Y = _window(mag.shape, xc, yc, int(np.ceil(radius)))
    dx, dy = (X - xc).ravel(), (Y - yc).ravel()

    # Поворот координат у систему точки та нормування на радіус
    ca, sa = np.cos(angle), np.sin(angle)
    xr = (ca * dx + sa * dy) / radius
    yr = (-sa * dx + ca * dy) / radius
    rho = np.hypot(xr, yr)
    inside = rho < 1.0

    xr, yr, rho = xr[inside], yr[inside], rho[inside]
    m = mag[Y, X].ravel()[inside]
    theta = (ori[Y, X].ravel()[inside] - angle) % (2 * np.pi)
    w = m * np.exp(-rho ** 2 / (2 * 0.5 ** 2))

    edges = np.asarray(radii, dtype=np.float64) / radii[-1]
    ring = np.searchsorted(edges, rho, side="right")

    # Лінійна інтерполяція між сусідніми бінами орієнтації
    ob = theta / (2 * np.pi) * n_ori_bins - 0.5
    o0 = np.floor(ob).astype(int)
    fo = ob - o0
    o0 %= n_ori_bins
    o1 = (o0 + 1) % n_ori_bins

    # Лінійна інтерполяція між сусідніми кутовими секторами
    phi = np.arctan2(yr, xr) % (2 * np.pi)
    sb = phi / (2 * np.pi) * n_sectors - 0.5
    s0 = np.floor(sb).astype(int)
    fs = sb - s0
    s0 %= n_sectors
    s1 = (s0 + 1) % n_sectors

    center = ring == 0
    outer = ~center
    loc0 = 1 + (ring - 1) * n_sectors + s0
    loc1 = 1 + (ring - 1) * n_sectors + s1

    idx = [o0[center], o1[center]]
    wts = [w[center] * (1 - fo[center]), w[center] * fo[center]]
    for loc, fl in ((loc0, 1 - fs), (loc1, fs)):
        for ob_, fob in ((o0, 1 - fo), (o1, fo)):
            idx.append(loc[outer] * n_ori_bins + ob_[outer])
            wts.append(w[outer] * fl[outer] * fob[outer])

    hist = np.bincount(np.concatenate(idx), weights=np.concatenate(wts),
                       minlength=n_loc * n_ori_bins)
    return normalize_descriptor(hist, clip)


def normalize_descriptor(v, clip=0.2):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    if n == 0:
        return v
    v = np.minimum(v / n, clip)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def compute_gloh(keypoints, grads, radius_factor=8.0, **kwargs):
    """Дескриптори GLOH для всіх точок. Радіус сітки = radius_factor * sigma."""
    desc = np.zeros((len(keypoints), gloh_size(kwargs.get("n_sectors", GLOH_SECTORS),
                                               len(kwargs.get("radii", GLOH_RADII)),
                                               kwargs.get("n_ori_bins", GLOH_ORI_BINS))))
    for i, kp in enumerate(keypoints):
        mag, ori = grads.get(kp.octave, kp.layer)
        desc[i] = gloh_descriptor(mag, ori, kp.xo, kp.yo, radius_factor * kp.sigma_oct,
                                  kp.angle, **kwargs)
    return desc


def gloh_detect_and_compute(img, pca=None, max_keypoints=None, radius_factor=8.0,
                            contrast_threshold=0.03, edge_threshold=10.0, n_intervals=3,
                            sigma0=1.6, rotation_invariant=True, upsample=False):
    """Повний конвеєр: детекція DoG -> орієнтації -> GLOH (-> PCA, якщо задано)."""
    keypoints, gaussians = detect_dog_keypoints(img, n_intervals=n_intervals, sigma0=sigma0,
                                                contrast_threshold=contrast_threshold,
                                                edge_threshold=edge_threshold, upsample=upsample)
    if max_keypoints is not None and len(keypoints) > max_keypoints:
        keypoints = sorted(keypoints, key=lambda k: -k.response)[:max_keypoints]

    grads = GradientCache(gaussians)
    if rotation_invariant:
        keypoints = assign_orientations(keypoints, grads)

    desc = compute_gloh(keypoints, grads, radius_factor=radius_factor)
    if pca is not None:
        desc = pca_transform(desc, pca)
    return keypoints, desc


# ---------------------------------------------------------------------------
# 4. PCA (272 -> 128)
# ---------------------------------------------------------------------------

def fit_pca(descriptors, n_components=128):
    X = np.asarray(descriptors, dtype=np.float64)
    mean = X.mean(axis=0)
    cov = np.cov(X - mean, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    return {
        "mean": mean,
        "components": eigvecs[:, :n_components].T,
        "eigenvalues": eigvals,
        "explained_ratio": eigvals / eigvals.sum(),
    }


def pca_transform(descriptors, pca, normalize=True):
    Y = (np.asarray(descriptors, dtype=np.float64) - pca["mean"]) @ pca["components"].T
    if normalize:
        n = np.linalg.norm(Y, axis=1, keepdims=True)
        Y = Y / np.where(n > 0, n, 1)
    return Y


# ---------------------------------------------------------------------------
# 5. Зіставлення та оцінка
# ---------------------------------------------------------------------------

def pairwise_distances(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T
    return np.sqrt(np.maximum(d2, 0))


def match_descriptors(d1, d2, ratio=0.8, cross_check=True):
    """Повертає масив пар (i, j) та відстаней. Ratio-test Лоу + перехресна перевірка."""
    if len(d1) == 0 or len(d2) < 2:
        return np.zeros((0, 2), dtype=int), np.zeros(0)

    D = pairwise_distances(d1, d2)
    nn = np.argsort(D, axis=1)[:, :2]
    rows = np.arange(len(d1))
    best, second = D[rows, nn[:, 0]], D[rows, nn[:, 1]]

    keep = best < ratio * second
    if cross_check:
        keep &= np.argmin(D, axis=0)[nn[:, 0]] == rows

    pairs = np.stack([rows[keep], nn[keep, 0]], axis=1)
    return pairs, best[keep]


def keypoints_xy(keypoints):
    """Координати точок; підтримує як KeyPoint з цього модуля, так і cv2.KeyPoint."""
    return np.array([k.pt if hasattr(k, "pt") else (k.x, k.y) for k in keypoints],
                    dtype=np.float64).reshape(-1, 2)


def match_correctness(kp1, kp2, pairs, M, tol=3.0):
    """Відмічає правильні збіги за відомим афінним перетворенням M (2x3)."""
    if len(pairs) == 0:
        return np.zeros(0, dtype=bool)
    p1 = apply_affine(keypoints_xy(kp1)[pairs[:, 0]], M)
    p2 = keypoints_xy(kp2)[pairs[:, 1]]
    return np.linalg.norm(p1 - p2, axis=1) < tol


# ---------------------------------------------------------------------------
# 6. Візуалізація
# ---------------------------------------------------------------------------

def draw_keypoints(ax, img, keypoints, color="lime", radius_factor=1.0, max_points=None):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    kps = keypoints if max_points is None else sorted(keypoints, key=lambda k: -k.response)[:max_points]
    for k in kps:
        r = radius_factor * k.sigma
        ax.add_patch(Circle((k.x, k.y), r, fill=False, color=color, linewidth=0.7))
        ax.plot([k.x, k.x + r * np.cos(k.angle)], [k.y, k.y + r * np.sin(k.angle)],
                color=color, linewidth=0.7)
    ax.axis("off")


def draw_gloh_grid(ax, kp, radius_factor=8.0, radii=GLOH_RADII, n_sectors=GLOH_SECTORS,
                   color="yellow"):
    R = radius_factor * kp.sigma
    edges = np.asarray(radii, dtype=np.float64) / radii[-1] * R
    for r in edges:
        ax.add_patch(Circle((kp.x, kp.y), r, fill=False, color=color, linewidth=1.2))
    for s in range(n_sectors):
        a = kp.angle + s * 2 * np.pi / n_sectors
        ax.plot([kp.x + edges[0] * np.cos(a), kp.x + R * np.cos(a)],
                [kp.y + edges[0] * np.sin(a), kp.y + R * np.sin(a)], color=color, linewidth=1.0)
    ax.annotate("", xy=(kp.x + R * np.cos(kp.angle), kp.y + R * np.sin(kp.angle)),
                xytext=(kp.x, kp.y), arrowprops=dict(arrowstyle="->", color="red", lw=1.5))


def plot_gloh_descriptor(ax, desc, n_ori_bins=GLOH_ORI_BINS):
    H = np.asarray(desc).reshape(-1, n_ori_bins)
    im = ax.imshow(H, aspect="auto", cmap="viridis")
    ax.set_xlabel("бін орієнтації градієнта")
    ax.set_ylabel("просторовий бін (0 - центр)")
    plt.colorbar(im, ax=ax, fraction=0.046)


def draw_matches(img1, img2, kp1, kp2, pairs, correct=None, max_lines=None, figsize=(14, 7), title=None):
    h1, w1 = img1.shape
    h2, w2 = img2.shape
    canvas = np.zeros((max(h1, h2), w1 + w2), dtype=np.float64)
    canvas[:h1, :w1] = img1
    canvas[:h2, w1:] = img2

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=255)

    xy1, xy2 = keypoints_xy(kp1), keypoints_xy(kp2)
    idx = np.arange(len(pairs))
    if max_lines is not None and len(idx) > max_lines:
        idx = np.random.default_rng(0).choice(idx, max_lines, replace=False)
    for n in idx:
        i, j = pairs[n]
        ok = True if correct is None else correct[n]
        xs = [xy1[i, 0], xy2[j, 0] + w1]
        ys = [xy1[i, 1], xy2[j, 1]]
        ax.plot(xs, ys, color="lime" if ok else "red", linewidth=0.8)
        ax.plot(xs, ys, "o", color="yellow", markersize=2)
    if title:
        ax.set_title(title)
    ax.axis("off")
    plt.tight_layout()
    plt.show()

import numpy as np
import cv2


def dilation(image, kernel):
    image = np.asarray(image, dtype=np.uint8)
    kernel = np.asarray(kernel, dtype=np.uint8)

    h, w = image.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2

    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode="constant", constant_values=0)
    out = np.zeros((h, w), dtype=np.uint8)
    mask = kernel == 1

    for i in range(h):
        for j in range(w):
            region = padded[i:i+kh, j:j+kw]
            if np.any(region[mask] == 1):
                out[i, j] = 1
    return out

def erosion(image, kernel):
    image = np.asarray(image, dtype=np.uint8)
    kernel = np.asarray(kernel, dtype=np.uint8)

    h, w = image.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2

    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode="constant", constant_values=0)
    out = np.zeros((h, w), dtype=np.uint8)
    mask = kernel == 1

    for i in range(h):
        for j in range(w):
            region = padded[i:i+kh, j:j+kw]
            if np.all(region[mask] == 1):
                out[i, j] = 1
    return out

def opening(image, kernel):
    return dilation(erosion(image, kernel), kernel)

def closing(image, kernel):
    return erosion(dilation(image, kernel), kernel)

def gradient(image, kernel):
    dilated = dilation(image, kernel)
    eroded = erosion(image, kernel)
    return dilated - eroded

def tophat(image, kernel):
    return image - opening(image, kernel)

def blackhat(image, kernel):
    return closing(image, kernel) - image

def noise_salt_pepper(image, amount=0.01, low_value=0, high_value=255):
    image = np.asarray(image, dtype=np.uint8)
    h, w = image.shape
    out = np.copy(image)

    salt_coords = np.random.randint(low=0, high=h * w, size=int(amount * h * w))
    out[np.unravel_index(salt_coords, (h, w))] = 1

    pepper_coords = np.random.randint(low=0, high=h * w, size=int(amount * h * w))
    out[np.unravel_index(pepper_coords, (h, w))] = 0

    return out

def load_gray(path, scale=1):

    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)

    if scale > 1:
        h, w = gray.shape
        h, w = h - h % scale, w - w % scale
        gray = gray[:h, :w].reshape(h // scale, scale, w // scale, scale).mean(axis=(1, 3))

    return np.clip(gray, 0, 255).astype(np.uint8)


def to_uint8(a):
    return np.clip(a, 0, 255).astype(np.uint8)


def convolve(img, kernel):
    a = np.asarray(img, dtype=np.float64)
    k = np.asarray(kernel, dtype=np.float64)
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2

    p = np.pad(a, ((ph, ph), (pw, pw)), mode="reflect")
    out = np.zeros_like(a)
    h, w = a.shape

    for i in range(kh):
        for j in range(kw):
            if k[i, j] != 0:
                out += k[i, j] * p[i:i + h, j:j + w]

    return out


def gaussian_kernel_1d(sigma, size=None):
    if size is None:
        size = int(np.ceil(6 * sigma)) | 1
    if size % 2 == 0:
        size += 1
    ax = np.arange(size, dtype=np.float64) - size // 2
    k = np.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


def gaussian_blur(img, sigma, size=None):
    k = gaussian_kernel_1d(sigma, size)
    tmp = convolve(img, k.reshape(1, -1))
    return convolve(tmp, k.reshape(-1, 1))


def image_gradients(img):
    a = np.asarray(img, dtype=np.float64)
    gx = np.zeros_like(a)
    gy = np.zeros_like(a)
    gx[:, 1:-1] = a[:, 2:] - a[:, :-2]
    gy[1:-1, :] = a[2:, :] - a[:-2, :]

    magnitude = np.hypot(gx, gy)
    orientation = np.arctan2(gy, gx) % (2 * np.pi)
    return magnitude, orientation


def bilinear_sample(img, x, y, fill=0.0):
    a = np.asarray(img, dtype=np.float64)
    h, w = a.shape

    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    inside = (x0 >= 0) & (y0 >= 0) & (x0 < w - 1) & (y0 < h - 1)

    x0c = np.clip(x0, 0, w - 2)
    y0c = np.clip(y0, 0, h - 2)
    out = (a[y0c, x0c] * (1 - fx) * (1 - fy)
           + a[y0c, x0c + 1] * fx * (1 - fy)
           + a[y0c + 1, x0c] * (1 - fx) * fy
           + a[y0c + 1, x0c + 1] * fx * fy)

    return np.where(inside, out, fill)


def rotation_scale_matrix(shape, angle_deg, scale=1.0):
    """Афінна матриця 2x3 (повертання навколо центру + масштаб) і розмір
    вихідного зображення, в яке повністю вміщується перетворене зображення."""
    h, w = shape
    a = np.deg2rad(angle_deg)
    R = scale * np.array([[np.cos(a), -np.sin(a)],
                          [np.sin(a),  np.cos(a)]])

    corners = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], dtype=np.float64)
    moved = corners @ R.T
    lo, hi = moved.min(axis=0), moved.max(axis=0)

    M = np.hstack([R, -lo.reshape(2, 1)])
    out_shape = (int(np.ceil(hi[1] - lo[1])) + 1, int(np.ceil(hi[0] - lo[0])) + 1)
    return M, out_shape


def affine_warp(img, M, out_shape, fill=0.0):
    M = np.asarray(M, dtype=np.float64)
    A, t = M[:, :2], M[:, 2]
    A_inv = np.linalg.inv(A)

    h, w = out_shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    pts = np.stack([xx.ravel() - t[0], yy.ravel() - t[1]])
    src = A_inv @ pts

    out = bilinear_sample(img, src[0], src[1], fill=fill)
    return out.reshape(h, w)


def apply_affine(points, M):
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    M = np.asarray(M, dtype=np.float64)
    return pts @ M[:, :2].T + M[:, 2]


# ---------------------------------------------------------------------------
# Функції з lab1
# ---------------------------------------------------------------------------

def onedfiltration(img, K, L):
    img = np.asarray(img, dtype=np.float64)
    img = K * img + L

    return np.clip(img, 0, 255).astype(np.uint8)


def convolve2d(img, kernel, pad=True):
    img = np.asarray(img, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)

    k_h, k_w = kernel.shape
    pad_h, pad_w = k_h // 2, k_w // 2

    if pad:
        img = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode='reflect')

    h, w = img.shape
    out_h = h - k_h + 1
    out_w = w - k_w + 1

    res = np.zeros((out_h, out_w), dtype=np.float64)

    for i in range(out_h):
        for j in range(out_w):
            res[i, j] = np.sum(img[i:i + k_h, j:j + k_w] * kernel)

    return np.clip(res, 0, 255).astype(np.uint8)


def normalize(a):
    a = np.asarray(a, dtype=np.float64)
    a = a - a.min()
    m = a.max()
    return (a / m * 255.0).astype(np.uint8) if m > 0 else a.astype(np.uint8)


def histogram(img):
    return np.bincount(np.asarray(img, dtype=np.uint8).ravel(), minlength=256)


def show(images, titles, cols=None, figsize_unit=4.0, vmin_val=0, vmax_val=255):
    import matplotlib.pyplot as plt

    n = len(images)
    cols = cols or n
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(figsize_unit * cols, figsize_unit * 1.35 * rows))
    axes = np.atleast_1d(np.asarray(axes)).ravel()

    for ax, im, t in zip(axes, images, titles):
        ax.imshow(im, cmap="gray", vmin=vmin_val, vmax=vmax_val)
        ax.set_title(t, fontsize=10)
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def show_with_hist(images, titles):
    import matplotlib.pyplot as plt

    n = len(images)
    fig, axes = plt.subplots(2, n, figsize=(4.0 * n, 7.0))
    axes = np.asarray(axes).reshape(2, n)

    for j, (im, t) in enumerate(zip(images, titles)):
        axes[0, j].imshow(im, cmap="gray", vmin=0, vmax=255)
        axes[0, j].set_title(t, fontsize=10)
        axes[0, j].axis("off")

        h = histogram(im)
        axes[1, j].bar(np.arange(256), h, width=1.0, color="steelblue")
        axes[1, j].set_xlim(0, 255)
        inner = h[1:255].max()
        if inner > 0:
            axes[1, j].set_ylim(0, inner * 1.1)
        axes[1, j].set_xlabel("Яскравість")
        axes[1, j].set_ylabel("Кількість пікселів")

    plt.tight_layout()
    plt.show()


STRONG = 255
WEAK = 75


def gaussian_kernel(size, sigma):
    if size % 2 == 0:
        size += 1
    ax = np.arange(-(size // 2), size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    kernel /= kernel.sum()
    return kernel


def gaussian_blur_2d(image, sigma=1.4, size=None):
    if size is None:
        size = int(6 * sigma + 1)
        if size % 2 == 0:
            size += 1
    kernel = gaussian_kernel(size, sigma)
    return convolve(image, kernel)


def sobel_filters(image):
    Kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float64)

    Ky = np.array([[-1, -2, -1],
                   [ 0,  0,  0],
                   [ 1,  2,  1]], dtype=np.float64)

    Ix = convolve(image, Kx)
    Iy = convolve(image, Ky)

    magnitude = np.hypot(Ix, Iy)
    magnitude = magnitude / magnitude.max() * 255.0

    direction = np.arctan2(Iy, Ix)

    return magnitude, direction


def non_max_suppression(magnitude, direction):
    H, W = magnitude.shape
    out = np.zeros((H, W), dtype=np.float64)

    angle = np.degrees(direction) % 180.0

    for i in range(1, H - 1):
        for j in range(1, W - 1):
            a = angle[i, j]

            if (0 <= a < 22.5) or (157.5 <= a <= 180):
                n1, n2 = magnitude[i, j - 1], magnitude[i, j + 1]
            elif 22.5 <= a < 67.5:
                n1, n2 = magnitude[i - 1, j - 1], magnitude[i + 1, j + 1]
            elif 67.5 <= a < 112.5:
                n1, n2 = magnitude[i - 1, j], magnitude[i + 1, j]
            else:
                n1, n2 = magnitude[i - 1, j + 1], magnitude[i + 1, j - 1]

            if magnitude[i, j] >= n1 and magnitude[i, j] >= n2:
                out[i, j] = magnitude[i, j]
            else:
                out[i, j] = 0.0

    return out


def double_threshold(img, low_ratio=0.05, high_ratio=0.15):
    high_thresh = img.max() * high_ratio
    low_thresh = img.max() * low_ratio

    out = np.zeros_like(img, dtype=np.uint8)

    strong_i, strong_j = np.where(img >= high_thresh)
    weak_i, weak_j = np.where((img >= low_thresh) & (img < high_thresh))

    out[strong_i, strong_j] = STRONG
    out[weak_i, weak_j] = WEAK

    return out


def hysteresis(img):
    H, W = img.shape
    out = img.copy()

    visited = np.zeros((H, W), dtype=bool)
    visited[out == STRONG] = True

    stack = list(zip(*np.where(out == STRONG)))
    while stack:
        i, j = stack.pop()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                ni, nj = i + di, j + dj
                if 0 <= ni < H and 0 <= nj < W and not visited[ni, nj]:
                    if out[ni, nj] == WEAK:
                        out[ni, nj] = STRONG
                        visited[ni, nj] = True
                        stack.append((ni, nj))

    out[out == WEAK] = 0

    return out


def canny_edge_detection(image, sigma=1.4, low_ratio=0.05, high_ratio=0.15):

    blurred = gaussian_blur_2d(image, sigma=sigma)
    magnitude, direction = sobel_filters(blurred)
    suppressed = non_max_suppression(magnitude, direction)
    thresholded = double_threshold(suppressed, low_ratio, high_ratio)
    edges = hysteresis(thresholded)

    return {
        "gray": image,
        "blurred": blurred,
        "magnitude": magnitude,
        "suppressed": suppressed,
        "thresholded": thresholded,
        "edges": edges,
    }


# --- Медіанний фільтр і шум ---

def median_filter(img, size=3):
    img = np.asarray(img)

    if size % 2 == 0:
        size += 1
    pad = size // 2

    padded = np.pad(img, ((pad, pad), (pad, pad)), mode='reflect')
    h, w = img.shape

    windows = np.empty((size * size, h, w), dtype=img.dtype)
    for i in range(size):
        for j in range(size):
            windows[i * size + j] = padded[i:i + h, j:j + w]

    res = np.median(windows, axis=0)

    return np.clip(res, 0, 255).astype(np.uint8)


def salt_and_pepper(img, amount=0.05):
    out = np.asarray(img).copy()
    noise = np.random.rand(*out.shape)

    out[noise < amount / 2] = 0
    out[noise > 1 - amount / 2] = 255

    return out

def box_filter(img, size=3):
    if size % 2 == 0:
        size += 1
    r = size // 2

    a = np.asarray(img, dtype=np.float64)
    h, w = a.shape

    p = np.pad(a, ((r, r), (r, r)), mode="reflect")
    ii = np.pad(p.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))

    s = (ii[size:size + h, size:size + w]
         - ii[0:h, size:size + w]
         - ii[size:size + h, 0:w]
         + ii[0:h, 0:w])

    return to_uint8(s / (size * size))


def box_kernel(size):
    return np.ones((size, size), dtype=np.float64) / (size * size)


def gaussian_blur_sep(img, sigma=1.0, size=None):
    if size is None:
        size = int(6 * sigma + 1) | 1
    k = gaussian_kernel_1d(sigma, size)

    tmp = convolve(img, k.reshape(1, -1))
    out = convolve(tmp, k.reshape(-1, 1))
    return to_uint8(out)


def hist_shift(img, delta):
    return to_uint8(np.asarray(img, dtype=np.float64) + delta)


def hist_contrast(img, alpha, pivot=128.0):
    return to_uint8((np.asarray(img, dtype=np.float64) - pivot) * alpha + pivot)


def contrast_stretch(img, low_pct=2.0, high_pct=98.0):
    a = np.asarray(img, dtype=np.float64)
    lo, hi = np.percentile(a, [low_pct, high_pct])
    if hi <= lo:
        return to_uint8(a)
    return to_uint8((a - lo) * 255.0 / (hi - lo))


def gamma_correction(img, gamma):
    lut = to_uint8(255.0 * (np.arange(256, dtype=np.float64) / 255.0) ** gamma)
    return lut[np.asarray(img, dtype=np.uint8)]


def show_gamma_curves(gammas):
    import matplotlib.pyplot as plt

    x = np.arange(256)
    plt.figure(figsize=(5, 4))
    for g in gammas:
        plt.plot(x, 255.0 * (x / 255.0) ** g, label=f"gamma={g}")
    plt.plot(x, x, "k--", linewidth=0.8, label="без змін")
    plt.xlabel("Вхідна яскравість")
    plt.ylabel("Вихідна яскравість")
    plt.legend(fontsize=8)
    plt.title("Криві гамма-корекції")
    plt.tight_layout()
    plt.show()

ROBERTS_X = np.array([[1, 0],
                      [0, -1]], dtype=np.float64)
ROBERTS_Y = np.array([[0, 1],
                      [-1, 0]], dtype=np.float64)

SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = np.array([[-1, -2, -1],
                    [ 0,  0,  0],
                    [ 1,  2,  1]], dtype=np.float64)

PREWITT_X = np.array([[-1, 0, 1],
                      [-1, 0, 1],
                      [-1, 0, 1]], dtype=np.float64)
PREWITT_Y = np.array([[-1, -1, -1],
                      [ 0,  0,  0],
                      [ 1,  1,  1]], dtype=np.float64)

KIRSCH_BASE = np.array([[ 5,  5,  5],
                        [-3,  0, -3],
                        [-3, -3, -3]], dtype=np.float64)

LAPLACIAN_4 = np.array([[ 0,  1,  0],
                        [ 1, -4,  1],
                        [ 0,  1,  0]], dtype=np.float64)
LAPLACIAN_8 = np.array([[ 1,  1,  1],
                        [ 1, -8,  1],
                        [ 1,  1,  1]], dtype=np.float64)


def gradient_edges(img, kx, ky):
    gx = convolve(img, kx)
    gy = convolve(img, ky)
    magnitude = np.hypot(gx, gy)
    direction = np.arctan2(gy, gx)
    return normalize(magnitude), gx, gy, direction


def threshold(img, ratio=0.2):
    a = np.asarray(img, dtype=np.float64)
    return np.where(a >= a.max() * ratio, 255, 0).astype(np.uint8)


def kirsch_masks():
    ring_idx = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    ring = [KIRSCH_BASE[i, j] for i, j in ring_idx]

    masks = []
    for shift in range(8):
        m = np.zeros((3, 3), dtype=np.float64)
        for pos, (i, j) in enumerate(ring_idx):
            m[i, j] = ring[(pos - shift) % 8]
        masks.append(m)
    return masks


def kirsch_edges(img):
    masks = kirsch_masks()
    responses = np.stack([np.abs(convolve(img, m)) for m in masks])
    magnitude = responses.max(axis=0)
    direction = responses.argmax(axis=0)
    return normalize(magnitude), direction, responses


def laplacian_edges(img, kernel=LAPLACIAN_4, sigma=None):
    src = gaussian_blur_sep(img, sigma) if sigma else img
    return convolve(src, kernel)


def zero_crossing(resp, ratio=0.15):
    r = np.asarray(resp, dtype=np.float64)
    t = np.abs(r).max() * ratio

    out = np.zeros(r.shape, dtype=np.uint8)
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = np.roll(np.roll(r, di, axis=0), dj, axis=1)
        b = np.roll(np.roll(r, -di, axis=0), -dj, axis=1)
        out[(a * b < 0) & (np.abs(a - b) > t)] = 255
    return out

def resize(img, dsize=None, fx=None, fy=None):
    h, w = img.shape[:2]

    if dsize is not None:
        new_w, new_h = dsize
        sx, sy = w / new_w, h / new_h
    else:
        if fx is None or fy is None:
            raise ValueError("pass dsize or both fx and fy")
        new_w = int(round(w * fx))
        new_h = int(round(h * fy))
        sx, sy = 1.0 / fx, 1.0 / fy

    return resize_bilinear(img, new_w, new_h, sx, sy)

def resize_bilinear(img, new_w, new_h,sx = None,sy = None):
    h, w = img.shape[:2]
    img = img.astype(np.float32)

    x = (np.arange(new_w) + 0.5) * (w / new_w if sx is None else sx) - 0.5
    y = (np.arange(new_h) + 0.5) * (h / new_h if sy is None else sy) - 0.5
    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)

    x0 = np.floor(x).astype(int); x1 = np.minimum(x0 + 1, w - 1)
    y0 = np.floor(y).astype(int); y1 = np.minimum(y0 + 1, h - 1)
    wx = (x - x0)[None, :]
    wy = (y - y0)[:, None]
    if img.ndim == 3:
        wx, wy = wx[..., None], wy[..., None]

    top    = img[y0][:, x0] * (1 - wx) + img[y0][:, x1] * wx
    bottom = img[y1][:, x0] * (1 - wx) + img[y1][:, x1] * wx
    out = top * (1 - wy) + bottom * wy
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


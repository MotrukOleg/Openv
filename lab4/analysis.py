
import json
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from deepid_net import DeepIDNet
from detection_data import VOC_CLASSES, crop_to_tensor, load_records, warp_crop

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "cloud", "store")
CKPT = os.path.join(RESULTS, "checkpoints")
OUT = os.path.join(RESULTS, "report", "extra")
VOC = os.path.join(HERE, "data", "VOCdevkit", "VOC2007")

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#52514e", "#8a8984", "#e4e3df"
DEFORMABLE = ("bird", "cat", "cow", "dog", "horse", "sheep", "person")
RIGID = tuple(c for c in VOC_CLASSES if c not in DEFORMABLE)
device = "cuda" if torch.cuda.is_available() else "cpu"


def clean_axes(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK, length=0)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=1)
        ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_md(name, text):
    with open(os.path.join(OUT, name + ".md"), "w", encoding="utf-8") as f:
        f.write(text.strip() + "\n")


def load_model(name, **cfg):
    model = DeepIDNet(len(VOC_CLASSES), pretrained=False, **cfg)
    ckpt = torch.load(os.path.join(CKPT, name + ".pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


# 1. Деформовні проти жорстких класів ---------------------------------------------------------------------------

def permutation_p(a, b, n=20000, seed=0):
    """Двобічний перестановочний тест для різниці середніх: не потребує нормальності, підходить для 7 проти 13 класів."""
    rng = np.random.default_rng(seed)
    pooled, k = np.concatenate([a, b]), len(a)
    observed = abs(a.mean() - b.mean())
    hits = sum(abs(p[:k].mean() - p[k:].mean()) >= observed for p in (rng.permutation(pooled) for _ in range(n)))
    return (hits + 1) / (n + 1)


def deformable_vs_rigid():
    ap = pd.read_csv(os.path.join(RESULTS, "report", "ap_per_class.csv"), index_col=0, encoding="utf-8-sig")
    ap = ap.loc[list(VOC_CLASSES)] * 100
    comparisons = {
        "AlexNet: гілка частин (P = 0 − без)": ap["Def-pooling, P = 0"] - ap["Без def-pooling"],
        "AlexNet: навчувані штрафи (def − P = 0)": ap["Def-pooling"] - ap["Def-pooling, P = 0"],
        "AlexNet: разом (def − без)": ap["Def-pooling"] - ap["Без def-pooling"],
        "GoogLeNet: def-pooling (def − без)": ap["GoogLeNet + def-pooling"] - ap["GoogLeNet"],
    }
    rows = []
    for label, delta in comparisons.items():
        d, r = delta[list(DEFORMABLE)].values, delta[list(RIGID)].values
        rows.append({"Порівняння": label, "Деформовні, Δ AP": d.mean(), "Жорсткі, Δ AP": r.mean(),
                     "Різниця": d.mean() - r.mean(), "p (перестановки)": permutation_p(d, r)})
    table = pd.DataFrame(rows).set_index("Порівняння")
    lines = ["| Порівняння | Деформовні, Δ AP | Жорсткі, Δ AP | Різниця | p |", "|---|---|---|---|---|"]
    lines += [f"| {i} | {row.iloc[0]:+.1f} | {row.iloc[1]:+.1f} | {row.iloc[2]:+.1f} | {row.iloc[3]:.2f} |"
              for i, row in table.iterrows()]
    write_md("deformable_vs_rigid", "Δ AP у пунктах, середнє по класах групи. Деформовні: " + ", ".join(DEFORMABLE)
             + ". Жорсткі: решта 13 класів. p — двобічний перестановочний тест різниці середніх.\n\n" + "\n".join(lines))

    panels = [("AlexNet: разом (def − без)", "AlexNet: def-pooling проти без нього"),
              ("GoogLeNet: def-pooling (def − без)", "GoogLeNet: def-pooling проти без нього")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.2), sharey=False)
    for ax, (key, title) in zip(axes, panels):
        delta = comparisons[key]
        order = list(delta[list(DEFORMABLE)].sort_values().index) + list(delta[list(RIGID)].sort_values().index)
        y = np.arange(len(order))[::-1]
        colors = [ORANGE if c in DEFORMABLE else BLUE for c in order]
        ax.barh(y, delta[order].values, color=colors, height=0.68)
        for group, color in ((DEFORMABLE, ORANGE), (RIGID, BLUE)):
            ax.axvline(delta[list(group)].mean(), color=color, linewidth=2, linestyle="--")
        ax.axvline(0, color=INK, linewidth=1)
        ax.set_yticks(y, order)
        ax.set_xlabel("Δ AP, пункти (пунктир — середнє групи)")
        row = table.loc[key]
        ax.set_title(f"{title}\nсереднє: деформовні {row.iloc[0]:+.1f}, жорсткі {row.iloc[1]:+.1f}, p = {row.iloc[3]:.2f}",
                     color=INK, fontsize=10.5)
        clean_axes(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    fig.legend(handles, ["деформовні класи (тварини, людина)", "жорсткі класи (транспорт, меблі, предмети)"],
               frameon=False, ncols=2, loc="lower center", bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "deformable_vs_rigid")
    return table


# 2. Що бачать частини --------------------------------------------------------------------------------------------

def gt_crops(records, classes, min_side=120, limit=400):
    items = []
    for r in records:
        for box, label, hard in zip(r.boxes, r.labels, r.difficult):
            name = VOC_CLASSES[label - 1]
            if hard or name not in classes or min(box[2] - box[0], box[3] - box[1]) < min_side:
                continue
            items.append((r, box, name))
            if len(items) >= limit:
                return items
    return items


@torch.no_grad()
def part_maps(model, crop):
    f = model.backbone.features(crop[None].to(device))
    m = model.part_conv(f)
    best, arg = model.def_pool(m, return_arg=True)
    return m[0].cpu().numpy(), best[0].cpu().numpy(), arg[0].cpu().numpy()


def part_responses(model, records):
    items = gt_crops(records, DEFORMABLE)
    crops = [warp_crop(cv2.imread(r.path), box) for r, box, _ in items]
    tensors = torch.stack([crop_to_tensor(c) for c in crops])
    probs = []
    with torch.no_grad():
        for i in range(0, len(tensors), 64):
            logits, _ = model(tensors[i:i + 64].to(device))
            probs.append(model.class_probs(logits).cpu())
    probs = torch.cat(probs).numpy()
    conf = np.array([probs[i, VOC_CLASSES.index(name) + 1] for i, (_, _, name) in enumerate(items)])

    chosen, seen = [], set()
    for i in np.argsort(-conf):  # по одному найвпевненішому прикладу на клас
        if items[i][2] not in seen:
            chosen.append(i)
            seen.add(items[i][2])
        if len(chosen) == 4:
            break

    stride, R = model.def_pool.stride, model.def_pool.R
    fig, axes = plt.subplots(len(chosen), 3, figsize=(10, 3.4 * len(chosen)))
    for row, i in zip(axes, chosen):
        m, best, arg = part_maps(model, tensors[i])
        cell = crops[i].shape[0] / m.shape[1]
        row[0].imshow(crops[i][:, :, ::-1])
        row[0].set_title(f"{items[i][2]}, p = {conf[i]:.2f}", color=INK, fontsize=10)
        for ax, k in zip(row[1:], np.argsort(-m.reshape(len(m), -1).max(axis=1))[:2]):
            heat = cv2.resize(m[k] / (m[k].max() or 1), crops[i].shape[:2][::-1], interpolation=cv2.INTER_CUBIC)
            ax.imshow(crops[i][:, :, ::-1])
            ax.imshow(heat.clip(0, 1), cmap="magma", alpha=0.55, vmin=0, vmax=1)
            active = best[k] > 0.5 * best[k].max()
            ys, xs = np.nonzero(active)
            for y, x in zip(ys, xs):
                dy, dx = arg[k, y, x]
                y0, x0 = (stride * y + 0.5) * cell, (stride * x + 0.5) * cell
                if dy == 0 and dx == 0:
                    ax.plot(x0, y0, "o", color="white", markersize=4)
                else:
                    ax.annotate("", (x0 + dx * cell, y0 + dy * cell), (x0, y0),
                                arrowprops=dict(arrowstyle="->", color="white", linewidth=1.6))
            size = (3, 5, 7)[k // (len(m) // 3)]
            ax.set_title(f"частина {k} (фільтр {size}×{size})", color=INK, fontsize=10)
        for ax in row:
            ax.axis("off")
    fig.suptitle("Відгук двох найсильніших частин і зміщення, обрані def-pooling\n"
                 "(стрілка: звідки куди зсунулась частина в активних клітинках; крапка: без зміщення)",
                 color=INK, fontsize=11)
    fig.tight_layout()
    save(fig, "part_responses")
    return tensors


# 3. Усі штрафи ---------------------------------------------------------------------------------------------------

@torch.no_grad()
def active_shift_share(model, tensors):
    R = model.def_pool.R
    counts = np.zeros((2 * R + 1, 2 * R + 1))
    for i in range(0, len(tensors), 64):
        f = model.backbone.features(tensors[i:i + 64].to(device))
        best, arg = model.def_pool(model.part_conv(f), return_arg=True)
        active = (best > 0).cpu().numpy()
        arg = arg.cpu().numpy()[active]
        np.add.at(counts, (arg[:, 0] + R, arg[:, 1] + R), 1)
    return counts / counts.sum()


def penalties(models, tensors):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1.2, 1, 0.95]})
    stats = {}
    for (name, model), color in zip(models.items(), (BLUE, ORANGE)):
        P = model.def_pool.penalty.detach().cpu().numpy()
        R = model.def_pool.R
        ring = np.maximum(*np.abs(np.mgrid[-R:R + 1, -R:R + 1]))
        axes[0].hist(P.ravel(), bins=80, color=color, alpha=0.75, label=name, log=True)
        means = [P[:, ring == d].mean() for d in range(R + 1)]
        axes[1].plot(range(R + 1), means, "-o", color=color, linewidth=2, markersize=8, label=name)
        stats[name] = {"min": float(P.min()), "max": float(P.max()), "mean_abs": float(np.abs(P).mean()),
                       "share_abs_gt_0.1": float((np.abs(P) > 0.1).mean()),
                       "mean_by_ring": [float(v) for v in means]}
    axes[0].set_xlabel("Штраф P (від'ємний — бонус за зміщення)")
    axes[0].set_ylabel("Кількість значень (лог. шкала)")
    axes[0].legend(frameon=False)
    clean_axes(axes[0], "y")
    axes[1].axhline(0, color=INK, linewidth=1)
    axes[1].set_xticks(range(3), ["0 (на місці)", "1", "2"])
    axes[1].set_xlabel("Зміщення max(|dy|, |dx|)")
    axes[1].set_ylabel("Середній штраф")
    axes[1].legend(frameon=False)
    clean_axes(axes[1], "y")

    model = next(iter(models.values()))
    share = active_shift_share(model, tensors)
    R = model.def_pool.R
    im = axes[2].imshow(share, cmap=plt.cm.colors.LinearSegmentedColormap.from_list("s", ["#cde2fb", "#0d366b"]), vmin=0)
    for (y, x), v in np.ndenumerate(share):
        axes[2].text(x, y, f"{100 * v:.0f}%", ha="center", va="center", fontsize=8,
                     color="white" if v > share.max() * 0.55 else INK)
    axes[2].set_xticks(range(2 * R + 1), range(-R, R + 1))
    axes[2].set_yticks(range(2 * R + 1), range(-R, R + 1))
    axes[2].set_xlabel("dx")
    axes[2].set_ylabel("dy")
    axes[2].tick_params(colors=INK, length=0)
    axes[2].set_title(f"{next(iter(models))}: вибрані зміщення\nлише в активних клітинках", color=INK, fontsize=10)
    stats["active_zero_shift_share"] = float(share[R, R])
    fig.tight_layout()
    save(fig, "penalties_all")
    lines = ["| Модель | мін. P | макс. P | середнє \\|P\\| | частка \\|P\\| > 0,1 | середній P: 0 / 1 / 2 |", "|---|---|---|---|---|---|"]
    for name, s in stats.items():
        if isinstance(s, dict):
            ring = " / ".join(f"{v:+.3f}" for v in s["mean_by_ring"])
            lines.append(f"| {name} | {s['min']:.3f} | {s['max']:.3f} | {s['mean_abs']:.3f} | {100 * s['share_abs_gt_0.1']:.1f}% | {ring} |")
    write_md("penalties_all", "\n".join(lines) + f"\n\nЧастка активних частин без зміщення (0, 0): {100 * stats['active_zero_shift_share']:.1f}%")
    return stats


# 4. Порівняння зі статтею ----------------------------------------------------------------------------------------

def paper_comparison():
    summary = pd.read_csv(os.path.join(RESULTS, "report", "summary.csv"), index_col=0, encoding="utf-8-sig")["mAP"] * 100
    absolute = [  # (назва, mAP, наше?)
        ("R-CNN, AlexNet + регресія боксів (стаття)", 58.5, False),
        ("SPP-net (стаття)", 59.2, False),
        ("DeepID-Net, ZF + def-pooling, одна модель (стаття)", 64.1, False),
        ("AlexNet без def-pooling (наша)", summary["Без def-pooling"], True),
        ("AlexNet + def-pooling (наша)", summary["Def-pooling"], True),
        ("GoogLeNet + def-pooling (наша)", summary["GoogLeNet + def-pooling"], True),
        ("Ансамбль (наш)", summary["Ансамбль"], True),
    ]
    gains = [  # (компонент, стаття: ILSVRC 2014 val2, наше: VOC 2007 test)
        ("Def-pooling", 2.2, summary["Def-pooling"] - summary["Без def-pooling"]),
        ("Контекст", 0.5, summary["Def-pooling + контекст"] - summary["Def-pooling"]),
        ("Ансамбль", 2.5, summary["Ансамбль"] - summary["GoogLeNet + def-pooling"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    names = [a[0] for a in absolute][::-1]
    values = [a[1] for a in absolute][::-1]
    bars = axes[0].barh(names, values, color=[BLUE if a[2] else MUTED for a in absolute][::-1], height=0.62)
    axes[0].bar_label(bars, fmt="%.1f", padding=4, color=INK)
    axes[0].set_xlim(0, 80)
    axes[0].set_xlabel("mAP на VOC 2007 test, %")
    axes[0].set_title("Абсолютна точність", color=INK, fontsize=11)
    clean_axes(axes[0])

    x = np.arange(len(gains))
    w = 0.36
    b1 = axes[1].bar(x - w / 2 - 0.01, [g[1] for g in gains], w, color=MUTED, label="стаття (ILSVRC 2014 val2)")
    b2 = axes[1].bar(x + w / 2 + 0.01, [g[2] for g in gains], w, color=BLUE, label="наша (VOC 2007 test)")
    for bars in (b1, b2):
        axes[1].bar_label(bars, fmt="%+.1f", padding=3, color=INK, fontsize=9)
    axes[1].axhline(0, color=INK, linewidth=1)
    axes[1].set_xticks(x, [g[0] for g in gains])
    axes[1].set_ylabel("Приріст mAP, пункти")
    axes[1].set_title("Внесок компонентів", color=INK, fontsize=11)
    axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=1)
    clean_axes(axes[1], "y")
    fig.tight_layout()
    save(fig, "paper_comparison")

    rows = "\n".join(f"| {n} | {v:.1f} |" for n, v, _ in absolute)
    gain_rows = "\n".join(f"| {n} | {p:+.1f} | {o:+.1f} |" for n, p, o in gains)
    write_md("paper_comparison", f"""
| Модель | mAP на VOC 2007 test, % |
|---|---|
{rows}

Умови відрізняються: у статті навчання лише на VOC 2007 і претренування на рівні об'єктів, у нас VOC 2007 train + VOC 2012
trainval і ваги torchvision, навчені на рівні зображень.

| Компонент | Стаття, пункти (ILSVRC 2014 val2) | Наша, пункти (VOC 2007 test) |
|---|---|---|
{gain_rows}

Наш def-pooling: AlexNet з def-pooling проти AlexNet без нього. Контекст: AlexNet з def-pooling. Ансамбль: проти найкращої окремої моделі.
""")


def main():
    os.makedirs(OUT, exist_ok=True)
    print(deformable_vs_rigid().round(2).to_string())
    paper_comparison()
    test = load_records(os.path.join(VOC, "JPEGImages"), os.path.join(VOC, "Annotations"),
                        os.path.join(VOC, "ImageSets", "Main", "test.txt"), VOC_CLASSES)
    alex = load_model("Def-pooling", use_def=True, learn_penalty=True)
    tensors = part_responses(alex, test)
    google = load_model("GoogLeNet_and_def-pooling", backbone="googlenet", use_def=True)
    stats = penalties({"AlexNet + def-pooling": alex, "GoogLeNet + def-pooling": google}, tensors)
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    print("\n".join(sorted(os.listdir(OUT))))


if __name__ == "__main__":
    main()

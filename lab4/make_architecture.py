"""Малює схему архітектури DeepID-Net у нашій реалізації: results/cloud/store/report/extra/architecture.png."""
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "cloud", "store", "report", "extra")
BLUE, ORANGE, AQUA, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#52514e", "#8a8984"
FILL = {"data": "#f0efec", "net": "#dceafb", "def": "#fde3d8", "post": "#d6f2e7"}
EDGE = {"data": MUTED, "net": BLUE, "def": ORANGE, "post": AQUA}


def box(ax, x, y, w, h, title, body, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=FILL[kind], edgecolor=EDGE[kind], linewidth=1.6))
    ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top", fontsize=10.5, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 0.48, body, ha="center", va="top", fontsize=8.6, color=INK, linespacing=1.35)


def arrow(ax, start, end, rad=0.0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13, color=INK, linewidth=1.3,
                                 connectionstyle=f"arc3,rad={rad}"))


def main():
    os.makedirs(OUT, exist_ok=True)
    fig, ax = plt.subplots(figsize=(15, 8.9))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8.6)
    ax.axis("off")

    # Рядок 1: від зображення до кропу
    y1, h1 = 7.2, 1.25
    box(ax, 0.2, y1, 2.6, h1, "Зображення", "PASCAL VOC\nдовільний розмір", "data")
    box(ax, 3.3, y1, 3.0, h1, "Пропозиції", "Selective Search (до 2000)\n+ EdgeBoxes (до 1000)", "data")
    box(ax, 6.8, y1, 3.0, h1, "Відсіювання боксів", "окрема AlexNet: лишаються бокси\nз оцінкою класу ≥ 0,05, до 300", "net")
    box(ax, 10.3, y1, 4.5, h1, "Кроп + warp 227×227", "бокс + 16 px контексту з кожного боку\n(на GPU через roi_align)", "data")
    for x0, x1 in ((2.8, 3.3), (6.3, 6.8), (9.8, 10.3)):
        arrow(ax, (x0, y1 + h1 / 2), (x1, y1 + h1 / 2))

    # Основа
    y2, h2 = 5.5, 1.1
    box(ax, 4.6, y2, 5.8, h2, "Основа (претренована на ImageNet)",
        "AlexNet conv1–conv5 → 256×13×13\nабо GoogLeNet до inception5b → 1024×7×7", "net")
    arrow(ax, (12.55, y1), (10.4, y2 + h2 / 2), rad=-0.25)

    # Дві гілки
    y3, h3 = 3.3, 1.55
    box(ax, 0.4, y3, 4.6, h3, "Гілка 1: звичайна голова",
        "AlexNet: pool5 → fc6 → fc7 (4096)\nGoogLeNet: avgpool (1024)", "net")
    box(ax, 5.4, y3, 4.3, h3, "Гілка 2: частини",
        "фільтри частин 3×3, 5×5, 7×7\nпо 32 → 96 карт m, ReLU", "def")
    box(ax, 10.1, y3, 4.7, h3, "Def-pooling + conv7",
        "b(y,x) = max [ m(2y+dy, 2x+dx) − P(dy,dx) ]\n|dy|, |dx| ≤ 2;  своя таблиця P 5×5 на частину\n"
        "P навчається (або P = 0 для контролю)\nconv7 3×3 (3 групи) → вектор", "def")
    arrow(ax, (5.6, y2), (2.7, y3 + h3))
    arrow(ax, (7.55, y2), (7.55, y3 + h3))
    arrow(ax, (9.7, y3 + h3 / 2), (10.1, y3 + h3 / 2))

    # Голови
    y4, h4 = 1.55, 1.05
    box(ax, 4.6, y4, 5.8, h4, "Конкатенація → дві голови",
        "класифікація: 21 логіт (20 класів + фон);  регресія боксів: 4 × 20", "net")
    arrow(ax, (2.7, y3), (4.6, y4 + h4 / 2), rad=0.2)
    arrow(ax, (12.45, y3), (10.4, y4 + h4 / 2), rad=-0.2)

    # Постобробка
    y5, h5 = 0.05, 1.05
    box(ax, 1.6, y5, 5.0, h5, "Детекції", "декодування боксів, поріг 0,05, NMS з IoU 0,3", "post")
    box(ax, 8.4, y5, 5.6, h5, "Контекст і ансамбль",
        "SVM на [20 оцінок регіону, 1000 оцінок сцени];\nусереднення жадібно відібраних моделей", "post")
    arrow(ax, (5.6, y4), (4.6, y5 + h5))
    arrow(ax, (6.6, y5 + h5 / 2), (8.4, y5 + h5 / 2))

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=FILL[k], edgecolor=EDGE[k]) for k in ("data", "net", "def", "post")]
    ax.legend(handles, ["дані й підготовка", "нейромережа", "def-pooling (внесок DeepID-Net)", "постобробка"],
              frameon=False, ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.04), fontsize=9.5)
    fig.savefig(os.path.join(OUT, "architecture.png"), dpi=200, bbox_inches="tight")
    print("saved", os.path.join(OUT, "architecture.png"))


if __name__ == "__main__":
    main()

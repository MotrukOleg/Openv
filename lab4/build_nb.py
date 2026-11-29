import json
import sys

CELLS = [
("md", """# Лабораторна 4. DeepID-Net: def-pooling у R-CNN-подібному детекторі

Реалізація DeepID-Net (Ouyang et al., CVPR 2015) на PASCAL VOC; повний прогін іде на орендованому RTX 3090 (vast.ai).
Головне питання: **що саме дає def-pooling** порівняно з такою самою мережею без нього.

Пайплайн: selective search → відсіювання боксів → кроп + warp 227×227 (16 px контексту) → AlexNet conv1–5 →
дві гілки (`fc6–fc7` і фільтри частин + def-pooling) → класифікація й регресія боксів → контекст → NMS → mAP.

| Компонент у статті | Тут | Чому |
|---|---|---|
| Претренування на рівні об'єктів, ваги авторів | AlexNet `IMAGENET1K_V1` з torchvision (рівень зображення) | Посилання авторів на Dropbox видалені |
| Відсіювання боксів претренованою R-CNN | Власна AlexNet, швидко донавчена на сирих боксах | Те саме |
| ILSVRC DET, 200 класів | PASCAL VOC, 20 класів | Вільний доступ, менший обсяг |
| На VOC 2007: навчання на навчальних даних VOC 2007 | Навчання на VOC 2007 `train` + VOC 2012 `trainval`; VOC 2007 `val` відкладено під контекст і ансамбль, оцінка на VOC 2007 `test` | Удвічі більше даних частково компенсує відсутність претренування на рівні об'єктів |
| Ансамбль із 4 моделей, відібраних жадібно (Clarifai, Overfeat, GoogLeNet) | Жадібний відбір із 6 моделей: AlexNet і GoogLeNet, softmax і hinge, з def-pooling і без | Clarifai та Overfeat немає в torchvision |
"""),
("code", """import os
import pickle
import tarfile
import time
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap
from torchvision.models import AlexNet_Weights, alexnet

from deepid_net import DeepIDNet
from detection_data import RegionDataset, VOC_CLASSES, load_records
from proposals import compute_proposals
from train_eval import (apply_context, average_predictions, filter_proposals, fit_context, mean_ap, predict_boxes,
                        predictions_to_detections, scene_scores, select_ensemble, train_detector)

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
np.random.seed(0)"""),
("code", """DATA = os.environ.get("LAB4_DATA", "data")
STORE = os.environ.get("LAB4_STORE", ".")
VOC = os.path.join(DATA, "VOCdevkit", "VOC2007")
VOC12 = os.path.join(DATA, "VOCdevkit", "VOC2012")
USE_VOC12 = True
CACHE = os.path.join(STORE, "cache")
CKPT = os.path.join(STORE, "checkpoints")
CLASSES = VOC_CLASSES
PRETRAINED = True
DOWNLOAD = True

EDGE_MODEL = os.path.join(DATA, "edgebox", "model.yml.gz")
TRAIN_LOG = os.path.join(STORE, "train_log.txt")
VOC07_METRIC = True
os.environ["TORCH_HOME"] = os.path.join(DATA, "torch")

MAX_SEARCH_BOXES = 2000
MAX_EDGE_BOXES = 1000
MAX_KEPT_BOXES = 300
REJECT_THR = 0.05
REJECTOR_ITERS = 2000
WARM_ITERS = 5000
FINE_ITERS = 15000
NUM_THREADS = 8
PROPOSAL_JOBS = -1 if (os.cpu_count() or 1) <= 4 else -2

os.makedirs(CKPT, exist_ok=True)

# Усе для звіту (графіки PNG, таблиці CSV і Markdown, підсумкові числа JSON) складається в STORE/report.
REPORT = os.path.join(STORE, "report")
os.makedirs(REPORT, exist_ok=True)
STATS = {}

def save_figure(name):
    plt.savefig(os.path.join(REPORT, name + ".png"), dpi=200, bbox_inches="tight")

def save_table(df, name, digits=3):
    df = df.round(digits)
    df.to_csv(os.path.join(REPORT, name + ".csv"), encoding="utf-8-sig")
    rows = ["| " + " | ".join([str(df.index.name or "")] + [str(c) for c in df.columns]) + " |",
            "|" + "---|" * (len(df.columns) + 1)]
    rows += ["| " + " | ".join([str(i)] + [str(v) for v in row]) + " |" for i, row in zip(df.index, df.values)]
    with open(os.path.join(REPORT, name + ".md"), "w", encoding="utf-8") as f:
        f.write("\\n".join(rows) + "\\n")"""),
("md", """## Дані

PASCAL VOC 2007 (460 МБ trainval і 451 МБ test) і VOC 2012 trainval (1,9 ГБ). Модель тренується на VOC 2007 `train` разом
із VOC 2012 `trainval` (близько 14 тис. зображень), контекст і відбір ансамблю на VOC 2007 `val`, оцінка на VOC 2007 `test`.
Контекст навчається не на тих зображеннях, що й модель, бо інакше оцінки регіонів на ньому були б завищені.
Тестові зображення VOC 2007 не входять у VOC 2012, тому витоку тесту в навчання немає. `USE_VOC12 = False` повертає навчання лише на VOC 2007 `train`.

Формат анотацій той самий, що в ILSVRC DET, тому для іншого набору досить змінити шляхи й `CLASSES`."""),
("code", """VOC_URL = "http://host.robots.ox.ac.uk/pascal/VOC/"
ARCHIVES = [(VOC, "voc2007/VOCtrainval_06-Nov-2007.tar"), (VOC, "voc2007/VOCtest_06-Nov-2007.tar")]
if USE_VOC12:
    ARCHIVES.append((VOC12, "voc2012/VOCtrainval_11-May-2012.tar"))

os.makedirs(DATA, exist_ok=True)
for root in sorted({root for root, _ in ARCHIVES}):
    if not DOWNLOAD or os.path.exists(os.path.join(root, "JPEGImages")):
        continue
    for _, url in [a for a in ARCHIVES if a[0] == root]:
        path = os.path.join(DATA, os.path.basename(url))
        if not os.path.exists(path):
            urllib.request.urlretrieve(VOC_URL + url, path)
        with tarfile.open(path) as tar:
            tar.extractall(DATA, filter="data")

if DOWNLOAD and not os.path.exists(EDGE_MODEL):
    os.makedirs(os.path.dirname(EDGE_MODEL), exist_ok=True)
    urllib.request.urlretrieve("https://github.com/opencv/opencv_extra/raw/4.x/testdata/cv/ximgproc/model.yml.gz", EDGE_MODEL)

def split(root, name):
    return load_records(os.path.join(root, "JPEGImages"), os.path.join(root, "Annotations"),
                        os.path.join(root, "ImageSets", "Main", name + ".txt"), CLASSES)

train_records = split(VOC, "train") + (split(VOC12, "trainval") if USE_VOC12 else [])
val_records, test_records = split(VOC, "val"), split(VOC, "test")
assert len({r.image_id for r in train_records + val_records + test_records}) == len(train_records) + len(val_records) + len(test_records)
print(f"train {len(train_records)}, val {len(val_records)}, test {len(test_records)}")
STATS["images"] = {"train": len(train_records), "val": len(val_records), "test": len(test_records)}
STATS["objects"] = {k: int(sum((~r.difficult).sum() for r in recs))
                    for k, recs in (("train", train_records), ("val", val_records), ("test", test_records))}"""),
("md", """## Пропозиції та відсіювання боксів

Як у статті, пропозиції дають Selective Search і EdgeBoxes. Їх об'єднано в один спільний набір, бо для усереднення всі моделі
мають оцінювати ті самі бокси. Рахується це один раз: кожне зображення кешується окремим файлом, тому перерваний запуск можна
продовжити. Потрібен пакет `opencv-contrib-python`.

Ваг авторів немає, тому для відсіювання спершу донавчається лише голова AlexNet на сирих боксах. Ця модель
потрібна тільки для відсіювання і в порівнянні не бере участі."""),
("code", """RAW, KEPT = os.path.join(CACHE, "raw"), os.path.join(CACHE, "kept")
all_records = train_records + val_records + test_records
compute_proposals(all_records, RAW, EDGE_MODEL, MAX_SEARCH_BOXES, MAX_EDGE_BOXES, n_jobs=PROPOSAL_JOBS)"""),
("code", """rejector = DeepIDNet(len(CLASSES), use_def=False, pretrained=PRETRAINED)
path = os.path.join(CKPT, "rejector.pt")
if os.path.exists(path):
    rejector.load_state_dict(torch.load(path))
else:
    raw_ds = RegionDataset(train_records, RAW, max_neg_per_image=300, cache_images=True)
    train_detector(rejector, raw_ds, device, warm_iters=REJECTOR_ITERS, fine_iters=0,
                   threads=NUM_THREADS, log_path=TRAIN_LOG)
    torch.save(rejector.state_dict(), path)
    del raw_ds

kept = filter_proposals(rejector, all_records, RAW, KEPT, device, REJECT_THR, MAX_KEPT_BOXES)
print(f"Боксів на зображення після відсіювання: {kept.mean():.0f} (мін. {kept.min()}, макс. {kept.max()})")
STATS["kept_boxes_per_image"] = {"mean": float(kept.mean()), "min": int(kept.min()), "max": int(kept.max())}
del rejector
torch.cuda.empty_cache()"""),
("md", """## Тренування

Def-pooling тренується разом із мережею звичайним backprop. Спершу (етап 1) навчаються лише нові шари на замороженій
AlexNet, потім (етап 2) дотреновуються `conv3–fc7` з `lr` у 10 разів меншим. Батч: 32 позитивні (IoU ≥ 0,5) і 96 негативних боксів.

Для чесного порівняння три моделі відрізняються лише гілкою def-pooling:
- **Без def-pooling**: тільки `fc6–fc7`;
- **Def-pooling, P = 0**: та сама гілка, але штрафи заморожені на нулі, тобто це звичайний max-pooling;
- **Def-pooling**: штрафи навчаються.

Та сама трійка є й для GoogLeNet: «GoogLeNet», «GoogLeNet + def-pooling, P = 0» і «GoogLeNet + def-pooling». Модель із P = 0
відокремлює внесок деформації від простого додавання шарів. Hinge-модель потрібна лише для ансамблю: вона додає різноманітність
іншою функцією втрат."""),
("code", """CONFIGS = {
    "Без def-pooling": dict(use_def=False),
    "Def-pooling, P = 0": dict(use_def=True, learn_penalty=False),
    "Def-pooling": dict(use_def=True, learn_penalty=True),
    "Def-pooling, hinge": dict(use_def=True, loss="hinge"),
    "GoogLeNet": dict(backbone="googlenet", use_def=False),
    "GoogLeNet + def-pooling, P = 0": dict(backbone="googlenet", use_def=True, learn_penalty=False),
    "GoogLeNet + def-pooling": dict(backbone="googlenet", use_def=True),
}

def slug(name):
    return name.replace(" ", "_").replace(",", "").replace("=", "").replace("+", "and")

train_ds = RegionDataset(train_records, KEPT, cache_images=True)
print(f"Позитивних регіонів: {(train_ds.labels > 0).sum()}, негативних: {(train_ds.labels == 0).sum()}")
STATS["train_regions"] = {"positive": int((train_ds.labels > 0).sum()), "negative": int((train_ds.labels == 0).sum())}

def build_model(name):
    return DeepIDNet(len(CLASSES), pretrained=PRETRAINED, **CONFIGS[name])

def checkpoint_path(name):
    return os.path.join(CKPT, slug(name) + ".pt")

def load_model(name):
    model = build_model(name)
    model.load_state_dict(torch.load(checkpoint_path(name))["model"])
    return model

histories, train_hours = {}, {}
for name, cfg in CONFIGS.items():
    path = checkpoint_path(name)
    if os.path.exists(path):
        ckpt = torch.load(path)
        histories[name], train_hours[name] = ckpt["history"], ckpt.get("hours", float("nan"))
        continue
    print("==", name)
    with open(TRAIN_LOG, "a", encoding="utf-8") as f:
        f.write(f"== {name}\\n")
    torch.manual_seed(0)
    model = build_model(name)
    t0 = time.time()
    histories[name] = train_detector(model, train_ds, device, WARM_ITERS, FINE_ITERS, threads=NUM_THREADS,
                                     log_path=TRAIN_LOG)
    train_hours[name] = (time.time() - t0) / 3600
    print(f"Час: {train_hours[name]:.2f} год")
    torch.save({"model": model.state_dict(), "history": histories[name], "hours": train_hours[name]}, path)
    del model
    torch.cuda.empty_cache()"""),
("code", """BLUE, ORANGE, INK, GRID = "#2a78d6", "#eb6834", "#52514e", "#e4e3df"
SERIES = (BLUE, ORANGE, "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")

def clean_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK, length=0)

fig, ax = plt.subplots(figsize=(9, 3.5))
for (name, h), color in zip(histories.items(), SERIES):
    window = min(200, len(h))
    ax.plot(np.convolve(h, np.ones(window) / window, mode="valid"), color=color, linewidth=2, label=name)
ax.axvline(WARM_ITERS, color=INK, linewidth=1, linestyle="--")
ax.annotate("початок дотренування", (WARM_ITERS, ax.get_ylim()[1]), xytext=(6, -12), textcoords="offset points", color=INK)
ax.set_xlabel("Ітерація")
ax.set_ylabel("Loss (ковзне середнє)")
ax.grid(axis="y", color=GRID, linewidth=1)
ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
clean_axes(ax)
save_figure("loss_curves")
plt.show()
pd.DataFrame({n: pd.Series(h) for n, h in histories.items()}).to_csv(os.path.join(REPORT, "loss_history.csv"), index_label="iteration")"""),
("md", """## Абляція

Порівняння рядків «Без def-pooling» і «Def-pooling» відповідає на головне питання. Рядок «P = 0» показує, скільки
дає сама додаткова гілка, а різниця між ним і «Def-pooling» показує внесок саме навчуваної деформації.

mAP рахується за офіційною метрикою VOC 2007: точність усереднюється в 11 точках повноти (0; 0,1; …; 1), як у R-CNN, тому
результати можна порівнювати з опублікованими. Для площі під кривою precision–recall (як у VOC 2010+) постав
`VOC07_METRIC = False`."""),
("code", """PREDICTIONS = os.path.join(CACHE, "predictions")
os.makedirs(PREDICTIONS, exist_ok=True)

def cached_predictions(name, records, split_name):
    path = os.path.join(PREDICTIONS, f"{slug(name)}_{split_name}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    model = load_model(name)
    predictions = predict_boxes(model, records, KEPT, device)
    del model
    torch.cuda.empty_cache()
    with open(path, "wb") as f:
        pickle.dump(predictions, f)
    return predictions

val_predictions = {name: cached_predictions(name, val_records, "val") for name in CONFIGS}

results = {}
for name in CONFIGS:
    results[name] = mean_ap(predictions_to_detections(cached_predictions(name, test_records, "test")),
                            test_records, len(CLASSES), voc07=VOC07_METRIC)
    print(f"{name:28s} mAP = {results[name][0]:.4f}  median AP = {np.nanmedian(results[name][1]):.4f}")"""),
("md", """## Контекст

Ціле зображення проходить через класифікатор ImageNet-1K. Як у статті, для кожного класу вектор
`[оцінки регіону для всіх 20 класів, 1000 оцінок сцени]` подається на лінійний SVM. Уточнена оцінка — це значення `decision_function`: не ймовірність, а відстань до
розділювальної площини зі знаком, тому додатне значення означає, що SVM вважає детекцію правильною."""),
("code", """scene_net = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1 if PRETRAINED else None)
scene_val = scene_scores(val_records, device, classifier=scene_net)
scene_test = scene_scores(test_records, device, classifier=scene_net)

def with_context(val_preds, test_preds):
    val_detections = predictions_to_detections(val_preds)
    svms = fit_context(val_detections, val_records, scene_val, len(CLASSES))
    return apply_context(predictions_to_detections(test_preds), scene_test, svms)

name = "Def-pooling + контекст"
results[name] = mean_ap(with_context(val_predictions["Def-pooling"], cached_predictions("Def-pooling", test_records, "test")),
                        test_records, len(CLASSES), voc07=VOC07_METRIC)
print(f"{name:28s} mAP = {results[name][0]:.4f}  median AP = {np.nanmedian(results[name][1]):.4f}")"""),
("md", """## Усереднення моделей

Як у статті, модель за моделлю жадібно додається та, що найбільше підвищує mAP на **val**, а коли приросту немає, відбір
зупиняється. Оцінки й поправки боксів усереднюються на спільних пропозиціях. На **test** оцінюється вже готовий набір моделей,
тому він не впливає на відбір. Hinge-модель, як у статті, вчиться на окремих бінарних hinge-втратах для кожного класу;
для усереднення фон отримує нульовий логіт, і її оцінки через softmax переходять у ту саму шкалу, що й у softmax-моделей."""),
("code", """selected, steps = select_ensemble(val_predictions, val_records, len(CLASSES), voc07=VOC07_METRIC)
for name, value in steps:
    print(f"+ {name:28s} mAP на val = {value:.4f}")
STATS["ensemble_selection"] = [{"model": n, "val_mAP": float(v)} for n, v in steps]

val_ensemble = average_predictions([val_predictions[n] for n in selected])
test_ensemble = average_predictions([cached_predictions(n, test_records, "test") for n in selected])

results["Ансамбль"] = mean_ap(predictions_to_detections(test_ensemble), test_records, len(CLASSES), voc07=VOC07_METRIC)
context_detections = with_context(val_ensemble, test_ensemble)
results["Ансамбль + контекст"] = mean_ap(context_detections, test_records, len(CLASSES), voc07=VOC07_METRIC)
for name in ("Ансамбль", "Ансамбль + контекст"):
    print(f"{name:28s} mAP = {results[name][0]:.4f}  median AP = {np.nanmedian(results[name][1]):.4f}")"""),
("md", """## Аналіз помилок

Як у R-CNN (за Hoiem et al., 2012): для кожного класу беремо стільки найвпевненіших детекцій, скільки в тесті об'єктів цього
класу, і розкладаємо їх на типи: **правильна** (IoU ≥ 0,5), **локалізація** (той самий клас, але 0,1 ≤ IoU < 0,5, або повторна
детекція того самого об'єкта), **схожий клас** (перекриття з об'єктом зі схожої групи: тварини, транспорт, меблі),
**інший клас** і **фон**. Так видно, що саме виправляє def-pooling: точніше розташування боксів чи менше плутанини."""),
("code", """from error_analysis import TYPES, classify_errors

ERROR_MODELS = [n for n in ("Без def-pooling", "Def-pooling, P = 0", "Def-pooling", "GoogLeNet",
                            "GoogLeNet + def-pooling, P = 0", "GoogLeNet + def-pooling") if n in CONFIGS]
error_counts, error_per_class = {}, {}
for name in ERROR_MODELS:
    error_counts[name], error_per_class[name] = classify_errors(
        predictions_to_detections(cached_predictions(name, test_records, "test")), test_records, CLASSES)
error_counts["Ансамбль"], error_per_class["Ансамбль"] = classify_errors(predictions_to_detections(test_ensemble),
                                                                      test_records, CLASSES)
errors = pd.DataFrame(error_counts).T[list(TYPES)]
shares = errors.div(errors.sum(axis=1), axis=0) * 100
shares.index.name = "Модель"
save_table(shares, "error_types", digits=1)
STATS["error_types_percent"] = {n: {t: float(v) for t, v in row.items()} for n, row in shares.iterrows()}

fig, ax = plt.subplots(figsize=(10, 0.55 * len(shares) + 1.6))
left = np.zeros(len(shares))
y = np.arange(len(shares))[::-1]
for t, color in zip(TYPES, SERIES):
    ax.barh(y, shares[t], left=left, color=color, height=0.62, edgecolor="white", linewidth=1.5, label=t)
    for yi, l, v in zip(y, left, shares[t]):
        if v >= 6:
            ax.text(l + v / 2, yi, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=9)
    left += shares[t].values
ax.set_yticks(y, shares.index)
ax.set_xlim(0, 100)
ax.set_xlabel("Частка серед найвпевненіших детекцій, %")
ax.legend(frameon=False, ncols=len(TYPES), loc="upper center", bbox_to_anchor=(0.5, -0.12))
clean_axes(ax)
save_figure("error_types")
plt.show()

groups = {"деформовні": ("bird", "cat", "cow", "dog", "horse", "sheep", "person")}
groups["жорсткі"] = tuple(c for c in CLASSES if c not in groups["деформовні"])
rows = {}
for name in ERROR_MODELS:
    for group, members in groups.items():
        counts = pd.Series({t: sum(error_per_class[name][c][t] for c in members if c in error_per_class[name])
                            for t in TYPES})
        rows[(name, group)] = counts / max(counts.sum(), 1) * 100
by_group = pd.DataFrame(rows).T[list(TYPES)]
by_group.index = [f"{n} — {g}" for n, g in by_group.index]
by_group.index.name = "Модель і група класів"
save_table(by_group, "error_types_by_group", digits=1)
shares.round(1)"""),
("code", """names = list(results)
values = [results[n][0] for n in names]
fig, ax = plt.subplots(figsize=(8, 0.6 * len(names) + 1))
bars = ax.barh(names[::-1], values[::-1], color=BLUE, height=0.6)
ax.bar_label(bars, fmt="%.3f", padding=4, color=INK)
ax.set_xlabel("mAP на test")
ax.set_xlim(0, max(values) * 1.15 if max(values) > 0 else 1)
clean_axes(ax)
save_figure("map_by_model")
plt.show()

summary = pd.DataFrame({"mAP": [results[n][0] for n in names],
                        "Медіанний AP": [np.nanmedian(results[n][1]) for n in names],
                        "Навчання, год": [train_hours.get(n, np.nan) for n in names]}, index=pd.Index(names, name="Модель"))
save_table(summary, "summary")
STATS["results"] = {n: {"mAP": float(results[n][0]), "median_AP": float(np.nanmedian(results[n][1]))} for n in names}

table = pd.DataFrame({n: results[n][1] for n in names}, index=pd.Index(CLASSES, name="Клас"))
table.loc["mAP"] = [results[n][0] for n in names]
table.loc["Медіанний AP"] = [np.nanmedian(results[n][1]) for n in names]
save_table(table, "ap_per_class")
table.round(3)"""),
("md", """Абляція по класах: на скільки пунктів AP змінюється клас, коли додається гілка частин (P = 0) і коли штрафи деформації
ще й навчаються. Додатні значення означають, що def-pooling допоміг. Те саме окремо для AlexNet і для GoogLeNet."""),
("code", """ABLATIONS = {"AlexNet": ("Без def-pooling", "Def-pooling, P = 0", "Def-pooling"),
             "GoogLeNet": ("GoogLeNet", "GoogLeNet + def-pooling, P = 0", "GoogLeNet + def-pooling")}
columns = {}
for net, (base, zero, full) in ABLATIONS.items():
    for label, (a, b) in (("гілка частин (P = 0 − без)", (zero, base)), ("навчувані штрафи (def − P = 0)", (full, zero)),
                          ("разом (def − без)", (full, base))):
        columns[f"{net}: {label}"] = np.append(results[a][1] - results[b][1], results[a][0] - results[b][0]) * 100
delta = pd.DataFrame(columns, index=pd.Index(list(CLASSES) + ["mAP"], name="Клас"))
save_table(delta, "ablation_delta", digits=1)
for net in ABLATIONS:
    print(f"{net}: def-pooling краще в {(delta[f'{net}: разом (def − без)'].iloc[:-1] > 0).sum()} класах із {len(CLASSES)}")

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
for ax, net in zip(axes, ABLATIONS):
    parts = delta[f"{net}: гілка частин (P = 0 − без)"].iloc[:-1]
    penalty = delta[f"{net}: навчувані штрафи (def − P = 0)"].iloc[:-1]
    order = (parts + penalty).sort_values().index
    y = np.arange(len(order))
    ax.barh(y + 0.2, parts[order], height=0.38, color=BLUE, label="гілка частин (P = 0 − без)")
    ax.barh(y - 0.2, penalty[order], height=0.38, color=ORANGE, label="навчувані штрафи (def − P = 0)")
    ax.set_yticks(y, order)
    ax.axvline(0, color=INK, linewidth=1)
    ax.set_xlabel("Δ AP, пункти")
    ax.set_title(f"{net}: разом {delta.loc['mAP', f'{net}: разом (def − без)']:+.1f} пункта mAP", color=INK, fontsize=11)
    ax.grid(axis="x", color=GRID, linewidth=1)
    clean_axes(ax)
axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(1.1, -0.08), ncols=2)
save_figure("ablation_delta_per_class")
plt.show()
delta.round(1)"""),
("md", """## Чи справді def-pooling навчився

Якщо всі штрафи близькі до нуля, шар працює як звичайний max-pooling. Добрий знак — асиметричні карти: зміщення в один бік
дешевше, ніж в інший. На другому графіку видно, які зміщення частини обирають насправді: якщо майже завжди (0, 0), то
штрафи завеликі або `R` замалий."""),
("code", """model = load_model("Def-pooling").to(device).eval()
P = model.def_pool.penalty.detach().cpu().numpy()
print(f"Штрафи: мін. {P.min():.3f}, макс. {P.max():.3f}, середнє |P| {np.abs(P).mean():.3f}")

diverging = LinearSegmentedColormap.from_list("penalty", [BLUE, "#f0efec", ORANGE])
sequential = LinearSegmentedColormap.from_list("share", ["#cde2fb", "#0d366b"])

order = np.argsort(-P.reshape(len(P), -1).std(axis=1))[:8]
limit = np.abs(P[order]).max() or 1
fig, axes = plt.subplots(2, 4, figsize=(9, 4.6), constrained_layout=True)
ticks = np.arange(P.shape[1])
labels = ticks - model.def_pool.R
for ax, k in zip(axes.flat, order):
    im = ax.imshow(P[k], cmap=diverging, vmin=-limit, vmax=limit)
    ax.set_title(f"Частина {k}", color=INK, fontsize=10)
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    ax.tick_params(colors=INK, length=0, labelsize=8)
fig.colorbar(im, ax=axes, shrink=0.8, label="Штраф P(dy, dx)")
fig.suptitle("Частини з найнерівномірнішими штрафами", color=INK)
save_figure("penalties")
plt.show()
STATS["penalties"] = {"min": float(P.min()), "max": float(P.max()), "mean_abs": float(np.abs(P).mean())}"""),
("code", """rng = np.random.default_rng(0)
idx = rng.choice(np.flatnonzero(train_ds.labels > 0), size=256)
crops = torch.stack([train_ds[int(i)][0] for i in idx]).to(device)
shifts = model.part_shifts(crops).cpu().numpy().reshape(-1, 2)

R = model.def_pool.R
counts = np.zeros((2 * R + 1, 2 * R + 1))
np.add.at(counts, (shifts[:, 0] + R, shifts[:, 1] + R), 1)
counts /= counts.sum()

fig, ax = plt.subplots(figsize=(4.4, 3.8))
im = ax.imshow(counts, cmap=sequential, vmin=0)
ax.set_xticks(np.arange(2 * R + 1), np.arange(-R, R + 1))
ax.set_yticks(np.arange(2 * R + 1), np.arange(-R, R + 1))
ax.set_xlabel("dx")
ax.set_ylabel("dy")
ax.tick_params(colors=INK, length=0)
fig.colorbar(im, ax=ax, label="Частка вибраних зміщень")
save_figure("part_shifts")
plt.show()
print(f"Частка зміщення (0, 0): {counts[R, R]:.3f}")
STATS["zero_shift_share"] = float(counts[R, R])"""),
("code", """def show_detections(records, dets, n=6, thr=0.5):
    import cv2
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, i in zip(axes.flat, rng.choice(len(records), n, replace=False)):
        ax.imshow(cv2.imread(records[i].path)[:, :, ::-1])
        for box, score, label in zip(dets[i]["boxes"], dets[i]["scores"], dets[i]["labels"]):
            if score >= thr:
                x1, y1, x2, y2 = box
                ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=ORANGE, linewidth=2))
                ax.text(x1, y1 - 3, f"{CLASSES[label - 1]} {score:.2f}", color="white", fontsize=8,
                        bbox=dict(facecolor=ORANGE, edgecolor="none", pad=1))
        ax.axis("off")
    plt.tight_layout()

show_detections(test_records, context_detections, thr=0.0)
save_figure("detections")
plt.show()"""),
("code", """import json
import platform

STATS["config"] = {"use_voc12": USE_VOC12, "voc07_metric": VOC07_METRIC, "warm_iters": WARM_ITERS, "fine_iters": FINE_ITERS,
                   "max_kept_boxes": MAX_KEPT_BOXES, "reject_thr": REJECT_THR}
STATS["environment"] = {"gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                        "torch": torch.__version__, "python": platform.python_version()}
with open(os.path.join(REPORT, "stats.json"), "w", encoding="utf-8") as f:
    json.dump(STATS, f, ensure_ascii=False, indent=1)
print("\\n".join(sorted(os.listdir(REPORT))))"""),
]


def build(path):
    cells = []
    for i, (kind, text) in enumerate(CELLS):
        text = text.replace("SEPIA_FREE = None\n", "")
        src = text.splitlines(keepends=True)
        if kind == "md":
            cells.append({"cell_type": "markdown", "id": f"md{i}", "metadata": {}, "source": src})
        else:
            cells.append({"cell_type": "code", "id": f"code{i}", "execution_count": None, "metadata": {},
                          "outputs": [], "source": src})
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    build(sys.argv[1])

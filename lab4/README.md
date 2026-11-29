# Лабораторна робота №4: DeepID-Net

Реалізація детектора об'єктів **DeepID-Net** (Ouyang et al., *DeepID-Net: Deformable Deep Convolutional Neural Networks
for Object Detection*, CVPR 2015) на PyTorch, навчена й оцінена на PASCAL VOC. Головне питання роботи: що саме дає шар
**def-pooling** порівняно з такою самою мережею без нього.

Детектор R-CNN-подібний: пропозиції Selective Search + EdgeBoxes → відсіювання фону окремою AlexNet → кожен бокс
вирізається з 16 px контексту й масштабується до 227×227 → основа (AlexNet або GoogLeNet) → дві гілки (звичайна голова
`fc6–fc7` і фільтри частин + def-pooling) → класифікація (20 класів + фон) і регресія боксів → NMS → контекст сцени (SVM)
і ансамбль.

![Схема детектора](results/cloud/store/report/extra/architecture.png)

## Результати

VOC 2007 test, mAP за метрикою VOC 2007 (11 точок). Навчання на VOC 2007 train + VOC 2012 trainval.

| Модель | mAP, % |
|---|---|
| AlexNet без def-pooling | 54,2 |
| AlexNet + def-pooling, P = 0 (звичайний max-pooling у гілці частин) | 58,6 |
| AlexNet + def-pooling | 58,5 |
| AlexNet + def-pooling, hinge-втрати | 54,9 |
| GoogLeNet | 56,9 |
| GoogLeNet + def-pooling, P = 0 | 67,4 |
| **GoogLeNet + def-pooling** | **67,5** |
| Ансамбль | 68,8 |

Гілка частин дає +4,4 пункта на AlexNet і +10,5 на GoogLeNet, а навчувані штрафи деформації понад це майже нічого не
додають: штрафи лишаються близькими до нуля, і шар працює як max-pooling. Гілка частин головно зменшує помилки
локалізації. Повний розбір, абляції, аналіз помилок і обмеження — у звіті [lab4.docx](lab4.docx).

## Структура

| Файл | Що в ньому |
|---|---|
| `defpool.py` | шар `DefPool2d` |
| `deepid_net.py` | модель `DeepIDNet`, основи AlexNet і GoogLeNet |
| `proposals.py` | Selective Search і EdgeBoxes (OpenCV contrib), кеш пропозицій |
| `detection_data.py` | VOC, кропи (зокрема на GPU через `roi_align`), кодування боксів, батчі 32 + 96 |
| `train_eval.py` | навчання, відсіювання боксів, детекція, mAP, контекст, ансамбль |
| `error_analysis.py` | типи помилок за Hoiem et al. |
| `build_nb.py` | генерує `lab4.ipynb` (правити його, а не ноутбук) |
| `lab4.ipynb` | увесь експеримент: дані → навчання → оцінка → графіки й таблиці |
| `analysis.py`, `make_architecture.py` | додаткові рисунки для звіту |
| `download_weights.py` | завантаження навчених ваг із GitHub Release |
| `cloud/` | скрипти запуску на орендованому GPU (vast.ai) |
| `report_build/` | збирання звіту DOCX (Quarto + титульна сторінка + підписи) |
| `results/cloud/lab4/lab4.ipynb` | виконаний ноутбук з усіма виводами |
| `results/cloud/store/report/` | усі рисунки, таблиці (CSV і Markdown), `stats.json`, логи навчання |
| `test_deepid.py`, `test_pipeline.py` | тести |

## Навчені ваги

Ваги (~1,2 ГБ) лежать у [GitHub Release `lab4-weights`](https://github.com/MotrukOleg/Openv/releases/tag/lab4-weights):

```bash
python download_weights.py          # лише GoogLeNet + def-pooling, 33 МБ
python download_weights.py --all    # усі 8 чекпоінтів
```

Файли потрапляють у `checkpoints/` під назвами, які чекає ноутбук, тож він візьме їх замість навчання. Завантажити
модель окремо:

```python
import torch
from deepid_net import DeepIDNet

model = DeepIDNet(20, backbone="googlenet", use_def=True, pretrained=False)
model.load_state_dict(torch.load("checkpoints/GoogLeNet_and_def-pooling.pt", map_location="cpu")["model"])
model.eval()
logits, deltas = model(crops)   # crops: N×3×227×227, нормалізовані як для ImageNet; див. detection_data.gpu_crop_batch
```

| Файл | Параметри `DeepIDNet(20, ...)` |
|---|---|
| `Без_def-pooling.pt` | `use_def=False` |
| `Def-pooling_P__0.pt` | `use_def=True, learn_penalty=False` |
| `Def-pooling.pt` | `use_def=True` |
| `Def-pooling_hinge.pt` | `use_def=True, loss="hinge"` |
| `GoogLeNet.pt` | `backbone="googlenet", use_def=False` |
| `GoogLeNet_and_def-pooling_P__0.pt` | `backbone="googlenet", use_def=True, learn_penalty=False` |
| `GoogLeNet_and_def-pooling.pt` | `backbone="googlenet", use_def=True` |
| `rejector.pt` | `use_def=False`; сам `state_dict`, без ключа `"model"` |

Модель отримує кропи, а не цілі зображення: для детекції потрібні ще пропозиції й відсіювач, тобто пайплайн з ноутбука.

## Запуск

Потрібні PyTorch і torchvision (бажано з CUDA), а також:

```bash
pip install opencv-contrib-python scikit-learn pandas matplotlib joblib
```

Далі відкрити `lab4.ipynb` у Jupyter і виконати всі клітинки. Ноутбук сам завантажує PASCAL VOC 2007 і 2012 (~3 ГБ) та модель EdgeBoxes у `data/`. Повний прогін без готових ваг
займав ~5,5 год на RTX 4070 Ti, з них ~45 хв — пропозиції на CPU. Тести: `python -m unittest test_deepid test_pipeline`.

Датасет у репозиторії не зберігається: PASCAL VOC поширюється за власними умовами, див.
[сайт VOC](http://host.robots.ox.ac.uk/pascal/VOC/).

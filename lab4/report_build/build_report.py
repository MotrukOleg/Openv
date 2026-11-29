"""Готує копію виконаного ноутбука для звіту: тема й мета, схема, додатковий аналіз, обмеження, висновки; прибирає службові виводи."""
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
LAB4 = os.path.dirname(HERE)
SRC = os.path.join(LAB4, "results", "cloud", "lab4", "lab4.ipynb")
EXTRA = os.path.join(LAB4, "results", "cloud", "store", "report", "extra")
md = nbf.v4.new_markdown_cell


def read_md(name):
    with open(os.path.join(EXTRA, name + ".md"), encoding="utf-8") as f:
        return f.read().strip()


def text_of(output):
    return "".join(output.get("text", ""))


nb = nbf.read(SRC, as_version=4)
cells = nb.cells

# 1. Вступ: без дубля заголовка, правильний GPU.
intro = cells[0].source.split("\n", 1)[1].lstrip("\n")
intro = intro.replace("повний прогін іде на орендованому RTX 3090 (vast.ai)",
                      "навчання проводилося на орендованих GPU RTX 4070 Ti і RTX 5070 (vast.ai)")
cells[0].source = intro

# 2. Службові виводи: лог joblib, попередження sklearn, список файлів звіту; довгий лог навчання скорочено.
for c in cells:
    if c.cell_type != "code":
        continue
    outs = []
    for o in c.outputs:
        t = text_of(o)
        if o.output_type == "stream" and ("[Parallel(" in t or "ConvergenceWarning" in t or "warnings.warn" in t):
            continue
        outs.append(o)
    c.outputs = outs
    if "STATS[\"config\"]" in c.source:
        c.outputs = []
    if c.source.startswith("CONFIGS = {"):
        lines = "".join(text_of(o) for o in c.outputs if o.output_type == "stream").splitlines()
        iters = [i for i, l in enumerate(lines) if l.startswith("iter ")]
        if len(iters) > 6:
            keep = lines[:iters[2]] + ["..."] + lines[iters[-3]:]
        else:
            keep = lines
        note = ("(Шість основних моделей навчено в першому прогоні, тут вони завантажуються з чекпоінтів; "
                "нижче скорочений лог контрольної моделі «GoogLeNet + def-pooling, P = 0».)")
        c.outputs = [nbf.v4.new_output("stream", name="stdout", text="\n".join([note] + keep) + "\n")]

# Широкі таблиці: короткі назви колонок, щоб 10 моделей влізли в ширину сторінки A4.
SHORT = [("GoogLeNet + def-pooling, P = 0", "G + def, P = 0"), ("GoogLeNet + def-pooling", "G + def"),
         ("Def-pooling + контекст", "Def + конт."), ("Ансамбль + контекст", "Анс. + конт."),
         ("Def-pooling, hinge", "Def, hinge"), ("Def-pooling, P = 0", "Def, P = 0"), ("Без def-pooling", "Без def"),
         (": гілка частин (P = 0 − без)", ": частини"), (": навчувані штрафи (def − P = 0)", ": штрафи"),
         (": разом (def − без)", ": разом"), ("Def-pooling", "Def")]
for c in cells:
    if c.cell_type != "code" or not (c.source.startswith("names = list(results)") or c.source.startswith("ABLATIONS = {")):
        continue
    for o in c.outputs:
        if o.output_type == "execute_result":
            for key in ("text/html", "text/plain"):
                if key in o.data:
                    text = o.data[key]
                    for long, short in SHORT:
                        text = text.replace(f">{long}<", f">{short}<") if key == "text/html" else text.replace(long, short)
                        if key == "text/html":
                            text = text.replace(f">AlexNet{long}<", f">AlexNet{short}<").replace(f">GoogLeNet{long}<", f">GoogLeNet{short}<")
                    o.data[key] = text

# Списки в markdown без порожнього рядка перед ними pandoc склеює з абзацом.
for c in cells:
    if c.cell_type == "markdown":
        lines, out = c.source.split("\n"), []
        for line in lines:
            if line.startswith("- ") and out and out[-1].strip() and not out[-1].startswith(("- ", "  ")):
                out.append("")
            out.append(line)
        c.source = "\n".join(out)

# 3. Аналіз помилок — після таблиць mAP і абляції.
err_md = next(i for i, c in enumerate(cells) if c.cell_type == "markdown" and c.source.startswith("## Аналіз помилок"))
err_block = cells[err_md:err_md + 2]
del cells[err_md:err_md + 2]
after_ablation = next(i for i, c in enumerate(cells) if c.cell_type == "code" and c.source.startswith("ABLATIONS = {")) + 1
cells[after_ablation:after_ablation] = err_block

# 4. Тема і мета, схема архітектури.
cells.insert(0, md("Тема. Детекція об'єктів на зображеннях. Архітектура DeepID-Net із деформаційним пулінгом (def-pooling).\n\n"
                   "Мета. Реалізувати R-CNN-подібний детектор DeepID-Net (Ouyang et al., CVPR 2015), навчити його на PASCAL VOC "
                   "і експериментально з'ясувати, що дає шар def-pooling порівняно з такою самою мережею без нього."))
cells.insert(2, md("""## Архітектура

![Схема детектора DeepID-Net у цій реалізації](architecture.png)

Детектор працює як R-CNN: на зображенні спершу шукаються кандидати в об'єкти (пропозиції), окрема мережа відкидає
очевидний фон, а кожен бокс, що лишився, вирізається з контекстом, масштабується до 227×227 і окремо проходить через мережу.

Ознаки основи (AlexNet або GoogLeNet) йдуть двома гілками. Перша — звичайна голова класифікатора ImageNet (`fc6–fc7` або
глобальне усереднення). Друга — внесок DeepID-Net: 96 фільтрів частин розміром 3×3, 5×5 і 7×7, після яких стоїть шар
def-pooling. Для кожної позиції він шукає найкраще місце частини у вікні ±2 клітинки, але штрафує зміщення за навчуваною
таблицею P. Якщо P = 0, def-pooling перетворюється на звичайний max-pooling, тому модель «Def-pooling, P = 0» — це контроль,
який відокремлює внесок навчуваної деформації від внеску самої гілки частин.

Вектори обох гілок конкатенуються й подаються на дві лінійні голови: класифікацію (20 класів і фон) і регресію боксів.
Після NMS оцінки детекцій можна уточнити контекстом сцени (SVM) і усереднити кілька моделей в ансамбль."""))

# 5. Додатковий аналіз, обмеження, висновки — в кінці, перед службовою клітинкою зі статистикою.
tail = [
    md("""## Додатковий аналіз

### Деформовні та жорсткі об'єкти

Стаття пояснює користь def-pooling тим, що частини деформовних об'єктів (тварин, людей) зміщуються одна відносно одної.
Якщо так, приріст AP на таких класах мав би бути більшим, ніж на жорстких (транспорт, меблі, предмети).

![Приріст AP від def-pooling на деформовних і жорстких класах](deformable_vs_rigid.png)

""" + read_md("deformable_vs_rigid") + """

Різниці між групами немає на жодній основі: def-pooling однаково допомагає і тваринам, і, наприклад, потягам чи човнам."""),
    md("""### Що бачать частини

На прикладах із тестового набору видно відгук двох найсильніших фільтрів частин і зміщення, які обрав def-pooling.
Частини реагують на осмислені фрагменти (морда, голова, тулуб, вуха), а стрілки сходяться до піку відгуку — так само,
як працював би звичайний max-pooling.

![Відгук частин і зміщення def-pooling](part_responses.png)"""),
    md("""### Усі штрафи деформації

![Розподіл штрафів, залежність від зміщення і вибрані зміщення](penalties_all.png)

""" + read_md("penalties_all") + """

Майже всі штрафи близькі до нуля, а їх середнє лише ледь зростає з відстанню. Частини вільно зміщуються в межах ±2 клітинки,
на місці лишається менше 4% активних частин. Тобто навчання не сформувало помітної «пружини», яка тримала б частину біля
очікуваного місця."""),
    md("""### Порівняння зі статтею

![Наші результати поруч із результатами статті](paper_comparison.png)

""" + read_md("paper_comparison")),
    md("""## Обмеження

- **Одне зерно генератора випадкових чисел.** Кожна модель навчалася один раз, тому різниці до ~1 пункта mAP не можна
  відрізнити від шуму. Це стосується насамперед порівняння «Def-pooling» проти «Def-pooling, P = 0» (−0,1 і +0,1 пункта):
  коректно казати, що навчувані штрафи не дали помітного приросту, а не що їхній внесок точно нульовий.
- **Немає претренування на рівні об'єктів.** У статті основи спершу дотреновувалися на вирізаних об'єктах ImageNet
  (+2,6 пункта mAP на ILSVRC); ваги авторів більше недоступні, тож використано ваги torchvision, навчені на цілих зображеннях.
- **Інший датасет.** Замість ILSVRC 2014 DET (200 класів) — PASCAL VOC (20 класів), навчання на VOC 2007 train + VOC 2012
  trainval. Абсолютні числа зі статтею напряму не порівнюються.
- **Інші основи.** AlexNet і GoogLeNet із torchvision замість Clarifai та Overfeat; GoogLeNet дотреновується лише від
  inception4e, а модель відсіювання боксів власна, а не R-CNN авторів."""),
    md("""## Висновки

1. Детектор DeepID-Net реалізовано повністю: пропозиції Selective Search і EdgeBoxes, відсіювання боксів, дві гілки з
   def-pooling, контекст і ансамбль. На VOC 2007 test найкраща окрема модель (GoogLeNet + def-pooling) дає 67,5% mAP,
   ансамбль — 68,8%.
2. Гілка частин дає великий і стабільний приріст: +4,4 пункта mAP на AlexNet і +10,5 на GoogLeNet, причому на обох основах
   покращуються всі 20 класів.
3. Навчувані штрафи деформації понад це помітного приросту не дали (−0,1 і +0,1 пункта): штрафи лишилися близькими до нуля,
   і шар фактично працює як max-pooling. Тож користь дає сама гілка частин, а не модель деформації.
4. Аналіз помилок показує, що саме виправляє гілка частин: частка помилок локалізації серед найвпевненіших детекцій
   падає з 26% до 20% на AlexNet і з 31% до 17% на GoogLeNet, а плутанина класів і хибні спрацювання на фоні не зменшуються.
   Ймовірне пояснення — гілка зберігає просторову карту ознак, якої в GoogLeNet після глобального усереднення немає.
5. Гіпотеза про особливу користь def-pooling для деформовних об'єктів не підтвердилася: приріст на тваринах і людях такий
   самий, як на жорстких класах.
6. Контекст сцени через SVM знижує mAP на 0,7–0,9 пункта, бінарні hinge-втрати гірші за softmax на 3,6 пункта, а ансамбль
   додає 1,3 пункта до найкращої окремої моделі."""),
]
cells.extend(tail)

nbf.write(nb, os.path.join(HERE, "report.ipynb"))
print("cells:", len(cells))

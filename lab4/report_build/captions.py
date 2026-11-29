"""Нумеровані підписи в готовому звіті: «Рисунок N – …» під рисунками і «Таблиця N – …» над таблицями.

python captions.py IN.docx OUT.docx

Рисунки й таблиці титульної сторінки (до рядка «Львів – …») не рахуються. Підписи йдуть по порядку зі списків нижче,
тож якщо в звіті додати або прибрати рисунок чи таблицю, списки треба поправити: скрипт перевіряє, що кількість збігається.
"""
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm
from docx.text.paragraph import Paragraph

FIGURES = [
    "Схема детектора DeepID-Net у цій реалізації",
    "Криві втрат під час навчання (ковзне середнє за 200 ітерацій)",
    "mAP моделей на VOC 2007 test",
    "Зміна AP по класах від гілки частин і від навчуваних штрафів",
    "Типи помилок серед найвпевненіших детекцій",
    "Приклади детекцій ансамблю з контекстом на VOC 2007 test",
    "Приріст AP від def-pooling на деформовних і жорстких класах",
    "Відгук частин і зміщення def-pooling на прикладах із тестового набору",
    "Розподіл штрафів, залежність від зміщення і вибрані зміщення",
    "Наші результати поруч із результатами статті",
]
TABLES = [
    "Відмінності реалізації від статті",
    "AP по класах, mAP і медіанний AP на VOC 2007 test",
    "Зміна AP по класах, пункти",
    "Частки типів помилок серед найвпевненіших детекцій, %",
    "Приріст AP від def-pooling на деформовних і жорстких класах, пункти",
    "Статистика навчених штрафів деформації",
    "mAP на VOC 2007 test: стаття і наша реалізація",
    "Внесок компонентів у статті й у нашій реалізації, пункти",
]


def style_id(el):
    p_pr = el.find(qn("w:pPr"))
    p_style = p_pr.find(qn("w:pStyle")) if p_pr is not None else None
    return p_style.get(qn("w:val")) if p_style is not None else None


def text_of(el):
    return "".join(t.text or "" for t in el.iter(qn("w:t")))


def set_text(par, text):
    for r in list(par.runs):
        r._r.getparent().remove(r._r)
    par.add_run(text)


def new_caption(doc, parent, style, text):
    par = Paragraph(OxmlElement("w:p"), parent)
    par.style = doc.styles[style]
    par.paragraph_format.keep_with_next = style == "Table Caption"   # підпис таблиці не відривається від неї
    par.add_run(text)
    return par


def main(src, dst):
    doc = Document(src)
    body = doc.element.body
    items = list(body)
    title_end = next(i for i, el in enumerate(items) if el.tag == qn("w:p") and text_of(el).strip().startswith("Львів"))
    items = items[title_end + 1:]
    images = [el for el in items if el.tag == qn("w:p") and el.findall(".//" + qn("w:drawing"))]
    tables = [el for el in items if el.tag == qn("w:tbl")]
    if len(images) != len(FIGURES) or len(tables) != len(TABLES):
        sys.exit(f"у звіті {len(images)} рисунків і {len(tables)} таблиць, а підписів {len(FIGURES)} і {len(TABLES)}")

    for n, (el, text) in enumerate(zip(images, FIGURES), 1):
        image = Paragraph(el, doc._body)
        image.alignment = WD_ALIGN_PARAGRAPH.CENTER
        image.paragraph_format.first_line_indent = Cm(0)
        image.paragraph_format.keep_with_next = True                    # рисунок не відривається від підпису
        caption = f"Рисунок {n} – {text}"
        nxt = el.getnext()
        if nxt is not None and nxt.tag == qn("w:p") and style_id(nxt) == "ImageCaption":
            set_text(Paragraph(nxt, doc._body), caption)                      # підпис Pandoc з alt-тексту: лише нумеруємо
        else:
            el.addnext(new_caption(doc, doc._body, "Image Caption", caption)._p)

    for n, (el, text) in enumerate(zip(tables, TABLES), 1):
        el.addprevious(new_caption(doc, doc._body, "Table Caption", f"Таблиця {n} – {text}")._p)

    doc.save(dst)
    print(f"saved {dst}: {len(images)} рисунків, {len(tables)} таблиць")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

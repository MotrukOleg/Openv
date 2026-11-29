"""Put the user's title page in front of a Quarto-rendered body.

python title_page.py BODY.docx OUT.docx --work "Лабораторна робота №3" --discipline "Машинне навчання"
       --teacher "Торська Роксана" [--year 2026] [--student "Мотрук Олег"] [--group ШІ-24] [--template sample.docx]
With --template the title page comes from the user's template (keeps the logo);
without it an equivalent page is built from scratch (no logo).
"""
import argparse, datetime
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH as A, WD_BREAK
from docxcompose.composer import Composer

p = argparse.ArgumentParser()
p.add_argument("body"); p.add_argument("out")
p.add_argument("--template")
p.add_argument("--work", required=True)
p.add_argument("--discipline", required=True)
p.add_argument("--teacher", required=True)
p.add_argument("--student", default="Мотрук Олег")
p.add_argument("--group", default="ШІ-24")
p.add_argument("--year", default=str(datetime.date.today().year))
a = p.parse_args()

def set_text(par, text):
    """Replace a paragraph's text, keeping the formatting of its first run."""
    runs = par.runs
    runs[0].text = text
    for r in runs[1:]:
        r._r.getparent().remove(r._r)

def from_template(path):
    d = Document(path)
    pars = d.paragraphs
    end = next(i for i, x in enumerate(pars) if x.text.strip().startswith("Львів"))
    work_done = False
    for i, x in enumerate(pars[:end + 1]):
        t, s = x.text, x.text.strip()
        prev = pars[i - 1].text if i else ""
        lead = t[: len(t) - len(t.lstrip())]          # keep the tabs/spaces that position the text
        if not work_done and s.startswith(("Лабораторна робота", "Практична", "Курсова", "Розрахунков")):
            set_text(x, a.work); work_done = True
        elif s.startswith("«"):
            set_text(x, f"«{a.discipline}»")
        elif "студент групи" in t:
            set_text(x, lead + f"студент групи {a.group}")
        elif s and "студент групи" in prev:
            set_text(x, lead + a.student)
        elif s and "Викладач:" in prev:
            set_text(x, lead + a.teacher)
        elif s.startswith("Львів"):
            set_text(x, f"Львів – {a.year} р.")
    body = d.element.body
    last = pars[end]._p
    for el in list(body)[list(body).index(last) + 1:]:   # drop the template's sample lab text
        if not el.tag.endswith("sectPr"):
            body.remove(el)
    pars[end].add_run().add_break(WD_BREAK.PAGE)
    return d

def from_scratch(ref_body):
    d = Document(ref_body)                      # reuse the body's styles and page setup
    body = d.element.body
    for el in list(body):
        if not el.tag.endswith("sectPr"):
            body.remove(el)
    def line(text="", bold=False, size=14, align=A.CENTER, spacing=1.0):
        par = d.add_paragraph(); par.alignment = align
        par.paragraph_format.line_spacing = spacing; par.paragraph_format.space_after = Pt(0)
        par.paragraph_format.first_line_indent = Cm(0)
        r = par.add_run(text); r.bold, r.font.size, r.font.name = bold, Pt(size), "Times New Roman"
        return par
    line("МІНІСТЕРСТВО ОСВІТИ І НАУКИ УКРАЇНИ", True)
    line("НАЦІОНАЛЬНИЙ УНІВЕРСИТЕТ “ЛЬВІВСЬКА ПОЛІТЕХНІКА”", True)
    line(); line("Кафедра систем штучного інтелекту", True)
    for _ in range(8): line()
    line(a.work, True, 20, spacing=1.5); line("з дисципліни", spacing=1.5); line(f"«{a.discipline}»", spacing=1.5)
    for _ in range(4): line()
    for t in ("Виконав:", f"студент групи {a.group}", a.student, "", "Викладач:", a.teacher):
        par = line(t, align=A.LEFT); par.paragraph_format.left_indent = Cm(11)
    for _ in range(6): line()
    line(f"Львів – {a.year} р.").add_run().add_break(WD_BREAK.PAGE)
    return d

title = from_template(a.template) if a.template else from_scratch(a.body)
# Основою беремо тіло звіту, щоб його стилі (Times New Roman 14 з reference.docx) не перекрилися стилями шаблону титулки.
c = Composer(Document(a.body))
c.insert(0, title)
c.save(a.out)
print("saved", a.out)

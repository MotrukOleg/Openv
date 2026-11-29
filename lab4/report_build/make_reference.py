"""Build a Quarto/Pandoc reference.docx matching the user's lab-report formatting."""
import subprocess, sys
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH as A
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

out = sys.argv[1] if len(sys.argv) > 1 else "reference.docx"
subprocess.run(["quarto", "pandoc", "-o", out, "--print-default-data-file", "reference.docx"], check=True)
d = Document(out)

def style(name, size=14, bold=None, italic=False, mono=False, align=None, after=None, before=None):
    try:
        st = d.styles[name]
    except KeyError:
        return
    face = "Courier New" if mono else "Times New Roman"
    f = st.font
    f.size, f.italic, f.color.rgb = Pt(size), italic, RGBColor(0, 0, 0)
    if bold is not None:
        f.bold = bold
    rf = st.element.get_or_add_rPr().get_or_add_rFonts()
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        rf.attrib.pop(qn(a), None)          # theme fonts would override Times New Roman
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), face)
    if hasattr(st, "paragraph_format"):
        pf = st.paragraph_format
        pf.line_spacing = 1.0
        if align is not None: pf.alignment = align
        if after is not None: pf.space_after = Pt(after)
        if before is not None: pf.space_before = Pt(before)

# Pandoc only creates the code paragraph style on the fly; define it so it isn't justified like Normal.
if "Source Code" not in [x.name for x in d.styles]:
    sc = d.styles.add_style("Source Code", WD_STYLE_TYPE.PARAGRAPH)
    sc.base_style = d.styles["Normal"]
    sc.paragraph_format.keep_together = True
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), "F2F2F2")
    sc.element.get_or_add_pPr().append(shd)       # light grey background behind code

for n in ("Normal", "Body Text", "First Paragraph", "Compact"):
    style(n, align=A.JUSTIFY, after=6, before=0)
style("Compact", size=11, align=A.LEFT, after=0)   # Compact — стиль клітинок таблиць: 11 пт, щоб широкі таблиці влізли
style("Title", bold=False, align=A.CENTER, after=6, before=0)
for n in ("Subtitle", "Author", "Date"):
    style(n, align=A.CENTER, after=0)
style("Heading 1", bold=True, align=A.CENTER, before=12, after=6)
for n in ("Heading 2", "Heading 3", "Heading 4"):
    style(n, bold=True, align=A.LEFT, before=12, after=6)
style("Source Code", size=11, mono=True, align=A.LEFT, after=6)
style("Verbatim Char", size=11, mono=True)
style("Image Caption", size=12, align=A.CENTER)
style("Table Caption", size=12, align=A.LEFT)

for s in d.sections:
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin, s.right_margin = Cm(2.5), Cm(1.5)
    s.top_margin, s.bottom_margin = Cm(1.5), Cm(1.5)
d.save(out)
print("reference doc:", out)

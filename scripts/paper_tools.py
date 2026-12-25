"""Helpers that edit the course's Word template while keeping its formatting."""
import copy

from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.table import Table
from docx.text.paragraph import Paragraph

COLUMN_CM = 8.75


class Paper:
    def __init__(self, doc):
        self.doc = doc

    def find(self, start):
        for p in self.doc.paragraphs:
            if p.text.strip().startswith(start):
                return p
        raise KeyError(start)

    def drop(self, item):
        item._element.getparent().remove(item._element)

    def after(self, item, like=None):
        """New paragraph after item, formatted like another paragraph."""
        p = OxmlElement("w:p")
        if like is not None and like._p.pPr is not None:
            p.append(copy.deepcopy(like._p.pPr))
        item._element.addnext(p)
        return Paragraph(p, self.doc._body)

    def note(self, item, lines):
        """Replace a template instruction with highlighted notes to write from."""
        for r in list(item.runs):
            r._element.getparent().remove(r._element)
        last = item
        for i, line in enumerate(lines):
            p = item if i == 0 else self.after(last, item)
            run = p.add_run(("WRITE THIS IN YOUR OWN WORDS. " if i == 0 else "") + line)
            run.font.highlight_color = WD_COLOR_INDEX.YELLOW
            last = p
        return last

    def text(self, item, value):
        first, *rest = item.runs
        first.text = value
        for r in rest:
            r._element.getparent().remove(r._element)

    def caption(self, item, lines, small_caps):
        """Table (small caps, above) or figure (below) caption lines at 8 pt."""
        for line in lines:
            item = self.after(item)
            run = item.add_run(line)
            run.font.size, run.font.small_caps = Pt(8), small_caps
            f = item.paragraph_format
            if small_caps:
                item.alignment, f.keep_with_next = WD_ALIGN_PARAGRAPH.CENTER, True
                f.space_before = Pt(8 if line.startswith("TABLE") else 0)
                f.space_after = Pt(0 if line.startswith("TABLE") else 4)
            else:
                item.alignment, f.space_after = WD_ALIGN_PARAGRAPH.JUSTIFY, Pt(8)
        return item

    def table(self, item, number, title, rows, widths):
        """Three-rule table: lines above and below the header and at the bottom."""
        item = self.caption(item, [f"TABLE {number}", title], True)
        t = self.doc.add_table(len(rows), len(rows[0]))
        t.alignment, t.autofit = 1, False
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                cell = t.cell(i, j)
                cell.width = Cm(widths[j])
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = i < len(rows) - 1
                run = p.add_run(str(value))
                run.font.size, run.bold = Pt(8), i == 0
                borders = OxmlElement("w:tcBorders")
                for side, on in (("top", i == 0), ("bottom", i in (0, len(rows) - 1))):
                    if on:
                        line = OxmlElement(f"w:{side}")
                        for k, v in (("val", "single"), ("sz", "4"), ("color", "000000")):
                            line.set(qn(f"w:{k}"), v)
                        borders.append(line)
                cell._tc.get_or_add_tcPr().append(borders)
        item._element.addnext(t._element)
        end = self.after(t)
        end.paragraph_format.space_after = Pt(4)
        return end

    def figure(self, item, path, caption, alt):
        p = self.after(item)
        p.alignment, p.paragraph_format.keep_with_next = WD_ALIGN_PARAGRAPH.CENTER, True
        p.paragraph_format.space_before = Pt(6)
        shape = p.add_run().add_picture(str(path), width=Cm(COLUMN_CM - 0.15))
        shape._inline.docPr.set("descr", alt)
        return self.caption(p, [caption], False)

    def following(self, item, kind):
        """Next table (or paragraph) element after item."""
        e = item._element.getnext()
        while e is not None and e.tag != qn(f"w:{kind}"):
            e = e.getnext()
        return Table(e, self.doc._body) if kind == "tbl" else Paragraph(e, self.doc._body)

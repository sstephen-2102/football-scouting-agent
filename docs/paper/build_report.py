"""Build docs/paper/FULL_REPORT.docx from FULL_REPORT.md with APA 7 formatting.

Needs pandoc on the PATH and python-docx (`pip install python-docx`). Neither is a runtime
dependency of the project. Run from the repository root:

    python docs/paper/build_report.py
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs" / "paper" / "FULL_REPORT.md"
OUTPUT = ROOT / "docs" / "paper" / "FULL_REPORT.docx"
FONT = "Times New Roman"


def _font(style, size: float = 12, bold=None, italic=None, name: str = FONT) -> None:
    style.font.name = name
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = italic
    style.font.color.rgb = None
    properties = style.element.get_or_add_rPr()
    fonts = properties.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        properties.append(fonts)
    for attribute in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(attribute), name)
    for attribute in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if fonts.get(qn(attribute)) is not None:
            del fonts.attrib[qn(attribute)]


def _paragraph(style, spacing: float, first_line=None, left=None, alignment=None) -> None:
    fmt = style.paragraph_format
    fmt.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    fmt.line_spacing = spacing
    fmt.space_before = Pt(0)
    fmt.space_after = Pt(0)
    fmt.first_line_indent = first_line
    if left is not None:
        fmt.left_indent = left
    if alignment is not None:
        fmt.alignment = alignment


def make_reference(path: Path) -> None:
    """Write a pandoc reference document carrying the APA styles."""
    default = subprocess.run(
        ["pandoc", "-o", str(path), "--print-default-data-file", "reference.docx"], check=True
    )
    assert default.returncode == 0
    document = Document(path)
    styles = document.styles

    for name in ("Normal", "Body Text", "First Paragraph", "Compact"):
        _font(styles[name], 12 if name != "Compact" else 10)
    for name in ("Body Text", "First Paragraph"):
        _paragraph(styles[name], 2.0, first_line=Inches(0.5), alignment=WD_ALIGN_PARAGRAPH.LEFT)
    _paragraph(styles["Normal"], 2.0)
    _paragraph(styles["Compact"], 1.0, alignment=WD_ALIGN_PARAGRAPH.LEFT)

    headings = {
        "Heading 1": (WD_ALIGN_PARAGRAPH.CENTER, True, False),
        "Heading 2": (WD_ALIGN_PARAGRAPH.LEFT, True, False),
        "Heading 3": (WD_ALIGN_PARAGRAPH.LEFT, True, True),
    }
    for name, (alignment, bold, italic) in headings.items():
        _font(styles[name], 12, bold=bold, italic=italic)
        _paragraph(styles[name], 2.0, alignment=alignment)
        styles[name].paragraph_format.keep_with_next = True

    custom = {
        "Title Page": (WD_ALIGN_PARAGRAPH.CENTER, None),
        "Abstract Heading": (WD_ALIGN_PARAGRAPH.CENTER, True),
        "Title Heading": (WD_ALIGN_PARAGRAPH.CENTER, True),
        "Reference": (WD_ALIGN_PARAGRAPH.LEFT, None),
    }
    for name, (alignment, bold) in custom.items():
        if name not in [s.name for s in styles]:
            styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        style = styles[name]
        style.base_style = styles["Normal"]
        _font(style, 12, bold=bold)
        _paragraph(style, 2.0, alignment=alignment)
    styles["Title Page"].paragraph_format.space_before = Pt(0)
    reference = styles["Reference"].paragraph_format
    reference.left_indent = Inches(0.5)
    reference.first_line_indent = Inches(-0.5)

    code = styles["Source Code"] if "Source Code" in [s.name for s in styles] else None
    if code is not None:
        _font(code, 9, name="Courier New")
        _paragraph(code, 1.0)

    for section in document.sections:
        section.left_margin = section.right_margin = Inches(1)
        section.top_margin = section.bottom_margin = Inches(1)
    document.save(path)


def _page_number(section) -> None:
    paragraph = section.header.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run()
    run.font.name = FONT
    run.font.size = Pt(12)
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), kind)
        else:
            element = OxmlElement("w:instrText")
            element.set(qn("xml:space"), "preserve")
            element.text = text
        run._r.append(element)


def _table_rules(table) -> None:
    """APA tables: a rule above and below the header row and below the last row, no verticals."""
    properties = table._tbl.tblPr
    for old in properties.findall(qn("w:tblBorders")):
        properties.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "8")
        element.set(qn("w:color"), "000000")
        borders.append(element)
    properties.append(borders)
    for cell in table.rows[0].cells:
        cell_properties = cell._tc.get_or_add_tcPr()
        cell_borders = OxmlElement("w:tcBorders")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "6")
        bottom.set(qn("w:color"), "000000")
        cell_borders.append(bottom)
        cell_properties.append(cell_borders)
    for paragraph in (p for row in table.rows for cell in row.cells for p in cell.paragraphs):
        for run in paragraph.runs:
            run.font.bold = False
    for cell in table.rows[0].cells:
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.font.bold = False


def polish(path: Path) -> None:
    document = Document(path)
    for section in document.sections:
        _page_number(section)
    for table in document.tables:
        _table_rules(table)

    paragraphs = document.paragraphs
    label = re.compile(r"^(Table|Figure) \d+$")
    for index, paragraph in enumerate(paragraphs):
        text = paragraph.text.strip()
        if label.match(text):
            for target in (paragraph, paragraphs[index + 1]):
                target.paragraph_format.first_line_indent = Inches(0)
                target.paragraph_format.keep_with_next = True
            for run in paragraph.runs:
                run.font.bold = True
        elif text.startswith("Note.") and paragraph.runs:
            paragraph.paragraph_format.first_line_indent = Inches(0)
            paragraph.paragraph_format.line_spacing = 1.0
            paragraph.paragraph_format.space_after = Pt(12)
        if paragraph._p.xpath(".//w:drawing"):
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.first_line_indent = Inches(0)
            paragraph.paragraph_format.line_spacing = 1.0
            paragraph.paragraph_format.space_after = Pt(12)
    _contents(document)
    document.save(path)


def _field(paragraph, instruction: str, first_text: str, begin: bool, end: bool) -> None:
    """Write a complex field into one paragraph: optional begin, the instruction, result text, optional end."""
    if begin:
        run = paragraph.add_run()
        element = OxmlElement("w:fldChar")
        element.set(qn("w:fldCharType"), "begin")
        element.set(qn("w:dirty"), "true")
        run._r.append(element)
        run = paragraph.add_run()
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = instruction
        run._r.append(instr)
        run = paragraph.add_run()
        element = OxmlElement("w:fldChar")
        element.set(qn("w:fldCharType"), "separate")
        run._r.append(element)
    paragraph.add_run(first_text)
    if end:
        run = paragraph.add_run()
        element = OxmlElement("w:fldChar")
        element.set(qn("w:fldCharType"), "end")
        run._r.append(element)


def _contents(document) -> None:
    """Insert a Contents page (a Word TOC field) before the body title.

    The field is marked dirty and the document asks Word to update fields on open, so the
    page numbers are filled in by Word. The entries shown before the update are the section
    names, so the list is readable in viewers that do not update fields.
    """
    anchor = next(p for p in document.paragraphs if p.style.name == "Title Heading")
    headings = [p.text for p in document.paragraphs if p.style.name == "Heading 1"]
    if not headings:
        return

    heading = anchor.insert_paragraph_before("Contents", style="Abstract Heading")
    heading.paragraph_format.space_after = Pt(12)
    entries = []
    for text in headings:
        entry = anchor.insert_paragraph_before(style="Compact")
        entry.paragraph_format.space_after = Pt(8)
        entry.paragraph_format.line_spacing = 1.15
        entries.append((entry, text))
    for index, (entry, text) in enumerate(entries):
        _field(
            entry,
            ' TOC \\o "1-1" \\h \\z \\u ',
            text,
            begin=index == 0,
            end=index == len(entries) - 1,
        )
    anchor.insert_paragraph_before().add_run().add_break(WD_BREAK.PAGE)

    settings = document.settings.element
    update = OxmlElement("w:updateFields")
    update.set(qn("w:val"), "true")
    settings.append(update)


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        reference = Path(folder) / "reference.docx"
        make_reference(reference)
        subprocess.run(
            [
                "pandoc",
                str(SOURCE),
                "--from=markdown+smart",
                "--resource-path=" + str(ROOT),
                "--reference-doc=" + str(reference),
                "-o",
                str(OUTPUT),
            ],
            check=True,
            cwd=ROOT,
        )
    polish(OUTPUT)
    print(f"wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

# Turns REPORT.md into REPORT.docx (handles headings, lists, tables, pictures, bold/italic/code).
# Run:  python scripts/make_docx.py
import os, re, sys

from docx import Document
from docx.shared import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = sys.argv[1] if len(sys.argv) > 1 else 'REPORT'
lines = open(f'{ROOT}/{NAME}.md', encoding='utf-8').read().split('\n')

doc = Document()
doc.styles['Normal'].font.name = 'Calibri'
doc.styles['Normal'].font.size = Pt(10.5)
for s in doc.sections:
    s.left_margin = s.right_margin = Inches(0.8)

TOKEN = re.compile(r'(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`)')


def add_text(par, text, bold=False):
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith('**'):
            par.add_run(part[2:-2]).bold = True
        elif part.startswith('`'):
            par.add_run(part[1:-1]).font.name = 'Consolas'
        elif part.startswith('*'):
            par.add_run(part[1:-1]).italic = True
        else:
            par.add_run(part).bold = bold


def restart_numbering(par):
    """Start a new numbered list at 1 and return its id."""
    numbering = doc.part.numbering_part.element
    base = doc.styles['List Number'].element.pPr.numPr.numId.val
    abstract = numbering.num_having_numId(base).abstractNumId.val
    num = numbering.add_num(abstract)
    num.add_lvlOverride(ilvl=0).add_startOverride(1)
    return num.numId


list_id = None
i = 0
while i < len(lines):
    line = lines[i]
    if line.startswith('```'):
        i += 1
        block = []
        while not lines[i].startswith('```'):
            block.append(lines[i])
            i += 1
        run = doc.add_paragraph().add_run('\n'.join(block))
        run.font.name = 'Consolas'
        run.font.size = Pt(9)
        i += 1
        continue
    if line.startswith('|'):
        rows = []
        while i < len(lines) and lines[i].startswith('|'):
            cells = [c.strip() for c in lines[i].strip().strip('|').split('|')]
            if not all(set(c) <= set('-: ') for c in cells):
                rows.append(cells)
            i += 1
        table = doc.add_table(rows=len(rows), cols=len(rows[0]))
        table.style = 'Light Grid Accent 1'
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                par = table.cell(r, c).paragraphs[0]
                add_text(par, value)
                for run in par.runs:
                    run.font.size = Pt(9)
        doc.add_paragraph()
        continue
    picture = re.match(r'!\[(.*?)\]\((.*?)\)', line)
    if picture:
        doc.add_picture(f'{ROOT}/{picture.group(2)}', width=Inches(5.8))
    elif line.startswith('### '):
        doc.add_heading(line[4:], 2)
    elif line.startswith('## '):
        doc.add_heading(line[3:], 1)
    elif line.startswith('# '):
        doc.add_heading(line[2:], 0)
    elif line.startswith('- '):
        add_text(doc.add_paragraph(style='List Bullet'), line[2:])
    elif re.match(r'\d+\. ', line):
        par = doc.add_paragraph(style='List Number')
        if line.startswith('1. ') or list_id is None:
            list_id = restart_numbering(par)
        props = par._p.get_or_add_pPr().get_or_add_numPr()
        props.get_or_add_ilvl().val = 0
        props.get_or_add_numId().val = list_id
        add_text(par, re.sub(r'^\d+\. ', '', line))
    elif line.strip():
        add_text(doc.add_paragraph(), line)
    i += 1

doc.save(f'{ROOT}/{NAME}.docx')
print('wrote', f'{ROOT}/{NAME}.docx')

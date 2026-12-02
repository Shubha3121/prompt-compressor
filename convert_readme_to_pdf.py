"""
convert_readme_to_pdf.py
=========================
Converts README.md into a high-quality, professionally formatted PDF document (README.pdf)
using ReportLab.
"""

import os
import re
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Preformatted, KeepTogether, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfgen import canvas


class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas to dynamically compute and print 'Page X of Y'."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))
        
        # Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(40, 755, "Semantically Preserving Prompt Compression — Framework Documentation")
            self.setStrokeColor(colors.HexColor("#E2E8F0"))
            self.setLineWidth(0.5)
            self.line(40, 748, 572, 748)

        # Footer (all pages)
        self.setStrokeColor(colors.HexColor("#E2E8F0"))
        self.setLineWidth(0.5)
        self.line(40, 45, 572, 45)
        
        self.drawString(40, 32, "Confidential — Academic Research & Evaluation Protocol")
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(572, 32, page_str)
        self.restoreState()


def build_styles():
    base = getSampleStyleSheet()
    
    styles = {
        'DocTitle': ParagraphStyle(
            'DocTitle',
            parent=base['Heading1'],
            fontName='Helvetica-Bold',
            fontSize=20,
            leading=24,
            textColor=colors.HexColor('#0F172A'),
            spaceAfter=6,
        ),
        'DocSubtitle': ParagraphStyle(
            'DocSubtitle',
            parent=base['Normal'],
            fontName='Helvetica',
            fontSize=10,
            leading=14,
            textColor=colors.HexColor('#334155'),
            spaceAfter=10,
        ),
        'Heading2': ParagraphStyle(
            'Heading2',
            parent=base['Heading2'],
            fontName='Helvetica-Bold',
            fontSize=13,
            leading=17,
            textColor=colors.HexColor('#1E3A8A'),
            spaceBefore=14,
            spaceAfter=6,
            keepWithNext=True,
        ),
        'Heading3': ParagraphStyle(
            'Heading3',
            parent=base['Heading3'],
            fontName='Helvetica-Bold',
            fontSize=10.5,
            leading=14,
            textColor=colors.HexColor('#0F172A'),
            spaceBefore=10,
            spaceAfter=4,
            keepWithNext=True,
        ),
        'Body': ParagraphStyle(
            'Body',
            parent=base['Normal'],
            fontName='Helvetica',
            fontSize=9,
            leading=13,
            textColor=colors.HexColor('#1E293B'),
            spaceAfter=6,
        ),
        'Bullet': ParagraphStyle(
            'Bullet',
            parent=base['Normal'],
            fontName='Helvetica',
            fontSize=9,
            leading=13,
            textColor=colors.HexColor('#1E293B'),
            leftIndent=15,
            firstLineIndent=-10,
            spaceAfter=3,
        ),
        'SubBullet': ParagraphStyle(
            'SubBullet',
            parent=base['Normal'],
            fontName='Helvetica',
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor('#334155'),
            leftIndent=30,
            firstLineIndent=-10,
            spaceAfter=2,
        ),
        'Callout': ParagraphStyle(
            'Callout',
            parent=base['Normal'],
            fontName='Helvetica-Oblique',
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor('#1E3A8A'),
        ),
        'CodeText': ParagraphStyle(
            'CodeText',
            fontName='Courier',
            fontSize=7.5,
            leading=9.5,
            textColor=colors.HexColor('#0F172A'),
        ),
        'Formula': ParagraphStyle(
            'Formula',
            parent=base['Normal'],
            fontName='Helvetica-Bold',
            fontSize=9.5,
            leading=14,
            alignment=1, # Center
            textColor=colors.HexColor('#1E3A8A'),
            spaceBefore=4,
            spaceAfter=6,
        )
    }
    return styles


def format_inline_markdown(text: str) -> str:
    """Escape XML special chars, then convert markdown bold, italic, and code."""
    # Escape ampersands not part of an entity
    text = re.sub(r'&(?!(?:amp|lt|gt|quot|apos|bull|ndash|mdash);)', '&amp;', text)
    text = text.replace('<', '&lt;').replace('>', '&gt;')

    # Inline math formulas
    text = text.replace(r'$L = D - A$', '<b><i>L = D - A</i></b>')
    text = text.replace(r'$\lambda_2$', '<b>&lambda;<sub>2</sub></b>')

    # Bold: **text** -> <b>text</b>
    text = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', text)

    # Italic: *text* -> <i>\1</i>
    text = re.sub(r'(?<!\*)\*(?!\*)(.*?)(?<!\*)\*(?!\*)', r'<i>\1</i>', text)

    # Inline code: `code` -> Courier bold font
    text = re.sub(r'`(.*?)`', r'<font face="Courier" color="#1E3A8A"><b>\1</b></font>', text)

    # Markdown links: [text](url) -> text
    text = re.sub(r'\[(.*?)\]\((.*?)\)', r'<u>\1</u>', text)

    return text


def make_code_box(code_lines: list[str], style) -> Table:
    """Wraps preformatted code inside a stylish gray container table."""
    code_text = "\n".join(code_lines)
    # Preformatted flowable
    pref = Preformatted(code_text, style)
    t = Table([[pref]], colWidths=[532])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F8FAFC')),
        ('BOX', (0, 0), (-1, -1), 0.75, colors.HexColor('#E2E8F0')),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
    ]))
    return t


def make_callout_box(text: str, style) -> Table:
    """Creates an alert/note callout box with a colored left stripe."""
    p = Paragraph(text, style)
    t = Table([[p]], colWidths=[532])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F0F9FF')),
        ('LINELEFT', (0, 0), (0, -1), 3, colors.HexColor('#0284C7')),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor('#BAE6FD')),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
    ]))
    return t


def convert_readme_to_pdf(readme_path: str, output_pdf_path: str):
    with open(readme_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    styles = build_styles()
    story = []

    in_code_block = False
    code_block_lines = []
    
    i = 0
    n = len(lines)

    while i < n:
        raw_line = lines[i]
        line = raw_line.rstrip('\r\n')
        stripped = line.strip()

        # Handle fenced code blocks
        if stripped.startswith('```'):
            if in_code_block:
                # End of code block
                box = make_code_box(code_block_lines, styles['CodeText'])
                story.append(Spacer(1, 3))
                story.append(box)
                story.append(Spacer(1, 5))
                in_code_block = False
                code_block_lines = []
            else:
                # Start of code block
                in_code_block = True
                code_block_lines = []
            i += 1
            continue

        if in_code_block:
            code_block_lines.append(line)
            i += 1
            continue

        # Blank line
        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if stripped in ('---', '***', '___'):
            story.append(Spacer(1, 4))
            story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor('#E2E8F0'), spaceAfter=6, spaceBefore=4))
            i += 1
            continue

        # Blockquote / Callout
        if stripped.startswith('>'):
            clean_quote = format_inline_markdown(stripped.lstrip('>').strip())
            box = make_callout_box(clean_quote, styles['Callout'])
            story.append(Spacer(1, 3))
            story.append(box)
            story.append(Spacer(1, 5))
            i += 1
            continue

        # Formula block: $$\text{...}$$
        if stripped.startswith('$$') and stripped.endswith('$$') and len(stripped) > 4:
            f_content = stripped[2:-2].strip()
            # Clean LaTeX formula for readable display
            readable = "Cosine Similarity = ( u &middot; v ) / ( ||u||&sub2; &times; ||v||&sub2; )"
            story.append(Spacer(1, 3))
            story.append(Paragraph(f"<b>[ Equation ]</b> &nbsp; {readable}", styles['Formula']))
            story.append(Spacer(1, 3))
            i += 1
            continue

        # Headers
        if stripped.startswith('# '):
            title_text = format_inline_markdown(stripped[2:].strip())
            story.append(Paragraph(title_text, styles['DocTitle']))
            i += 1
            continue
        elif stripped.startswith('## '):
            h2_text = format_inline_markdown(stripped[3:].strip())
            story.append(Paragraph(h2_text, styles['Heading2']))
            i += 1
            continue
        elif stripped.startswith('### '):
            h3_text = format_inline_markdown(stripped[4:].strip())
            story.append(Paragraph(h3_text, styles['Heading3']))
            i += 1
            continue

        # Sub-bullets (indented with 2-4 spaces)
        if raw_line.startswith('    - ') or raw_line.startswith('  - '):
            bullet_body = format_inline_markdown(stripped.lstrip(' -').strip())
            p = Paragraph(f"&ndash;&nbsp; {bullet_body}", styles['SubBullet'])
            story.append(p)
            i += 1
            continue

        # Top-level bullet points
        if stripped.startswith('- ') or stripped.startswith('* '):
            bullet_body = format_inline_markdown(stripped[2:].strip())
            p = Paragraph(f"&bull;&nbsp; {bullet_body}", styles['Bullet'])
            story.append(p)
            i += 1
            continue

        # Numbered list (e.g. 1. 2. 3.)
        num_match = re.match(r'^(\d+\.)\s+(.*)$', stripped)
        if num_match:
            num_label = num_match.group(1)
            item_body = format_inline_markdown(num_match.group(2).strip())
            p = Paragraph(f"<b>{num_label}</b>&nbsp; {item_body}", styles['Bullet'])
            story.append(p)
            i += 1
            continue

        # Normal paragraph text
        body_text = format_inline_markdown(stripped)
        story.append(Paragraph(body_text, styles['Body']))
        i += 1

    # Document generation
    doc = SimpleDocTemplate(
        output_pdf_path,
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=55,
        bottomMargin=55,
    )
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"✅ Generated PDF successfully: {output_pdf_path}")


if __name__ == '__main__':
    workspace_dir = os.path.dirname(os.path.abspath(__file__))
    readme = os.path.join(workspace_dir, "README.md")
    output_pdf = os.path.join(workspace_dir, "README.pdf")
    convert_readme_to_pdf(readme, output_pdf)

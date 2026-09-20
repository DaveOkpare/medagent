"""
The visual vocabulary of the clinical review pack: colours, text styles, bars and callouts.

Colours come from the validated reference palette in the data-visualization guidance rather
than being chosen by eye. Every distribution here compares magnitudes of one thing, so the
charts are horizontal bars on a single-hue sequential blue ramp with the value printed at the
end of each bar -- readable in colour, in greyscale, and in print.
"""

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, Spacer, Table, TableStyle

# Reference palette: chart chrome and the sequential blue ramp (light surface).
PAGE_PLANE = colors.HexColor("#f9f9f7")
SURFACE = colors.HexColor("#fcfcfb")
ZEBRA = colors.HexColor("#f1f5fb")
INK = colors.HexColor("#0b0b0b")
INK_SOFT = colors.HexColor("#52514e")
BLUE_700 = colors.HexColor("#0d366b")
BLUE_550 = colors.HexColor("#1c5cab")
BLUE_450 = colors.HexColor("#2a78d6")
BLUE_250 = colors.HexColor("#86b6ef")
BLUE_150 = colors.HexColor("#b7d3f6")
BLUE_100 = colors.HexColor("#cde2fb")
GOOD = colors.HexColor("#0ca30c")
CRITICAL = colors.HexColor("#d03b3b")
RULE = colors.HexColor("#d9d8d3")

CONTENT_WIDTH = 6.9 * inch
REF_WIDTH = 0.86 * inch
MARKS_WIDTH = 0.62 * inch
BAR_TRACK_WIDTH = 2.3 * inch
VALUE_WIDTH = 0.58 * inch
SHARE_WIDTH = 0.66 * inch
BAR_HEIGHT = 9
BAR_MIN_WIDTH = 1.2


def styles() -> dict:
    """Every paragraph style the review pack uses."""
    sheet = getSampleStyleSheet()
    base = sheet["BodyText"]
    return {
        "cover_title": ParagraphStyle("cover_title", parent=base, fontName="Helvetica-Bold", fontSize=30,
                                      leading=35, textColor=colors.white, alignment=TA_LEFT, spaceAfter=10),
        "cover_sub": ParagraphStyle("cover_sub", parent=base, fontName="Helvetica", fontSize=13, leading=19,
                                    textColor=colors.HexColor("#e7f0fb"), alignment=TA_LEFT),
        "cover_meta": ParagraphStyle("cover_meta", parent=base, fontName="Helvetica", fontSize=9.5, leading=14,
                                     textColor=colors.HexColor("#b7d3f6"), alignment=TA_LEFT),
        "h1": ParagraphStyle("h1", parent=base, fontName="Helvetica-Bold", fontSize=19, leading=23,
                             textColor=BLUE_700, spaceBefore=4, spaceAfter=10),
        "h2": ParagraphStyle("h2", parent=base, fontName="Helvetica-Bold", fontSize=13, leading=17,
                             textColor=BLUE_550, spaceBefore=15, spaceAfter=6),
        "h3": ParagraphStyle("h3", parent=base, fontName="Helvetica-Bold", fontSize=10.5, leading=14,
                             textColor=INK, spaceBefore=10, spaceAfter=4),
        "body": ParagraphStyle("body", parent=base, fontName="Helvetica", fontSize=10, leading=15.5,
                               textColor=INK, spaceAfter=8),
        "lead": ParagraphStyle("lead", parent=base, fontName="Helvetica", fontSize=11.5, leading=18,
                               textColor=INK, spaceAfter=10),
        "small": ParagraphStyle("small", parent=base, fontName="Helvetica", fontSize=8.8, leading=12.5,
                                textColor=INK_SOFT, spaceAfter=6),
        "cell": ParagraphStyle("cell", parent=base, fontName="Helvetica", fontSize=8.8, leading=11.8,
                               textColor=INK, spaceAfter=0),
        "cell_ref": ParagraphStyle("cell_ref", parent=base, fontName="Helvetica", fontSize=8,
                                   leading=11, textColor=INK_SOFT, spaceAfter=0, splitLongWords=0,
                                   hyphenationLang=""),
        "cell_bold": ParagraphStyle("cell_bold", parent=base, fontName="Helvetica-Bold", fontSize=8.8,
                                    leading=11.8, textColor=INK, spaceAfter=0),
        "cell_head": ParagraphStyle("cell_head", parent=base, fontName="Helvetica-Bold", fontSize=8.5,
                                    leading=11, textColor=colors.white, spaceAfter=0),
        "callout": ParagraphStyle("callout", parent=base, fontName="Helvetica", fontSize=10, leading=15,
                                  textColor=INK, spaceAfter=4),
        "callout_head": ParagraphStyle("callout_head", parent=base, fontName="Helvetica-Bold", fontSize=11,
                                       leading=15, textColor=BLUE_700, spaceAfter=4),
        "stat_value": ParagraphStyle("stat_value", parent=base, fontName="Helvetica-Bold", fontSize=21,
                                     leading=24, textColor=BLUE_550, alignment=TA_CENTER, spaceAfter=1),
        "stat_label": ParagraphStyle("stat_label", parent=base, fontName="Helvetica", fontSize=8.2,
                                     leading=11, textColor=INK_SOFT, alignment=TA_CENTER),
    }


@dataclass(frozen=True)
class Stat:
    """One headline number on the summary row."""

    value: str
    label: str


def stat_row(stats: Sequence[Stat], sheet: dict) -> Table:
    """A row of headline numbers, evenly spaced across the page.

    Args:
        stats: The numbers to show.
        sheet: The style sheet.

    Returns:
        A flowable table of stat tiles.
    """
    cells = [[Paragraph(stat.value, sheet["stat_value"]) for stat in stats],
             [Paragraph(stat.label, sheet["stat_label"]) for stat in stats]]
    width = CONTENT_WIDTH / len(stats)
    table = Table(cells, colWidths=[width] * len(stats))
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SURFACE),
        ("BOX", (0, 0), (-1, -1), 0.6, RULE),
        ("INNERGRID", (0, 0), (-1, -1), 0.6, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, 0), 11), ("BOTTOMPADDING", (0, 1), (-1, 1), 11),
    ]))
    return table


def bar_chart(rows: Sequence[Tuple[str, int]], sheet: dict, total: int = 0) -> Table:
    """A horizontal bar chart of one distribution, largest first, with values labelled.

    One measure, one hue: the bars carry magnitude by length, and the printed value carries it
    again for greyscale and for readers who cannot separate the shades.

    Args:
        rows: (label, count) pairs, already ordered.
        sheet: The style sheet.
        total: Denominator for the percentage column; the row sum when not given.

    Returns:
        A flowable table with a bar in each row.
    """
    if not rows:
        return Table([[Paragraph("No data", sheet["cell"])]], colWidths=[CONTENT_WIDTH])
    denominator = total or sum(count for _, count in rows) or 1
    largest = max(count for _, count in rows) or 1
    body, style = [], [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, 0), (-1, -2), 0.4, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (1, 0), (1, -1), 0), ("RIGHTPADDING", (1, 0), (1, -1), 6),
    ]
    for index, (label, count) in enumerate(rows):
        share = count / denominator * 100
        body.append([Paragraph(label, sheet["cell"]), _bar(count / largest),
                     Paragraph(f"{count:,}", sheet["cell_bold"]), Paragraph(f"{share:.1f}%", sheet["cell"])])
        style.append(("ALIGN", (2, index), (3, index), "RIGHT"))
    table = Table(body, colWidths=[CONTENT_WIDTH - BAR_TRACK_WIDTH - VALUE_WIDTH - SHARE_WIDTH, BAR_TRACK_WIDTH,
                                   VALUE_WIDTH, SHARE_WIDTH])
    table.setStyle(TableStyle(style))
    return table


def _bar(fraction: float) -> Table:
    """One bar: a filled cell sized to its share of the largest value, on a faint track."""
    filled = max(BAR_MIN_WIDTH, BAR_TRACK_WIDTH * fraction)
    bar = Table([["", ""]], colWidths=[filled, max(0.1, BAR_TRACK_WIDTH - filled)], rowHeights=[BAR_HEIGHT])
    bar.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), BLUE_450),
        ("BACKGROUND", (1, 0), (1, 0), colors.HexColor("#eef2f7")),
        ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ("LINEAFTER", (0, 0), (0, 0), 1.2, SURFACE),
    ]))
    return bar


def criteria_table(rows: Sequence[Tuple[str, str, str, int]], sheet: dict) -> Table:
    """The scoring criteria of one group, one per row, with the marks each carries.

    Args:
        rows: (identifier, title, what it checks, weight) per criterion.
        sheet: The style sheet.

    Returns:
        A flowable table.
    """
    header = [Paragraph(text, sheet["cell_head"]) for text in ("Ref", "What we check", "Marks")]
    body, style = [header], [
        ("BACKGROUND", (0, 0), (-1, 0), BLUE_550),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("ALIGN", (2, 0), (2, -1), "CENTER"),
    ]
    for index, (identifier, title, checks, weight) in enumerate(rows, start=1):
        mark = f"+{weight}" if weight > 0 else str(weight)
        body.append([Paragraph(identifier, sheet["cell_ref"]),
                     Paragraph(f"<b>{_dashed(title)}.</b> {_dashed(checks)}", sheet["cell"]),
                     Paragraph(f'<font color="#{(GOOD if weight > 0 else CRITICAL).hexval()[2:]}">'
                               f"<b>{mark}</b></font>", sheet["cell"])])
        if index % 2 == 0:
            style.append(("BACKGROUND", (0, index), (-1, index), ZEBRA))
    table = Table(body, colWidths=[REF_WIDTH, CONTENT_WIDTH - REF_WIDTH - MARKS_WIDTH, MARKS_WIDTH], repeatRows=1)
    table.setStyle(TableStyle(style))
    return table


def _dashed(text: str) -> str:
    """The rubric files write a double hyphen where a reader expects an em dash."""
    return text.replace(" -- ", " \u2014 ")


def callout(heading: str, lines: Sequence[str], sheet: dict, tint: colors.Color = BLUE_100) -> Table:
    """A tinted box drawing the reader's attention to something they must act on."""
    flow: List = [Paragraph(heading, sheet["callout_head"])]
    flow += [Paragraph(line, sheet["callout"]) for line in lines]
    table = Table([[flow]], colWidths=[CONTENT_WIDTH])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), tint),
        ("LINEBEFORE", (0, 0), (0, -1), 3, BLUE_550),
        ("LEFTPADDING", (0, 0), (-1, -1), 13), ("RIGHTPADDING", (0, 0), (-1, -1), 13),
        ("TOPPADDING", (0, 0), (-1, -1), 11), ("BOTTOMPADDING", (0, 0), (-1, -1), 11),
    ]))
    return table


def spacer(height: float = 10) -> Spacer:
    """Vertical space between blocks."""
    return Spacer(1, height)

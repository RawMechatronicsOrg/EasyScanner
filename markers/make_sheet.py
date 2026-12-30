"""Sticker sheets of ring markers: vector PDF at true scale (DESIGN.md, "The sheet").

    python make_sheet.py                 # sheets/rings_A4_<first>-<last>.pdf: every id that fits one A4, from 0
    python make_sheet.py --ids 5-12      # another range of ids

The marker, in mm from its centre: the dot (0 - 3, black), white (3 - 6), the code ring of N
segments (6 - 9, black for 1), the quiet zone (9 - 11, white), and a light grey hairline circle at
11.5 to cut along. Bit i is the segment from i * 360/N to (i + 1) * 360/N degrees from the marker's
+x towards its +y, y down as printed. The words come from codes.json (make_codes.py) and nowhere else.

Needs: pip install reportlab
"""
import argparse
import json
import math
from pathlib import Path

from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

HERE = Path(__file__).resolve().parent
PAGE_MM = (210.0, 297.0)
DOT_R, GAP_R, RING_R, QUIET_R, CUT_R = 3.0, 6.0, 9.0, 11.0, 11.5
EDGE_MM = 6.0                   # nothing closer to the paper's edge: printers do not print there
PITCH_MM = 25.0                 # centre to centre: 2 mm between two cutting circles
COLS = 8                        # 7 pitches + 2 cutting radii + 2 edges = 198 mm of 210
FIRST_ROW_MM = 42.5             # below the header and the scale bar
ROWS = 10                       # the last centre at 42.5 + 9 * 25 = 267.5: its circle ends at 279 mm (18 mm left)
LABEL_MM = 9.4                  # the id, down and right of the centre, outside the cutting circle


def load_codes() -> dict:
    return json.loads((HERE / 'codes.json').read_text(encoding='utf-8'))


def slots() -> list[tuple[float, float]]:
    """Marker centres on the page, mm, y down, in reading order."""
    x0 = EDGE_MM + CUT_R
    return [(x0 + c * PITCH_MM, FIRST_ROW_MM + r * PITCH_MM) for r in range(ROWS) for c in range(COLS)]


def sectors(word: int, bits: int) -> list[tuple[int, int]]:
    """Runs of black segments as (first, count), merged around the ring (no seam between two)."""
    black = [(word >> i) & 1 for i in range(bits)]
    if all(black):
        return [(0, bits)]
    start = next(i for i in range(bits) if not black[i])          # begin after a white segment
    runs, i = [], 0
    while i < bits:
        k = (start + i) % bits
        if black[k]:
            n = 0
            while n < bits and black[(k + n) % bits]:
                n += 1
            runs.append((k, n))
            i += n
        else:
            i += 1
    return runs


def draw_marker(pdf, pt, cx: float, cy: float, word: int, bits: int):
    """One marker at page (cx, cy) mm. Arcs are polygons of 0.25° steps: 9 mm * (1 - cos 0.125°) = 0.00002 mm off."""
    path = pdf.beginPath()
    for first, n in sectors(word, bits):
        a0, a1 = 2 * math.pi * first / bits, 2 * math.pi * (first + n) / bits
        steps = max(2, int(math.ceil((a1 - a0) / math.radians(0.25))))
        angles = [a0 + (a1 - a0) * k / steps for k in range(steps + 1)]
        # y down on the page: an angle from +x towards +y is clockwise as printed
        outer = [(cx + RING_R * math.cos(a), cy + RING_R * math.sin(a)) for a in angles]
        inner = [(cx + GAP_R * math.cos(a), cy + GAP_R * math.sin(a)) for a in reversed(angles)]
        pts = outer + inner
        path.moveTo(*pt(*pts[0]))
        for p in pts[1:]:
            path.lineTo(*pt(*p))
        path.close()
    pdf.setFillColorRGB(0, 0, 0)
    pdf.drawPath(path, stroke=0, fill=1, fillMode=1)
    pdf.circle(*pt(cx, cy), DOT_R * mm, stroke=0, fill=1)
    pdf.setStrokeColorRGB(0.72, 0.72, 0.72)
    pdf.setLineWidth(0.1 * mm)
    pdf.circle(*pt(cx, cy), CUT_R * mm, stroke=1, fill=0)
    pdf.setStrokeColorRGB(0, 0, 0)


def write_pdf(path: Path, ids: list[int], codes: dict):
    page = PAGE_MM

    def pt(x, y):     # page mm, y down -> PDF points, y up
        return x * mm, (page[1] - y) * mm

    bits, words = codes['bits'], codes['words']
    pdf = canvas.Canvas(str(path), pagesize=(page[0] * mm, page[1] * mm))
    pdf.setTitle(f'Normal Scanner ring markers {ids[0]}-{ids[-1]}')
    left = EDGE_MM
    pdf.setFont('Helvetica-Bold', 9)
    pdf.drawString(*pt(left, 10.0), f'Normal Scanner ring markers {ids[0]}-{ids[-1]}: 22 mm, '
                                    f'{bits}-bit ring, table of {codes["count"]} (markers/codes.json)')
    pdf.setFont('Helvetica', 7)
    pdf.drawString(*pt(left, 14.5), 'Print at 100 % ("Actual size"), never "Fit to page"; check the 100 mm bar. '
                                    'Matte paper or matte sticker paper: gloss gives highlights that eat the dot.')
    pdf.drawString(*pt(left, 18.5), 'Cut along the grey circle. Stick flat or on gentle curves, never covering the '
                                    'white around the ring. Each id once in a scene.')
    # 100 mm scale bar, 1 mm ticks
    bar_x, bar_y = left, 25.0
    pdf.setLineWidth(0.3)
    pdf.line(*pt(bar_x, bar_y), *pt(bar_x + 100, bar_y))
    pdf.setLineWidth(0.2)
    pdf.setFont('Helvetica', 5)
    for k in range(101):
        n = 3.0 if k % 10 == 0 else 2.0 if k % 5 == 0 else 1.2
        pdf.line(*pt(bar_x + k, bar_y - n), *pt(bar_x + k, bar_y))
        if k % 10 == 0:
            pdf.drawCentredString(*pt(bar_x + k, bar_y + 2.6), str(k))
    pdf.setFont('Helvetica-Bold', 5)
    pdf.drawString(*pt(bar_x + 103, bar_y + 0.6), '100 mm')

    pdf.setFont('Helvetica', 5)
    for marker_id, (cx, cy) in zip(ids, slots()):
        draw_marker(pdf, pt, cx, cy, words[marker_id], bits)
        pdf.setFillColorRGB(0.25, 0.25, 0.25)
        # the label's middle at (LABEL_MM, LABEL_MM) from the centre (5 pt digits are 1.3 mm high)
        pdf.drawCentredString(*pt(cx + LABEL_MM, cy + LABEL_MM + 0.63), str(marker_id))
        pdf.setFillColorRGB(0, 0, 0)
    pdf.showPage()
    pdf.save()


def parse_ids(text: str | None, count: int) -> list[int]:
    if text is None:
        first, last = 0, min(count, COLS * ROWS) - 1
    else:
        a, sep, b = text.partition('-')
        first, last = int(a), int(b) if sep else int(a)
    if not 0 <= first <= last < count:
        raise SystemExit(f'ids {first}-{last}: the table has 0-{count - 1}')
    if last - first + 1 > COLS * ROWS:
        raise SystemExit(f'ids {first}-{last}: {last - first + 1} markers, a sheet holds {COLS * ROWS}')
    return list(range(first, last + 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ids', metavar='FIRST-LAST', help=f'the ids on the sheet (default: from 0, as many as fit, '
                                                        f'{COLS * ROWS})')
    ap.add_argument('-o', '--out', type=Path, help='output PDF (default sheets/rings_A4_<first>-<last>.pdf)')
    a = ap.parse_args()
    codes = load_codes()
    ids = parse_ids(a.ids, codes['count'])
    path = a.out or HERE / 'sheets' / f'rings_A4_{ids[0]}-{ids[-1]}.pdf'
    path.parent.mkdir(parents=True, exist_ok=True)
    write_pdf(path, ids, codes)
    print(f'{path.name}: ids {ids[0]}-{ids[-1]} ({len(ids)} markers; an A4 holds {COLS * ROWS}), N = {codes["bits"]}')


if __name__ == '__main__':
    main()

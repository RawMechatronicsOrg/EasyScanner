"""The strobe prototype's board: one copper side, every cut a straight line for a knife and a ruler.

    python board.py          checks the board against the circuit and writes board.pdf and, the two sides
                             alone, print.pdf (A4, print at 100 %)

Millimetres, seen from the parts' side: x to the right, y down. The copper side is its mirror image.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, Polygon, Rectangle
from scipy import ndimage

W, H = 140.0, 60.0
GAP = 1.0
SMALL, LARGE, THICK = 1.0, 1.5, 2.0  # the drills

# the cuts: strips of copper GAP wide taken out, (x0, y0, x1, y1)
ACROSS = [(0, 11, 83, 12), (0, 31, W, 32), (0, 45, 61, 46)]
DOWN = [(x, 11, x + 1, 32) for x in (11, 25, 41, 55, 67, 82)] + [(x, 45, x + 1, 60) for x in (11, 25, 41, 60)]
CUTS = ACROSS + DOWN

CAPS = (93, 111.5, 130)
# the circuit: part -> what it is, and its pins: (net, x, y)
PARTS = {
    "R1": ("1 кОм", {"1": ("PIN25", 7, 17), "2": ("BASE1", 17, 17)}),
    "R2": ("10 кОм", {"1": ("BASE1", 15, 26), "2": ("GND", 15, 36)}),
    "Q1": ("NPN", {"C": ("COL1", 28.5, 26), "B": ("BASE1", 22.5, 26), "E": ("GND", 25.5, 34.5)}),
    "R3": ("4,7 кОм", {"1": ("+12V", 33.5, 7), "2": ("COL1", 33.5, 17)}),
    "Q2": ("NPN", {"C": ("COL2", 44.5, 26), "B": ("COL1", 38.5, 26), "E": ("GND", 41.5, 34.5)}),
    "R4": ("1 кОм", {"1": ("+12V", 47, 7), "2": ("COL2", 47, 17)}),
    "R5": ("100 Ом", {"1": ("COL2", 51.5, 22), "2": ("GATE", 61.5, 22)}),
    "Q3": ("IRF540N", {"G": ("GATE", 65, 28.5), "D": ("LED-", 71, 28), "S": ("GND", 65, 34.5)}),
    # three in parallel, up to 18 mm across; a minus hole for leads 5 mm apart and one for 7.5
    **{f"C{i + 1}": ("2200–4700 мкФ 25 В", {"+": ("+12V", x, 29), "-5": ("GND", x, 34), "-7": ("GND", x, 36.5)}) for i, x in enumerate(CAPS)},
    "R6": ("1 кОм", {"1": ("PIN33", 7, 56), "2": ("BASE4", 17, 56)}),
    "R7": ("10 кОм", {"1": ("BASE4", 15, 51), "2": ("GND", 15, 41)}),
    "Q4": ("NPN", {"C": ("LASER-", 28.5, 51), "B": ("BASE4", 22.5, 51), "E": ("GND", 25.5, 42.5)}),
}
WIRES = {
    "GPIO25": ("PIN25", 5, 26), "GPIO33": ("PIN33", 5, 49.5), "GND ESP32": ("GND", 5, 38.5),
    "+12 В": ("+12V", 134, 6), "−12 В": ("GND", 134, 54), "диоды +": ("+12V", 75, 5.5), "диоды −": ("LED-", 75, 17),
    "+5 В": ("+5V", 46, 55), "лазер +": ("+5V", 55, 55), "лазер −": ("LASER-", 36, 55), "−5 В": ("GND", 70, 55),
}
# the circuit again, as it is drawn on the third page and was calculated: what the board must join, no more and no less
CIRCUIT = {
    "PIN25": "R1.1 GPIO25", "BASE1": "R1.2 R2.1 Q1.B", "COL1": "Q1.C R3.2 Q2.B", "COL2": "Q2.C R4.2 R5.1", "GATE": "R5.2 Q3.G",
    "LED-": "Q3.D диоды −",
    "+12V": "R3.1 R4.1 C1.+ C2.+ C3.+ +12 В диоды +",
    "PIN33": "R6.1 GPIO33", "BASE4": "R6.2 R7.1 Q4.B", "LASER-": "Q4.C лазер −", "+5V": "+5 В лазер +",
    "GND": "R2.2 Q1.E Q2.E Q3.S C1.-5 C1.-7 C2.-5 C2.-7 C3.-5 C3.-7 R7.2 Q4.E GND ESP32 −12 В −5 В",
}
WIDE = {"Q3", "C1", "C2", "C3"}


def holes():
    """name -> (net, x, y, drill)"""
    out = {}
    for part, (_, pins) in PARTS.items():
        for pin, (net, x, y) in pins.items():
            out[f"{part}.{pin}"] = (net, x, y, LARGE if part in WIDE else SMALL)
    for name, (net, x, y) in WIRES.items():
        out[name] = (net, x, y, SMALL if name.startswith(("GPIO", "GND")) else THICK if "12" in name or "диоды" in name else LARGE)
    return out


def check(step=0.1):
    """The copper as the cuts leave it, looked at without the nets' names; what is wrong with it."""
    wrong = []
    n = (round(H / step), round(W / step))
    copper = np.ones(n, bool)
    for x0, y0, x1, y1 in CUTS:
        copper[round(y0 / step):round(y1 / step), round(x0 / step):round(x1 / step)] = False
    island, count = ndimage.label(copper)
    # from every point to the nearest cut or edge
    room = ndimage.distance_transform_edt(np.pad(copper, 1))[1:-1, 1:-1] * step
    where, hs = {}, holes()
    for name, (net, x, y, drill) in hs.items():
        i = (round(y / step), round(x / step))
        where[name] = island[i]
        if not copper[i]:
            wrong.append(f"{name} is on a cut")
        if room[i] < drill / 2 + 1.15:
            wrong.append(f"{name}: {room[i] - drill / 2:.2f} mm of copper beside its hole")
    # the circuit's own list against the islands
    named = {}
    for net, pins in CIRCUIT.items():
        left = pins
        for name in sorted(hs, key=len, reverse=True):
            if f" {name} " in f" {left} ":
                left = f" {left} ".replace(f" {name} ", " ").strip()
                named[name] = net
        if left:
            wrong.append(f"{net}: no hole for {left}")
    wrong += [f"{name} is in no net of the circuit" for name in hs if name not in named]
    wrong += [f"{name}: {hs[name][0]} on the board, {net} in the circuit" for name, net in named.items() if hs[name][0] != net]
    for net in CIRCUIT:
        on = {where[k] for k, v in named.items() if v == net}
        if len(on) != 1:
            wrong.append(f"{net} is in {len(on)} pieces: it would need a jumper")
    for a in CIRCUIT:
        for b in CIRCUIT:
            if a < b and {where[k] for k, v in named.items() if v == a} & {where[k] for k, v in named.items() if v == b}:
                wrong.append(f"{a} and {b} are joined")
    used = set(where.values())
    if count != len(used):
        wrong.append(f"{count} islands, {len(used)} of them used")
    ks = list(hs)
    for i, a in enumerate(ks):
        for b in ks[:i]:
            d = np.hypot(hs[a][1] - hs[b][1], hs[a][2] - hs[b][2])
            if d < (2.4 if hs[a][0] == hs[b][0] else 3.9):
                wrong.append(f"{a} and {b} are {d:.1f} mm apart")
    return wrong, count


# ── drawing ─────────────────────────────────────────────────────────────────
INK, MUTED, COPPER, CUT = "#1f2933", "#52606d", "#f3c9a5", "#ffffff"


def sheet(title, sub):
    f = plt.figure(figsize=(297 / 25.4, 210 / 25.4))
    a = f.add_axes([0, 0, 1, 1])
    a.set_xlim(0, 297), a.set_ylim(210, 0), a.axis("off")
    a.text(20, 16, title, fontsize=17, weight="bold", color=INK, va="center")
    a.text(20, 24, sub, fontsize=10, color=MUTED, va="center")
    return f, a


def ruler(a, x, y):
    a.plot([x, x + 50], [y, y], color=INK, lw=0.8)
    for i in range(6):
        a.plot([x + 10 * i] * 2, [y - 2, y + 2], color=INK, lw=0.8)
    a.text(x + 54, y, "должно быть ровно 50 мм. Если нет, печатайте в масштабе 100 %, без «по размеру страницы»", fontsize=9, color=INK, va="center")


def copper_page(pdf):
    f, a = sheet("1. Сторона меди: наклеить на медь", "Белые полосы вырезать: два реза по линейке, полоску между ними снять. Масштаб 1:1.")
    ox, oy = (297 - W) / 2, 50
    m = lambda x: ox + W - x  # noqa: E731  the copper side is the mirror image
    a.add_patch(Rectangle((ox, oy), W, H, fc=COPPER, ec=INK, lw=1.0))
    for x0, y0, x1, y1 in CUTS:
        a.add_patch(Rectangle((m(x1), oy + y0), x1 - x0, y1 - y0, fc=CUT, ec="none"))
    # only the edges of what is cut, so that the crossings stay open
    step = 0.1
    g = np.ones((round(H / step) + 2, round(W / step) + 2), bool)
    for x0, y0, x1, y1 in CUTS:
        g[round(y0 / step) + 1:round(y1 / step) + 1, round(x0 / step) + 1:round(x1 / step) + 1] = False
    xs = m((np.arange(g.shape[1]) - 0.5) * step)
    a.contour(xs, oy + (np.arange(g.shape[0]) - 0.5) * step, g.astype(float), levels=[0.5], colors=[INK], linewidths=0.5)
    for name, (net, x, y, drill) in holes().items():
        a.add_patch(Circle((m(x), oy + y), drill / 2, fc="white", ec=INK, lw=0.6))
        a.plot([m(x) - 1.6, m(x) + 1.6], [oy + y] * 2, color=INK, lw=0.25)
        a.plot([m(x)] * 2, [oy + y - 1.6, oy + y + 1.6], color=INK, lw=0.25)
    for t, x, y in (("+12 В", 20, 5.5), ("+12 В", 120, 14), ("ЗЕМЛЯ", 52, 38.5), ("ЗЕМЛЯ", 95, 50), ("диоды −", 75, 22.5), ("+5 В", 50.5, 50), ("лазер −", 34, 49),
                    ("затвор", 61.5, 15), ("25", 5.5, 21), ("33", 5.5, 52.7)):
        a.text(m(x), oy + y, t, fontsize=7, color="#8a4b16", ha="center", va="center")
    # where the cuts begin, from the left and the upper edge as the copper lies before you
    for x, side in [(c[0], -1) for c in DOWN[:6]] + [(c[0], 1) for c in DOWN[6:]]:
        y = oy - 3 if side < 0 else oy + H + 3
        a.plot([m(x + 0.5)] * 2, [y, y - side * 2.5], color=MUTED, lw=0.5)
        a.text(m(x + 0.5), y + side * 1.8, f"{W - x - 1:.0f}–{W - x:.0f}", fontsize=8, color=MUTED, ha="center", va="center")
    for _, y0, _, y1 in ACROSS:
        a.plot([ox + W + 1, ox + W + 4], [oy + y0 + 0.5] * 2, color=MUTED, lw=0.5)
        a.text(ox + W + 5, oy + y0 + 0.5, f"{y0:.0f}–{y1:.0f}", fontsize=8, color=MUTED, va="center")
    ruler(a, 60, 128)
    y = 142
    for line in (
        f"Заготовка {W:.0f} × {H:.0f} мм, односторонний фольгированный текстолит. Цифры у краёв: где идёт рез, мм от левого и от верхнего края этого листа.",
        f"Всего {len(CUTS)} резов: 3 вдоль и 10 поперёк. Два вдоль не доходят до края: верхний кончается у реза {W - 83:.0f}–{W - 82:.0f}, нижний у реза {W - 61:.0f}–{W - 60:.0f}.",
        "Порядок: приклеить лист, накернить все отверстия, прорезать обе кромки полос до текстолита, снять лист,",
        "    прогреть каждую полоску паяльником и стянуть пинцетом. Потом сверлить.",
        "Свёрла: 1,0 мм для резисторов, маленьких транзисторов и проводов к ESP32; 1,5 мм для IRF540N, конденсаторов, лазера и 5 В;",
        "    2,0 мм для проводов диодов и питания 12 В, их четыре.",
        "Перед пайкой прозвонить соседние островки: ни один не должен звониться с другим.",
    ):
        a.text(20, y, line if line[0] == " " else "•  " + line, fontsize=9, color=INK, va="center")
        y += 7
    pdf.savefig(f), plt.close(f)


def resistor(a, p, q, ox, oy):
    (x0, y0), (x1, y1) = p, q
    a.plot([ox + x0, ox + x1], [oy + y0, oy + y1], color=INK, lw=1.0, zorder=3)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = (6.4, 2.4) if y0 == y1 else (2.4, 6.4)
    a.add_patch(Rectangle((ox + cx - w / 2, oy + cy - h / 2), w, h, fc="#dbe7f0", ec=INK, lw=0.9, zorder=4))


def small_transistor(a, pins, ox, oy):
    """TO-92 from above, turned for C-B-E read from its flat side (BC337, BC547)."""
    c, e, b = (np.array(pins[k][1:]) for k in "CEB")
    d = (c - e) * [1, -1]  # y up
    flat = np.array([-d[1], d[0]]) / np.hypot(*d)
    at = (c + e + b) / 3
    t = np.linspace(0, 2 * np.pi, 90)
    r = 2.4
    p = np.c_[np.cos(t), np.sin(t)] * r
    over = p @ flat - 1.3
    p = p - np.outer(np.maximum(over, 0), flat)
    a.add_patch(Polygon(np.c_[ox + at[0] + p[:, 0], oy + at[1] - p[:, 1]], fc="#d8dde3", ec=INK, lw=0.9, zorder=4))
    for k in (c, e, b):
        a.plot([ox + k[0], ox + at[0]], [oy + k[1], oy + at[1]], color=INK, lw=0.8, zorder=3)


def parts_page(pdf):
    f, page = sheet("2. Сторона деталей: вид сверху", "Медь с обратной стороны, здесь она просвечивает. Увеличено в 1,4 раза.")
    # the board's own millimetres over the whole page
    k, left, upper = 1.4, (297 - 1.4 * W) / 2, 46
    a = f.add_axes([0, 0, 1, 1])
    a.set_xlim(-left / k, (297 - left) / k), a.set_ylim((210 - upper) / k, -upper / k), a.axis("off")
    a.add_patch(Rectangle((0, 0), W, H, fc="#fbf1e7", ec=INK, lw=1.0))
    for x0, y0, x1, y1 in CUTS:
        a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=CUT, ec="none"))
    for name, (what, pins) in PARTS.items():
        if name[0] == "R":
            resistor(a, pins["1"][1:], pins["2"][1:], 0, 0)
        elif what == "NPN":
            small_transistor(a, pins, 0, 0)
    a.add_patch(Rectangle((65.2, 26.4), 3.3, 10.2, fc="#d8dde3", ec=INK, lw=0.9, zorder=4))
    a.add_patch(Rectangle((68.5, 26.4), 1.3, 10.2, fc="#7b8794", ec=INK, lw=0.9, zorder=4))
    for x in CAPS:
        a.add_patch(Circle((x, 32.75), 9, fc="#dfe9f5", ec=INK, lw=0.9, zorder=2, alpha=0.75))
    for name, (net, x, y, drill) in holes().items():
        a.add_patch(Circle((x, y), drill / 2, fc="white", ec=INK, lw=0.8, zorder=6))

    def say(t, x, y, ha="center", size=8.5, color=INK, weight="normal"):
        a.text(x, y, t, fontsize=size, color=color, ha=ha, va="center", zorder=7, weight=weight)

    for t, x, y, ha in (("R1  1 к", 12, 14.2, "center"), ("R2\n10 к", 13, 29.5, "right"), ("R3\n4,7 к", 35.5, 13.4, "left"), ("R4\n1 к", 49, 13.4, "left"), ("R5  100", 56.5, 19.3, "center"),
                        ("R6  1 к", 12, 58.6, "center"), ("R7\n10 к", 13, 47.2, "right"), ("Q3\nIRF540N", 71, 35, "left"), *((f"C{i + 1}", x, 25.3, "center") for i, x in enumerate(CAPS))):
        say(t, x, y, ha)
    for q, x, y in (("Q1", 20.8, 31), ("Q2", 36.8, 31), ("Q4", 21, 47.2)):
        say(q, x, y, size=9.5, weight="bold")
    for part in ("Q1", "Q2", "Q4"):
        for pin, (_, x, y) in PARTS[part][1].items():
            dx, dy = ({"C": (2.0, 0.3), "B": (0, 2.2), "E": (2.0, -0.3)} if part == "Q4" else {"C": (0, -2.0), "B": (0, -2.0), "E": (2.0, 0.4)})[pin]
            say(pin, x + dx, y + dy, size=8.5, color="#b42318", weight="bold")
    for pin, dx, dy in (("G", -2.0, 0), ("D", 2.0, -0.4), ("S", -2.0, 0.4)):
        _, x, y = PARTS["Q3"][1][pin]
        say(pin, x + dx, y + dy, size=8.5, color="#b42318", weight="bold")
    for x in CAPS:
        say("+", x + 2.5, 29, size=13, color="#b42318", weight="bold"), say("−", x + 2.5, 35.2, size=13, color="#b42318", weight="bold")

    def wire(t, x, y, tx, ty, ha="center"):
        a.plot([x, tx], [y, ty], color=MUTED, lw=0.7, zorder=5)
        a.text(tx + {"left": 1, "right": -1, "center": 0}[ha], ty + (1.8 if ha == "center" else 0), t, fontsize=9.5, color=INK, ha=ha, va="center")

    for n in ("GPIO25", "GND ESP32", "GPIO33"):
        wire(n, *WIRES[n][1:], -4, WIRES[n][2], "right")
    wire("+12 В", *WIRES["+12 В"][1:], W + 3, 6, "left"), wire("минус\n12 В", *WIRES["−12 В"][1:], W + 3, 54, "left")
    for n, t in (("лазер −", "лазер −"), ("+5 В", "+5 В"), ("лазер +", "лазер +"), ("−5 В", "минус 5 В")):
        wire(t, *WIRES[n][1:], WIRES[n][1], 62)
    x, y = WIRES["диоды +"][1:]
    a.plot([x, x], [y, -2], color=MUTED, lw=0.7, zorder=5)
    a.text(x, -3.8, "плюс всех диодов", fontsize=9.5, color=INK, ha="center", va="center")
    say("минус\nвсех диодов", 75, 22.3)
    y = 150
    for line in (
        "Q1, Q2, Q4 нарисованы для BC337 (и BC547): плоской стороной к себе, ножками вниз идут C, B, E. У S8050 и 2N3904 порядок E, B, C:",
        "    такие поверните на 180°. Главное, чтобы ножки попали в свои буквы; проверьте тестером. C1815 и C945 не брать: у них база с краю.",
        "Q3 стоит боком: надписью к R5, металлической спинкой к диодам. Средняя ножка D отгибается к спинке.",
        "    На спинке тоже минус диодов: ничего не должно её касаться.",
        "C1–C3 плюсом вверх. Минусовых отверстий по два: ближнее для шага ножек 5 мм, дальнее для 7,5. Второе остаётся пустым.",
        "    Можно поставить и один или два: они стоят параллельно.",
        "Перемычек нет: резисторы и ножки сами перекидываются через резы.",
        "Провода к диодам и питанию 12 В короткие, 0,75–1 мм²: через них идёт ток всех диодов. Островок «диоды −» и землю у Q3 щедро залудить.",
    ):
        page.text(20, y, line if line[0] == " " else "•  " + line, fontsize=9, color=INK, va="center")
        y += 6.3
    pdf.savefig(f), plt.close(f)


def circuit_page(pdf):
    f, a = sheet("3. Схема и первое включение", "Прошивка стробоскопа подходит как есть: диоды на выходе A, лазер на выходе D.")
    s, ox, oy = 0.27, 18, 30
    X, Y = (lambda x: ox + s * x), (lambda y: oy + s * y)  # noqa: E731

    def path(*pts, lw=1.1):
        a.plot([X(p[0]) for p in pts], [Y(p[1]) for p in pts], color=INK, lw=lw, solid_capstyle="round")

    def box(x, y, w, h):
        a.add_patch(Rectangle((X(x), Y(y)), s * w, s * h, fc="white", ec=INK, lw=1.1, zorder=3))

    def text(t, x, y, ha="left", size=9, weight="normal"):
        a.text(X(x), Y(y), t, fontsize=size, color=INK, ha=ha, va="center", weight=weight, zorder=5)

    for p in (((222, 50), (640, 50)), ((100, 370), (640, 370)), ((98, 250), (196, 250)), ((172, 250), (172, 370)), ((196, 242), (222, 222), (222, 50)), ((196, 258), (222, 278), (222, 370)),
              ((222, 190), (300, 190)), ((300, 182), (326, 162), (326, 50)), ((300, 198), (326, 218), (326, 370)), ((326, 150), (436, 150)), ((444, 136), (470, 136), (470, 115)),
              ((444, 164), (470, 164), (470, 370)), ((470, 115), (610, 115)), ((640, 50), (640, 236)), ((640, 246), (640, 370)),
              ((98, 510), (196, 510)), ((172, 510), (172, 568)), ((196, 502), (222, 482), (222, 422)), ((196, 518), (222, 538), (222, 568)), ((150, 568), (262, 568))):
        path(*p)
    for p in (((196, 230), (196, 270)), ((300, 170), (300, 210)), ((436, 134), (436, 166)), ((444, 130), (444, 170)), ((626, 236), (654, 236)), ((626, 246), (654, 246)), ((196, 490), (196, 530))):
        path(*p, lw=2.4)
    for x in range(470, 611, 35):
        path((x, 50), (x, 115))
        a.add_patch(Polygon([(X(x - 9), Y(70)), (X(x + 9), Y(70)), (X(x), Y(89))], fc="#f7c948", ec=INK, lw=0.9, zorder=3))
        path((x - 9, 90), (x + 9, 90), lw=1.8)
    for x, y, w, h in ((120, 243, 40, 14), (165, 292, 14, 40), (215, 100, 14, 40), (319, 90, 14, 40), (352, 143, 40, 14), (120, 503, 40, 14), (165, 520, 14, 28), (182, 436, 80, 28)):
        box(x, y, w, h)
    for x, y in ((172, 250), (222, 190), (326, 150), (470, 115), (326, 50), (470, 50), (222, 370), (326, 370), (470, 370), (172, 370), (172, 510)):
        a.add_patch(Circle((X(x), Y(y)), 0.7, fc=INK, ec="none", zorder=4))
    for x, y in ((222, 278), (326, 218), (222, 538)):  # emitters, outwards
        a.add_patch(Polygon([(X(x), Y(y)), (X(x - 12), Y(y - 4)), (X(x - 5), Y(y - 12))], fc=INK, ec="none", zorder=4))
    for t, x, y, ha in (("R1  1 к", 140, 230, "center"), ("R2\n10 к", 158, 312, "right"), ("R3\n4,7 к", 236, 120, "left"), ("R4\n1 к", 340, 110, "left"), ("R5  100", 372, 130, "center"),
                        ("C1, C2, C3\nпараллельно", 618, 262, "right"), ("R6  1 к", 140, 490, "center"), ("R7\n10 к", 158, 536, "right"), ("5 диодов", 540, 130, "center"), ("лазер", 222, 450, "center")):
        text(t, x, y, ha, 8)
    for t, x, y, ha in (("GPIO25", 94, 250, "right"), ("GPIO33", 94, 510, "right"), ("Q1", 234, 252, "left"), ("Q2", 338, 192, "left"), ("Q3  IRF540N", 480, 152, "left"), ("Q4", 234, 512, "left"),
                        ("+12 В", 212, 50, "right"), ("GND", 94, 370, "right"), ("+5 В", 222, 408, "center"), ("GND", 144, 568, "right")):
        text(t, x, y, ha, 9.5, "bold")
    a.text(198, 38, "Детали", fontsize=12, weight="bold", color=INK, va="center")
    y = 46
    for line in ("Q1, Q2, Q4: BC337", "Q3: IRF540N", "R1, R4, R6: 1 кОм", "R2, R7: 10 кОм", "R3: 4,7 кОм", "R5: 100 Ом", "все резисторы 0,25 Вт", "C1–C3: 2200–4700 мкФ, 25 В, low ESR,", "      шаг 5 или 7,5 мм, до 18 мм"):
        a.text(198, y, line, fontsize=9, color=INK, va="center")
        y += 6
    a.text(198, 108, "Первое включение", fontsize=12, weight="bold", color=INK, va="center")
    y = 117
    for i, line in enumerate((
        "Без диодов и ESP32 подать 12 В.\nНа затворе (R5 со стороны Q3) около 0 В.",
        "GPIO25 соединить с 3,3 В: на затворе около 12 В.",
        "Один диод через 10 Ом 2 Вт, ESP32 подключена:\nимпульсы 300 мкс, слабое мигание.",
        "Все диоды, питание 10,5–11 В, 300 мкс, потом\nдо 1000. Ток смотреть осциллографом.",
        "Лазер: сначала постоянно, потом через кадр.",
    ), 1):
        a.text(198, y, f"{i}.", fontsize=9, color=INK, va="top"), a.text(204, y, line, fontsize=9, color=INK, va="top", linespacing=1.35)
        y += 6.5 + 5.5 * line.count("\n")
    a.text(198, y + 3, "Если ESP32 зависнет с включённым выходом, диоды\nостанутся гореть: держите блок питания под рукой.", fontsize=9, color="#b42318", va="top", linespacing=1.35)
    pdf.savefig(f), plt.close(f)


def plain_page(pdf, copper):
    """One side alone at 1:1 on an upright A4, in black on white: nothing but what is glued on, and 50 mm to measure."""
    f = plt.figure(figsize=(210 / 25.4, 297 / 25.4))
    a = f.add_axes([0, 0, 1, 1])
    left, upper = (210 - W) / 2, 60
    a.set_xlim(-left, 210 - left), a.set_ylim(297 - upper, -upper), a.axis("off")
    m = (lambda x: W - x) if copper else (lambda x: x)
    if copper:
        for x0, y0, x1, y1 in CUTS:
            a.add_patch(Rectangle((min(m(x0), m(x1)), y0), x1 - x0, y1 - y0, fc="#c9c9c9", ec="none"))
    step = 0.1
    g = np.ones((round(H / step) + 2, round(W / step) + 2), bool)
    for x0, y0, x1, y1 in CUTS:
        g[round(y0 / step) + 1:round(y1 / step) + 1, round(x0 / step) + 1:round(x1 / step) + 1] = False
    a.contour(m((np.arange(g.shape[1]) - 0.5) * step), (np.arange(g.shape[0]) - 0.5) * step, g.astype(float), levels=[0.5], colors=["black" if copper else "#b5b5b5"], linewidths=0.5 if copper else 0.35)
    a.add_patch(Rectangle((0, 0), W, H, fc="none", ec="black", lw=0.8))

    def say(t, x, y, size=6, ha="center", weight="normal", color="black"):
        a.text(m(x), y, t, fontsize=size, color=color, ha=ha, va="center", weight=weight, zorder=7, linespacing=1.0)

    if not copper:
        for name, (what, pins) in PARTS.items():
            if name[0] == "R":
                resistor(a, pins["1"][1:], pins["2"][1:], 0, 0)
            elif what == "NPN":
                small_transistor(a, pins, 0, 0)
        a.add_patch(Rectangle((65.2, 26.4), 3.3, 10.2, fc="white", ec="black", lw=0.8, zorder=4))
        a.add_patch(Rectangle((68.5, 26.4), 1.3, 10.2, fc="black", ec="black", lw=0.8, zorder=4))
        for i, x in enumerate(CAPS):
            a.add_patch(Circle((x, 32.75), 9, fc="none", ec="black", lw=0.7, zorder=2))
            say(f"C{i + 1}", x, 25.6, 7, weight="bold"), say("+", x + 2.4, 29, 11, weight="bold"), say("−", x + 2.4, 35.2, 11, weight="bold")
        for patch in a.patches:
            if patch.get_facecolor()[:3] not in ((0, 0, 0),) and patch.get_zorder() == 4:
                patch.set_facecolor("white")
        for t, x, y, ha in (("R1 1к", 12, 14.4, "center"), ("R2\n10к", 13.3, 29.2, "right"), ("R3\n4,7к", 35.2, 13.6, "left"), ("R4\n1к", 48.7, 13.6, "left"), ("R5 100", 56.5, 19.5, "center"),
                            ("R6 1к", 12, 58.6, "center"), ("R7\n10к", 13.3, 47.4, "right"), ("Q3\nIRF540N", 70.6, 35, "left")):
            say(t, x, y, ha=ha)
        for q, x, y in (("Q1", 21, 30.6), ("Q2", 37, 30.6), ("Q4", 21, 47.4)):
            say(q, x, y, 7, weight="bold")
        for part in ("Q1", "Q2", "Q4"):
            for pin, (_, x, y) in PARTS[part][1].items():
                dx, dy = ({"C": (1.9, 0.3), "B": (0, 2.1), "E": (1.9, -0.3)} if part == "Q4" else {"C": (0, -1.9), "B": (0, -1.9), "E": (1.9, 0.4)})[pin]
                say(pin, x + dx, y + dy, 6.5, weight="bold")
        for pin, dx, dy in (("G", -1.9, 0), ("D", 1.9, -0.4), ("S", -1.9, 0.4)):
            _, x, y = PARTS["Q3"][1][pin]
            say(pin, x + dx, y + dy, 6.5, weight="bold")
        for n, t, dx, dy in (("GPIO25", "GPIO25", 0.5, -2.3), ("GPIO33", "GPIO33", 0.5, 2.2), ("GND ESP32", "GND", 0, -2), ("+12 В", "+12 В", 0, 3), ("−12 В", "минус 12 В", -1.5, -3), ("диоды +", "диоды +", 0, 3.2),
                             ("диоды −", "диоды −", 0, 3.2), ("лазер −", "лазер −", 0, -2.6), ("+5 В", "+5 В", 0, -2.6), ("лазер +", "лазер +", 0, -2.6), ("−5 В", "минус 5 В", 0, -2.6)):
            _, x, y = WIRES[n]
            say(t, x + dx, y + dy, 6)
    for name, (net, x, y, drill) in holes().items():
        a.add_patch(Circle((m(x), y), drill / 2, fc="white", ec="black", lw=0.6, zorder=6))
        if copper:
            a.plot([m(x) - 1.6, m(x) + 1.6], [y, y], color="black", lw=0.3, zorder=6), a.plot([m(x)] * 2, [y - 1.6, y + 1.6], color="black", lw=0.3, zorder=6)
    a.text(W / 2, -8, "медь: серые полосы снять" if copper else "сторона деталей", fontsize=9, ha="center", va="center")
    y = H + 12
    a.plot([45, 95], [y, y], color="black", lw=0.6)
    for i in range(6):
        a.plot([45 + 10 * i] * 2, [y - 1.5, y + 1.5], color="black", lw=0.6)
    a.text(W / 2, y + 5, "50 мм", fontsize=8, ha="center", va="center")
    pdf.savefig(f), plt.close(f)


def main():
    wrong, count = check()
    for w in wrong:
        print("wrong:", w)
    if wrong:
        return 1
    h = holes()
    print(f"the board is the circuit: {count} islands, {len(CUTS)} cuts, no jumper; holes: " + ", ".join(f"{sum(v[3] == d for v in h.values())} of {d} mm" for d in (SMALL, LARGE, THICK)))
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    out = Path(__file__).with_name("board.pdf")
    with PdfPages(out) as pdf:
        copper_page(pdf), parts_page(pdf), circuit_page(pdf)
    with PdfPages(out.with_name("print.pdf")) as pdf:
        plain_page(pdf, True), plain_page(pdf, False)
    print(out, "and print.pdf, the two sides alone")
    return 0


if __name__ == "__main__":
    sys.exit(main())

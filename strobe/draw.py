"""Draws schematic.svg, power-stage.svg and timing.svg.

    python draw.py
"""
from pathlib import Path

import values

HERE = Path(__file__).parent
STYLE = """<style>
.w{fill:none;stroke:#1f2933;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.f{fill:#1f2933}.box{fill:#fff;stroke:#1f2933;stroke-width:2}
text{font-family:Segoe UI,Arial,sans-serif;font-size:15px;fill:#1f2933}
.v{font-size:14px;fill:#52606d}.net{font-weight:600;fill:#b42318}.h{font-size:20px;font-weight:600}
.led{fill:#f7c948;stroke:#1f2933;stroke-width:1.5}.las{fill:#e12d39;stroke:#1f2933;stroke-width:1.5}
.rows{fill:#d9e2ec;stroke:#829ab1;stroke-width:1.5}.open{fill:#c6f7e2}.dash{stroke-dasharray:5 5;stroke:#52606d;stroke-width:1.5;fill:none}
</style>"""


class Svg:
    def __init__(self, w, h, title):
        self.w, self.h, self.out = w, h, [f"<title>{title}</title>", STYLE, f'<rect width="{w}" height="{h}" fill="#fff"/>']

    def add(self, s):
        self.out.append(s)

    def save(self, name):
        body = "\n".join(self.out)
        (HERE / name).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" role="img">\n{body}\n</svg>\n',
            encoding="utf-8", newline="\n")

    def text(self, x, y, s, cls="", anchor="start"):
        s = s.replace("&", "&amp;").replace("<", "&lt;")
        self.add(f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}">{s}</text>')

    def wire(self, *p):
        self.add('<path class="w" d="M' + "L".join(f"{x} {y}" for x, y in p) + '"/>')

    def dot(self, x, y):
        self.add(f'<circle class="f" cx="{x}" cy="{y}" r="4"/>')

    def box(self, x, y, w, h):
        self.add(f'<rect class="box" x="{x}" y="{y}" width="{w}" height="{h}" rx="3"/>')

    def gnd(self, x, y):
        self.wire((x, y), (x, y + 10))
        for i, r in enumerate((13, 8, 3)):
            self.wire((x - r, y + 10 + 5 * i), (x + r, y + 10 + 5 * i))

    def rail(self, x, y, name):
        self.wire((x, y), (x, y - 12))
        self.wire((x - 12, y - 12), (x + 12, y - 12))
        self.text(x, y - 18, name, "net", "middle")

    # two-terminal parts: from (x, y) along +x (h) or +y (v), 60 long
    def resistor(self, x, y, d="h"):
        if d == "h":
            self.wire((x, y), (x + 10, y)), self.box(x + 10, y - 8, 40, 16), self.wire((x + 50, y), (x + 60, y))
        else:
            self.wire((x, y), (x, y + 10)), self.box(x - 8, y + 10, 16, 40), self.wire((x, y + 50), (x, y + 60))

    def cap(self, x, y, d="h", polar=False):
        if d == "h":
            self.wire((x, y), (x + 26, y)), self.wire((x + 34, y), (x + 60, y))
            self.wire((x + 26, y - 14), (x + 26, y + 14)), self.wire((x + 34, y - 14), (x + 34, y + 14))
        else:
            self.wire((x, y), (x, y + 26)), self.wire((x, y + 34), (x, y + 60))
            self.wire((x - 14, y + 26), (x + 14, y + 26)), self.wire((x - 14, y + 34), (x + 14, y + 34))
            if polar:
                self.text(x - 24, y + 24, "+")

    def diode_up(self, x, y, kind):
        """60 tall from (x, y): the cathode at the top."""
        self.wire((x, y), (x, y + 60))
        self.add(f'<path class="box" d="M{x - 11} {y + 40}L{x + 11} {y + 40}L{x} {y + 21}Z"/>')
        bar = {"schottky": [(x - 11, y + 26), (x - 11, y + 21), (x + 11, y + 21), (x + 11, y + 16)],
               "tvs": [(x - 15, y + 26), (x - 11, y + 21), (x + 11, y + 21), (x + 15, y + 16)]}[kind]
        self.wire(*bar)

    def led_down(self, x, y):
        """60 tall from (x, y): the anode at the top."""
        self.wire((x, y), (x, y + 60))
        self.add(f'<path class="led" d="M{x - 12} {y + 20}L{x + 12} {y + 20}L{x} {y + 40}Z"/>')
        self.wire((x - 12, y + 40), (x + 12, y + 40))
        for k in (0, 9):
            self.wire((x - 18, y + 24 + k), (x - 32, y + 15 + k))
            self.wire((x - 32, y + 15 + k), (x - 26, y + 16 + k))
            self.wire((x - 32, y + 15 + k), (x - 30, y + 21 + k))

    def mosfet(self, x, y):
        """Gate at (x, y); drain (x + 40, y - 40), source (x + 40, y + 40)."""
        self.wire((x, y), (x + 14, y)), self.wire((x + 14, y - 18), (x + 14, y + 18))
        for a, b in ((-20, -10), (-5, 5), (10, 20)):
            self.wire((x + 20, y + a), (x + 20, y + b))
        self.wire((x + 20, y - 15), (x + 40, y - 15), (x + 40, y - 40))
        self.wire((x + 20, y), (x + 40, y), (x + 40, y + 40))
        self.wire((x + 20, y + 15), (x + 40, y + 15))
        self.add(f'<path class="f" d="M{x + 21} {y}L{x + 30} {y - 5}L{x + 30} {y + 5}Z"/>')


def channel(s, y, u, q, r_in, r_gate, r_off, one_shot):
    """From the ESP32's pin to the MOSFET's drain, at height y."""
    if one_shot:
        s.wire((250, y), (290, y)), s.cap(290, y)
        s.text(320, y - 24, one_shot, "", "middle"), s.text(320, y + 34, "1 µF X7R", "v", "middle")
        s.wire((350, y), (450, y))
    else:
        s.wire((250, y), (290, y)), s.resistor(290, y), s.wire((350, y), (450, y))
        s.text(320, y - 16, "R17", "", "middle"), s.text(320, y + 26, "1 kΩ", "v", "middle")
    s.dot(400, y), s.resistor(400, y, "v"), s.gnd(400, y + 60)
    s.text(414, y + 34, r_in), s.text(414, y + 52, "10 kΩ", "v")
    s.box(450, y - 32, 130, 64)
    s.text(515, y - 6, u, "", "middle"), s.text(515, y + 14, "½ TC4427A", "v", "middle")
    s.rail(515, y - 32, "+12V"), s.gnd(515, y + 32)
    s.resistor(580, y), s.text(610, y - 16, r_gate, "", "middle"), s.text(610, y + 26, "22 Ω", "v", "middle")
    s.wire((640, y), (730, y)), s.dot(680, y), s.resistor(680, y, "v"), s.gnd(680, y + 60)
    s.text(694, y + 34, r_off), s.text(694, y + 52, "100 kΩ", "v")
    s.mosfet(730, y), s.gnd(770, y + 40)
    s.text(784, y + 6, q), s.text(784, y + 24, "IRLZ44N", "v")


def power_stage():
    s = Svg(1290, 950, "EasyScanner strobe: a power stage")
    s.text(40, 40, "A power stage for the strobe: three LED strings and a laser (a draft)", "h")
    # power
    s.box(40, 100, 130, 90), s.text(105, 132, "12 V, 3 A", "", "middle"), s.text(105, 152, "HW-443 set", "v", "middle"), s.text(105, 170, "to 12 V", "v", "middle")
    s.text(158, 122, "+", "", "middle"), s.text(158, 186, "−", "", "middle")
    s.wire((170, 116), (200, 116)), s.box(200, 108, 50, 16), s.wire((200, 116), (250, 116)), s.text(225, 98, "F1", "", "middle"), s.text(225, 144, "PTC 5 A", "v", "middle")
    s.wire((170, 180), (190, 180)), s.gnd(190, 180)
    s.wire((250, 116), (400, 116)), s.dot(300, 116), s.diode_up(300, 116, "tvs"), s.gnd(300, 176), s.text(318, 150, "D5"), s.text(318, 168, "P6KE15A", "v")
    s.dot(360, 116), s.rail(360, 116, "+12V")
    s.wire((400, 116), (480, 116)), s.box(415, 108, 50, 16), s.wire((415, 116), (465, 116)), s.text(440, 98, "F2", "", "middle"), s.text(440, 144, "PTC 0.5 A", "v", "middle")
    s.resistor(480, 116), s.text(510, 98, "R1", "", "middle"), s.text(515, 144, "4.7 Ω, 5 W", "v", "middle")
    s.wire((540, 116), (750, 116))
    for x, n in ((600, "C1"), (690, "C2")):
        s.dot(x, 116), s.cap(x, 116, "v", polar=True), s.gnd(x, 176), s.text(x + 18, 138, n)
        s.text(x + 18, 168, "2200 µF", "v")
    s.dot(750, 116), s.rail(750, 116, "+LED")
    # ESP32
    s.box(60, 330, 190, 530)
    s.text(155, 362, "U1", "", "middle"), s.text(155, 384, "ESP32-DevKitC", "", "middle"), s.text(155, 404, "USB: 5 V, flashing", "v", "middle")
    for y, pin, name in ((480, "GPIO25", "A"), (540, "GPIO26", "B"), (580, "GPIO27", "C"), (770, "GPIO33", "D")):
        s.text(240, y + 5, pin, "", "end"), s.text(160, y + 5, name, "v", "end")
    s.wire((155, 860), (155, 875)), s.gnd(155, 875)
    s.text(76, 846, "GND", "v")
    s.wire((60, 440), (40, 440)), s.rail(40, 440, "+5V"), s.text(68, 445, "5V", "v")
    # an LED output
    channel(s, 480, "U2A", "Q1", "R2", "R5", "R8", "C3")
    s.wire((770, 440), (770, 400)), s.dot(770, 400), s.led_down(770, 340), s.text(790, 366, "LED A"), s.text(790, 384, "string", "v")
    s.resistor(770, 280, "v"), s.text(786, 306, "R11"), s.text(786, 324, "sets the current", "v")
    s.wire((770, 280), (770, 250)), s.dot(770, 250), s.rail(770, 250, "+LED")
    s.wire((770, 400), (920, 400), (920, 340)), s.diode_up(920, 280, "schottky"), s.wire((920, 280), (920, 250), (770, 250))
    s.text(940, 306, "D1"), s.text(940, 324, "1N5819", "v")
    # B and C
    for y in (540, 580):
        s.wire((250, y), (270, y)), s.add(f'<path class="f" d="M268 {y - 5}L280 {y}L268 {y + 5}Z"/>')
    s.text(290, 603, "B: the same through C4, U2B, Q2, R12, D2", "v")
    s.text(290, 623, "C: the same through C5, U3A, Q3, R13, D3", "v")
    # the laser
    channel(s, 770, "U3B", "Q4", "R14", "R15", "R16", None)
    s.wire((770, 730), (770, 710)), s.box(715, 666, 110, 44), s.add('<circle class="las" cx="732" cy="688" r="7"/>')
    s.text(746, 686, "Line laser"), s.text(746, 703, "5 V module", "v")
    s.wire((770, 666), (770, 652)), s.wire((770, 652), (784, 630)), s.dot(770, 652), s.dot(770, 628), s.text(794, 646, "S1, laser off")
    s.wire((770, 628), (770, 620)), s.rail(770, 620, "+5V")
    # notes
    x, y = 960, 420
    lines = [("", "Notes"),
             ("v", "C3–C5 are the hardware limit: a pin that"),
             ("v", f"hangs high lights an LED for {values.one_shot()[1] * 1e3:.0f} ms at most."),
             ("v", "The laser has none, so that it can stay on."),
             ("", ""),
             ("v", "R11–R13: python values.py --led VOLTS AMPS."),
             ("v", "One for each LED string, never left out."),
             ("", ""),
             ("v", "100 nF + 1 µF at pins 6 and 3 of U2 and U3."),
             ("v", "TC4427A: 2 IN A, 7 OUT A, 4 IN B, 5 OUT B,"),
             ("v", "6 VDD, 3 GND."),
             ("", ""),
             ("v", "One ground: 12 V, ESP32, drivers, laser."),
             ("v", "LED current returns to C1 and C2 by its"),
             ("v", "own thick wire, not through the ESP32."),
             ("", ""),
             ("v", "Orbiter-Simple has U1–U3, Q1–Q4 and their"),
             ("v", "resistors: OUT A–D. power-stage.md says what to add.")]
    for i, (c, t) in enumerate(lines):
        s.text(x, y + 21 * i, t, c)
    s.save("power-stage.svg")


def schematic():
    s = Svg(1000, 520, "EasyScanner strobe: circuit")
    s.text(40, 40, "EasyScanner strobe: four control outputs", "h")
    s.box(60, 90, 190, 370)
    s.text(155, 122, "ESP32-DevKitC", "", "middle"), s.text(155, 142, "powered over USB", "v", "middle")
    s.box(560, 150, 60, 310), s.text(590, 138, "J1", "", "middle")
    for i, (pin, name) in enumerate((("GPIO25", "A"), ("GPIO26", "B"), ("GPIO27", "C"), ("GPIO33", "D"))):
        y = 180 + 60 * i
        s.text(240, y + 5, pin, "", "end"), s.wire((250, y), (290, y)), s.resistor(290, y), s.wire((350, y), (560, y))
        s.text(320, y - 14, "220 Ω", "v", "middle"), s.text(590, y + 5, name, "", "middle")
        # each pull-down on a column of its own, down to one ground line
        x = 400 + 40 * i
        s.dot(x, y), s.wire((x, y), (x, 390)), s.resistor(x, 390, "v")
    s.wire((400, 450), (520, 450)), s.dot(460, 450), s.wire((460, 450), (460, 490)), s.dot(460, 490), s.gnd(460, 490)
    s.text(385, 425, "10 kΩ", "v", "end")
    s.text(590, 435, "GND", "", "middle"), s.wire((250, 490), (590, 490), (590, 460)), s.wire((155, 460), (155, 490), (250, 490))
    s.add('<rect class="dash" x="680" y="150" width="270" height="310" rx="6"/>')
    s.text(815, 180, "Your switches and loads", "", "middle")
    for i, t in enumerate(("A, B, C: LEDs", "D: the laser", "", "high, 3.3 V: on", "low: off, also while the ESP32", "starts or is not programmed", "", "at most 5 mA an output,", "GND joined to the loads' supply")):
        s.text(815, 215 + 25 * i, t, "v", "middle")
    s.wire((620, 305), (668, 305)), s.add('<path class="f" d="M666 299L680 305L666 311Z"/>')
    s.save("schematic.svg")


def timing():
    exposure, pulse, laser = 33.0, values.PULSE * 1e3, 1.5
    frame, skew = values.FRAME_MS, values.SKEW_MS
    x0, scale = 150, 9.2
    s = Svg(1140, 470, "The camera's rows and the flashes")
    x = lambda ms: x0 + ms * scale
    s.text(40, 34, f"Three frames of the A23: exposure {exposure:.0f} ms, readout {skew:.0f} ms, a frame every {frame:.2f} ms", "h")
    top, bottom = 80, 250
    s.text(40, top + 14, "first row", "v"), s.text(40, bottom, "last row", "v")
    lo, hi = values.window_ms(exposure)
    for n in range(3):
        t = n * frame
        s.add(f'<path class="rows" d="M{x(t):.1f} {top}L{x(t + exposure):.1f} {top}L{x(t + exposure + skew):.1f} {bottom}L{x(t + skew):.1f} {bottom}Z"/>')
        s.add(f'<rect class="open" x="{x(t + lo):.1f}" y="{top}" width="{(hi - lo) * scale:.1f}" height="{bottom - top}"/>')
        s.add(f'<path class="dash" d="M{x(t + lo):.1f} {top}V395M{x(t + hi):.1f} {top}V395"/>')
        at = t + (lo + hi) / 2
        s.add(f'<rect class="led" x="{x(at - pulse / 2):.1f}" y="300" width="{pulse * scale:.1f}" height="30"/>')
        if n % 2 == 0:
            s.add(f'<rect class="las" x="{x(at - laser / 2):.1f}" y="355" width="{laser * scale:.1f}" height="30"/>')
        s.text(x(t + 9), top + 24, f"frame {n}", "")
        s.text(x(t + (lo + hi) / 2), top - 10, "all rows open", "v", "middle")
    s.text(40, 320, "LEDs"), s.text(40, 375, "Laser")
    s.wire((x0, 330), (1110, 330)), s.wire((x0, 385), (1110, 385))
    s.text(40, 430, f"In the {hi - lo:.1f} ms when every row is open, a flash reaches all of them at the same moment: a {pulse:.0f} ms pulse may be "
           f"{(hi - lo - pulse) / 2:.1f} ms early or late.", "v")
    s.text(40, 452, "The laser fires in every other frame; the difference of two neighbours is the line alone.", "v")
    s.save("timing.svg")


if __name__ == "__main__":
    schematic()
    power_stage()
    timing()

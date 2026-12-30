"""Check what was exported and what it makes when it is put together.

    python check.py              # exits with 1 if anything is wrong

The meshes: closed (every edge between exactly two faces, once each way), one piece, as big as the solid they were made from.
The assembly: every pair of its parts intersected by the CAD kernel, as drawn, over the hinge's range, and with a narrow thin
and a wide thick phone; the room left for the LEDs, and nothing but it in front of the lenses.
"""
import math
import sys
from itertools import combinations
from pathlib import Path

import cadquery as cq
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'assembly'))
import build_assembly as ba  # noqa: E402
import bought  # noqa: E402
import handle  # noqa: E402
import layout  # noqa: E402
import phone_mount  # noqa: E402

TOO_MUCH = 0.5          # mm3
# One in the other as drawn: an insert is melted into a hole narrower than its knurl, the laser clamp's screw cuts into the
# ball's tapped hole, and the phone clamp's screw is not turned to where its thread meets the jaw's.
FORCED = ({'insert'}, {'laser mount ball', 'laser clamp screw'}, {'phone clamp upper', 'phone clamp screw'})
SMALL = dict(width=70.0, height=145.0, thick=7.0, lens_x=22.0, lens_top=18.0, corner=8.0)
LARGE = dict(width=80.0, height=170.0, thick=10.0, lens_x=26.0, lens_top=18.0, corner=10.0)


def mesh(path):
    """(what is wrong or None, triangles, volume in cm3) of a binary STL."""
    raw = np.frombuffer(path.read_bytes(), np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), offset=84)['v']
    points, at = np.unique(raw.reshape(-1, 3), axis=0, return_inverse=True)
    t = at.reshape(-1, 3)
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
    edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]).astype(np.int64)
    there, back = edges[:, 0] * len(points) + edges[:, 1], edges[:, 1] * len(points) + edges[:, 0]
    v = raw.astype(float)
    volume = np.einsum('ij,ij->i', v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6000
    # pieces: join the corners along the edges until nothing changes
    label = np.arange(len(points))
    while True:
        low = np.minimum(label[edges[:, 0]], label[edges[:, 1]])
        new = label.copy()
        np.minimum.at(new, edges[:, 0], low), np.minimum.at(new, edges[:, 1], low)
        if (new == label).all():
            break
        label = new
    pieces = len(np.unique(label[t]))
    odd = len(np.setxor1d(there, back)) + len(there) - len(np.unique(there))
    wrong = f'{odd} open or doubled edges' if odd else f'{pieces} pieces' if pieces != 1 else 'inside out' if volume <= 0 else None
    return wrong, len(t), volume


def overlap(a, b):
    p, q = a.BoundingBox(), b.BoundingBox()
    if min(p.xmax - q.xmin, q.xmax - p.xmin, p.ymax - q.ymin, q.ymax - p.ymin, p.zmax - q.zmin, q.zmax - p.zmin) <= 0:
        return 0.0
    return a.intersect(b).Volume()


def clashes(placed, moved=lambda name: True):
    """Pairs of parts that share more than TOO_MUCH, at least one of them `moved`."""
    found = []
    for (a, (one, _)), (b, (other, _)) in combinations(placed.items(), 2):
        forced = any(all(word in a.lower() or word in b.lower() for word in words) for words in FORCED)
        if forced or not (moved(a) or moved(b)):
            continue
        v = overlap(one, other)
        if v > TOO_MUCH:
            found.append(f'{a} / {b}: {v:.1f} mm3')
    return found


def sight(eye):
    """What the camera sees up to 500 mm, from 2 mm before its lens on."""
    o, t = layout.lens(eye), -layout.SIDE[eye] * layout.TURN
    along, across = (math.tan(h) for h in layout.half_angles())
    view = cq.Workplane('XY', origin=(0, 0, 2)).rect(2 * 2 * across, 2 * 2 * along).workplane(offset=498).rect(1000 * across, 1000 * along).loft().val()
    return view.moved(cq.Location(cq.Plane(origin=tuple(o), xDir=(math.cos(math.radians(t)), -math.sin(math.radians(t)), 0),
                                           normal=(math.sin(math.radians(t)), math.cos(math.radians(t)), 0))))


if __name__ == '__main__':
    bad = 0

    def say(what, wrong):
        global bad
        bad += bool(wrong)
        print(f'{what:52s} {"; ".join(wrong) if wrong else "ok"}', flush=True)

    for path in sorted([*(HERE / 'export').glob('*.stl'), *(HERE / 'phone-mount' / 'export').glob('*.stl')]):
        wrong, count, volume = mesh(path)
        say(f'{path.name}, {count} triangles, {volume:.1f} cm3', [wrong] if wrong else [])

    clamp, _ = bought.phone_clamp()
    mounts = phone_mount.parts(clamp['Phone Clamp Lower'][0])
    grip = handle.parts(handle.defaults(), checkered=False)
    a23, turn = dict(layout.PHONES), layout.TURN
    own = lambda name: name.endswith((' a', ' b')) or name.startswith('Tube')
    placed = ba.parts(mounts, grip)
    say(f'as drawn, {len(placed)} parts', clashes(placed))
    say("nothing in the cameras' sight", [f'{n} / camera {e}' for e in 'ab' for n, (s, _) in placed.items() if overlap(s, sight(e)) > TOO_MUCH])
    (x0, x1), (y0, y1), (z0, z1) = ba.LEDS
    leds = cq.Solid.makeBox(x1 - x0, y1 - y0, z1 - z0, cq.Vector(x0, y0, z0))
    say("the LEDs' room is free", [n for n, (s, _) in placed.items() if overlap(s, leds) > 0] + [f'camera {e}' for e in 'ab' if overlap(leds, sight(e)) > 0])
    big = placed | ba.laser(handle.defaults(), 21.6, 120.0)
    say('a 21.6 mm pointer, 120 mm long', clashes(big, lambda n: n.startswith('Laser')))
    for what, phones, angle in [(f'turned {t} deg', a23, float(t)) for t in (0, 5, 15)] + [
            ('phones of 70 x 145 x 7', dict(a=SMALL, b=SMALL), turn), ('phones of 80 x 170 x 10', dict(a=LARGE, b=LARGE), turn)]:
        layout.PHONES, layout.TURN = phones, angle
        say(what, clashes(ba.parts(mounts, grip), own))
    sys.exit(bad > 0)

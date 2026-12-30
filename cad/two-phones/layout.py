"""Where everything stands on the two-phone mount, and what follows from it: where to set the phones on the tube, what both
cameras see, and what a turn of one phone in its mount costs in the scan.

    python layout.py            # the numbers of README.md, and geometry.svg

Set PHONES to what was measured on yours, BASELINE and TURN to what you want. The assembly and the checks take them from here.

The mount's frame, mm: X along the tube to the operator's right, Y forward (where the cameras and the laser look), Z up; the
tube's axis runs through the origin, the laser's plane is X = 0. Phone a is on the left, seen from behind.
"""
import math
from pathlib import Path

import numpy as np

# width, height, thick: of the phone without a case. lens_x: from its middle line to the main camera, towards the edge that is
# on the left looking at its back. lens_top: from its top edge down to it. corner: the radius of its bottom corners, seen from
# the front. The Galaxy A23's size is the maker's; its lens_x, lens_top and corner are estimates, to be measured.
A23 = dict(width=76.9, height=165.4, thick=8.4, lens_x=24.0, lens_top=18.0, corner=10.0)
PHONES = {'a': A23, 'b': A23}
BASELINE = 180.0                # between the two lenses, along the tube
TURN = 12.0                     # each phone turned in, deg (the hinge's scale)
IMAGE, FX = (1440, 1080), 1097.0   # the stream's picture, its long side along the phone, and the A23's focal length in it, px
NEAR, MID, FAR = 300.0, 350.0, 450.0   # working distances, from the lenses' middle

# The phone mount in its own frame (phone-mount/models/phone_mount.py, which checks them against itself): y along the tube to
# its outer end, z out of the tube.
TUBE = 25.0
GAP = 10.5                      # the sole of the mount's body above the tube's face
HINGE = (-25.4, -4.1)           # (y, z) of the hinge's axis
JAW_Y = 29.6                    # the fixed jaw's face
REST_Z = 10.15                  # what the phone's screen lies on
JAWS_X, JAW_MARGIN = -31.0, 2.0   # the jaws' lower end; how far above the rounding of the phone's corners it stays
BASE_Y = (-29.5, 35.0)          # the base's ends along the tube
SIDE = {'a': -1, 'b': 1}


def turned(y, z, turn):
    """(y, z) of a point of the mount's body after the hinge is turned: the outer end swings away from the tube."""
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    dy, dz = y - HINGE[0], z - HINGE[1]
    return HINGE[0] + c * dy - s * dz, HINGE[1] + s * dy + c * dz


def lean(phone):
    """The jaws' lips lean in over the phone: how far off the jaws' faces a phone thicker than 7.6 mm stays, on each side."""
    return max(0.0, 0.25 * (phone['thick'] - 7.6))


def middle(phone):
    """y of the phone's middle line in its mount's frame."""
    return JAW_Y - lean(phone) - phone['width'] / 2


def lens_in_mount(eye, phone):
    """(y, z, height) of the lens in its mount's frame, the hinge at 0 deg. Both lenses are off the phones' middle to the
    operator's right: outwards on b, inwards on a."""
    y = middle(phone) + SIDE[eye] * phone['lens_x']
    return y, REST_Z + phone['thick'], bottom(phone) + phone['height'] - phone['lens_top']


def bottom(phone):
    """The height of the phone's lower edge: as high in the jaws as they hold it along their whole length."""
    return JAWS_X - JAW_MARGIN - phone['corner']


def node(eye, phones=PHONES, baseline=BASELINE, turn=TURN):
    """X of the mount's own origin on the tube, so that the lens comes to half the baseline from the laser's plane."""
    y, z, _ = lens_in_mount(eye, phones[eye])
    return SIDE[eye] * (baseline / 2 - turned(y, z, turn)[0])


def lens(eye, phones=PHONES, baseline=BASELINE, turn=TURN):
    y, z, up = lens_in_mount(eye, phones[eye])
    return np.array([SIDE[eye] * baseline / 2, turned(y, z, turn)[1] + GAP + TUBE / 2, up])


def camera(eye, turn=TURN):
    """The camera's axes in the mount's frame, as columns: the picture's x (down the phone), its y (to the operator's left:
    the sensor lies a quarter turn from upright) and forward."""
    t = -SIDE[eye] * math.radians(turn)
    return np.array([[0, 0, -1], [-math.cos(t), math.sin(t), 0], [math.sin(t), math.cos(t), 0]], float).T


def b_in_a(**kw):
    """`b_in_a` of pair.json as the drawing has it: x_a = r x_b + t."""
    turn = kw.get('turn', TURN)
    A, B = camera('a', turn), camera('b', turn)
    return A.T @ B, A.T @ (lens('b', **kw) - lens('a', **kw))


def half_angles():
    return math.atan(IMAGE[0] / 2 / FX), math.atan(IMAGE[1] / 2 / FX)     # along the phone, across it


def shared(distance, baseline=BASELINE, turn=TURN):
    """What both pictures share across, in the plane `distance` before the lenses' middle and square to the view: mm, and the
    smaller of the two cameras' shares of its own picture; and from where to where."""
    half, strips = half_angles()[1], []
    front = (lens('a', baseline=baseline, turn=turn)[1] + lens('b', baseline=baseline, turn=turn)[1]) / 2
    for eye in 'ab':
        at, t = lens(eye, baseline=baseline, turn=turn), -SIDE[eye] * math.radians(turn)
        deep = distance + front - at[1]
        strips.append((at[0] + deep * math.tan(t - half), at[0] + deep * math.tan(t + half)))
    (a0, a1), (b0, b1) = strips
    lo, hi = max(a0, b0), min(a1, b1)
    wide = max(hi - lo, 0)
    return wide, wide / max(a1 - a0, b1 - b0), (lo, hi)


def spin(axis, deg):
    """A rotation about an axis of the mount's frame."""
    a = np.asarray(axis, float)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(math.radians(deg)) * k + (1 - math.cos(math.radians(deg))) * k @ k


def cost(turn_of_b=np.eye(3), shift_of_b=np.zeros(3), turn_of_laser=np.eye(3), distance=MID):
    """What the scan gets wrong when something moved since the calibration, over 200 mm of the laser's line, mm (the largest):
    `laser_a`, `laser_b`: how far a point of one camera's laser line is off (in depth, in all); `stereo`: a point found in both
    pictures; `miss`: how far past each other the two lines of sight go, in px of the picture."""
    la, lb = lens('a'), lens('b')
    source = np.array([0.0, 15.0, 65.0])
    out = dict(laser_a=(0.0, 0.0), laser_b=(0.0, 0.0), stereo=(0.0, 0.0), miss=0.0)
    keep = lambda key, e: out.update({key: max(out[key], (abs(e[1]), float(np.linalg.norm(e))), key=lambda v: v[1])})
    deep = (la[1] + lb[1]) / 2 + distance
    for up in np.linspace(-100, 100, 9):
        # the laser's plane turned about its source: where its line now falls
        n = turn_of_laser @ np.array([1.0, 0, 0])
        p = np.array([0, deep, lb[2] + up])
        p[0] = source[0] - (n[1:] @ (p[1:] - source[1:])) / n[0]
        # what b saw, through a camera that is not where it was: its ray as the calibration takes it
        seen = turn_of_b.T @ (p - lb - shift_of_b)
        rays = {'laser_a': (la, p - la), 'laser_b': (lb, seen)}
        for key, (o, d) in rays.items():
            keep(key, o - d * o[0] / d[0] - p)         # onto the plane X = 0 of the calibration
        d1, d2 = (d / np.linalg.norm(d) for _, d in rays.values())
        m = np.array([[1, -d1 @ d2], [d1 @ d2, -1]])
        s, t = np.linalg.solve(m, [d1 @ (lb - la), d2 @ (lb - la)])
        p1, p2 = la + s * d1, lb + t * d2
        keep('stereo', (p1 + p2) / 2 - p)
        out['miss'] = max(out['miss'], float(np.linalg.norm(p2 - p1)) / t * FX)
    return out


AXES = {'the vertical': (0, 0, 1), 'the tube': (1, 0, 0), 'the view': (0, 1, 0)}


def tables(deg=0.05, mm=0.1):
    rows = [(f'b turned about {name}, {deg} deg', cost(turn_of_b=spin(axis, deg))) for name, axis in AXES.items()]
    rows += [(f'b moved along {name}, {mm} mm', cost(shift_of_b=mm * np.array(axis, float))) for name, axis in AXES.items()]
    rows += [(f'the laser turned about {name}, {deg} deg', cost(turn_of_laser=spin(axis, deg)))
             for name, axis in AXES.items() if name != 'the tube']
    return rows


def report():
    r, t = b_in_a()
    print(f'baseline {BASELINE:.0f} mm, each phone turned in {TURN:.0f} deg')
    for eye in 'ab':
        x = node(eye)
        ends = sorted(x + SIDE[eye] * v for v in BASE_Y)
        at = lens(eye)
        print(f'phone {eye}: the base on the tube from X {ends[0]:+.1f} to {ends[1]:+.1f}, the lens at X {at[0]:+.1f}, Y {at[1]:+.1f}, Z {at[2]:+.1f}')
    print('b_in_a: t_mm', np.round(t, 1).tolist(), 'r', np.round(r, 4).tolist())
    for d in (NEAR, MID, FAR):
        wide, part, _ = shared(d)
        angle = math.degrees(math.atan(BASELINE / 2 / d))
        print(f'at {d:.0f} mm: both see {wide:.0f} mm across, {100 * part:.0f} % of the picture; the line up to '
              f'{2 * d * math.tan(half_angles()[0]):.0f} mm long; laser to camera {angle:.1f} deg; a pixel is '
              f'{(d * d + BASELINE ** 2 / 4) / (BASELINE / 2) / FX:.2f} mm of depth by the laser')
    print('\nshared part of the picture, %, at', NEAR, MID, FAR)
    for base in (160, 180, 200):
        for turn in (0, 5, 10, 12, 15):
            print(f'  baseline {base}, turned {turn:2d}: ' + ' / '.join(f'{100 * shared(d, base, turn)[1]:.0f}' for d in (NEAR, MID, FAR)))
    print(f'\nat {MID:.0f} mm, mm off in depth (in all)   a\'s laser   b\'s laser      stereo   lines of sight apart, px')
    for name, c in tables():
        print(f'  {name:44s}' + ''.join(f'{c[k][0]:6.2f} ({c[k][1]:.2f})' for k in ('laser_a', 'laser_b', 'stereo')) + f'{c["miss"]:8.2f}')


def drawing(path):
    """The mount from above, what each camera sees, and the working range."""
    scale, edge = 1.0, 20
    x0, x1, y0, y1 = -300, 300, -45, 530
    px = lambda x, y: (edge + (x - x0) * scale, edge + (y1 - y) * scale)
    poly = lambda pts, **kw: ('<polygon points="' + ' '.join(f'{a:.1f},{b:.1f}' for a, b in (px(*p) for p in pts)) + '" '
                              + ' '.join(f'{k.replace("_", "-")}="{v}"' for k, v in kw.items()) + '/>')
    line = lambda p, q, **kw: ('<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" '.format(*px(*p), *px(*q))
                               + ' '.join(f'{k.replace("_", "-")}="{v}"' for k, v in kw.items()) + '/>')
    text = lambda x, y, s, anchor='middle', size=12, fill='#333': (
        '<text x="{:.1f}" y="{:.1f}" text-anchor="{}" font-size="{}" fill="{}">{}</text>'.format(*px(x, y), anchor, size, fill, s))
    half = half_angles()[1]
    out, at = [], {eye: lens(eye) for eye in 'ab'}
    front = (at['a'][1] + at['b'][1]) / 2
    colour = {'a': '#2f6fb3', 'b': '#c47a1c'}
    reach = front + FAR + 25
    for eye in 'ab':
        o, t = at[eye], -SIDE[eye] * math.radians(TURN)
        far = [(o[0] + (reach - o[1]) * math.tan(t + s * half), reach) for s in (-1, 1)]
        out.append(poly([(o[0], o[1]), *far], fill=colour[eye], fill_opacity=0.13, stroke=colour[eye], stroke_width=0.8))
        out.append(line((o[0], o[1]), (o[0] + (reach - o[1]) * math.tan(t), reach), stroke=colour[eye], stroke_width=0.8, stroke_dasharray='8 3 2 3'))
    out.append(line((0, 15), (0, reach), stroke='#d11', stroke_width=2))
    for d in (NEAR, MID, FAR):
        wide, part, (lo, hi) = shared(d)
        y = front + d
        out.append(line((lo, y), (hi, y), stroke='#222', stroke_width=1.4))
        out.append(text(lo - 6, y - 4, f'{d:.0f} mm', 'end'))
        out.append(text(8, y + 5, f'both see {wide:.0f} mm, {100 * part:.0f} %', 'start'))
    tube = [node(e) + SIDE[e] * (BASE_Y[1] + 5) for e in 'ab']
    out.append(poly([(tube[0], -12.5), (tube[1], -12.5), (tube[1], 12.5), (tube[0], 12.5)], fill='#ccc', stroke='#555'))
    for eye in 'ab':
        p, s, x = PHONES[eye], SIDE[eye], node(eye)
        place = lambda y, z: (x + s * y, z + GAP + TUBE / 2)
        out.append(poly([place(v, -GAP) for v in BASE_Y] + [place(v, HINGE[1]) for v in reversed(BASE_Y)], fill='#7d8b73', stroke='#444'))
        y, h, top = middle(p), p['width'] / 2, REST_Z + p['thick']
        body = [turned(*q, TURN) for q in ((y + h, REST_Z), (y + h, top), (y - h, top), (y - h, REST_Z))]
        out.append(poly([place(*q) for q in body], fill='#222', stroke='#000'))
        out.append('<circle cx="{:.1f}" cy="{:.1f}" r="3.5" fill="#fff" stroke="{}" stroke-width="2"/>'.format(*px(*at[eye][:2]), colour[eye]))
        out.append(text(place(*turned(y, 0, TURN))[0], -32, f'phone {eye}, {TURN:.0f}° in', fill=colour[eye]))
    out.append(poly([(-14, -20), (14, -20), (14, 20), (-14, 20)], fill='#444', stroke='#000'))
    out.append(text(0, -32, 'laser', fill='#d11'))
    y = 78
    for x in (-BASELINE / 2, BASELINE / 2):
        out.append(line((x, at['a'][1] + 6), (x, y + 4), stroke='#222', stroke_width=0.7))
    out.append(line((-BASELINE / 2, y), (BASELINE / 2, y), stroke='#222', stroke_width=0.9))
    out.append(text(38, y + 5, f'{BASELINE:.0f} mm between the lenses', size=11))
    w, h = 2 * edge + (x1 - x0) * scale, 2 * edge + (y1 - y0) * scale
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0f} {h:.0f}" font-family="sans-serif">\n'
                    f'<rect width="{w:.0f}" height="{h:.0f}" fill="#fff"/>\n' + '\n'.join(out) + '\n</svg>\n', encoding='utf-8')


if __name__ == '__main__':
    report()
    drawing(Path(__file__).with_name('geometry.svg'))

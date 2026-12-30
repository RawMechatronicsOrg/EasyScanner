"""Handle of the two-phone scanner: a pistol grip under a 25 x 25 mm tube, and a
clamp over the tube with the laser's ball-head collet on top. Four printed
parts: the frame, the clamp and two grip panels.

The frame's top is flat from the tang's tip to the bridge's front face, with a
shallow groove across it that the tube lies in, so the tube goes on and comes
off from above, anywhere along its length. The clamp is an upside-down U over
the tube with an ear on each side, front and back; an M5 x 16 DIN 912 screw
through each ear goes into an M5 x 10 heat-set insert in the frame's top. The
clamp's walls stop short of the frame, so the screws squeeze the tube between
the clamp's roof and the groove's floor. A key under each wall, in the middle,
drops into a pocket in the frame's top beside the groove: the clamp cannot
shift along the tube on the frame, whatever play the screws have in the ears. The tube runs over the middle of the
frame's top, so half the top, bridge and all, is in front of it and half (the
tang) behind it.

The clamp is as long along the tube as the grip is thick, and just long enough
for the collet's thread (Ø28): it prints lying on a side, the U's opening
sideways, with a little support under the thread's lower flank, as the collar
that carried the collet before did. The frame prints lying on a side: the
hollow behind the panels then stands upright, open at the top; the pocket on
the bed needs support under its ledge. (Upside down, on its flat top, it
prints too: the hollow's roofed end is made for that.)

The grip is shaped after a service pistol's: a flat frame raked 18 deg back
towards the operator, so its butt comes under the phones, which sit behind
the tube. The front strap starts a little behind the bridge's front face (the
index finger stops against the bridge), the back strap arches out in its
lower half, and a tang runs back from the bridge over the web of the thumb.
Both straps are rounded across the frame.

A checkered panel sits in a pocket on each side of the frame and stands out of
it, its sides sloping in to the crest. It locks in without screws, like a
battery cover: a tongue at its upper end goes under a lip at the pocket's
upper end, then the lower end is pressed in and two ridges on a flexible beam
(a slot through the panel frees it) snap under a lip at the pocket's lower
end. To take a panel off, lever its lower end up with a small screwdriver in
the notch there; the ridges' upper faces are at 45 deg, so they cam out.
The panels print flat, checkering up, the tongue and the ridges on the bed.
Behind the panels the grip is hollow, right through from one pocket to the
other: a ledge round each pocket carries its panel, and the ends of the pockets,
where the lips are, stay solid. The hollow's lower end is a roof (the frame prints
upside down) of two faces CAVITY_ROOF steep, so it needs no support inside.

Coordinates: tube axis = X through the origin, grip along -Z, +Y is forward
(where the cameras and the laser look); the operator's right is +X.
"""
import math
import sys
from pathlib import Path

import cadquery as cq

import fasteners

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'models'))
import ball_mount  # noqa: E402

PARAMS = {
    'tube': {'default': 25.0, 'min': 15.0, 'max': 40.0, 'step': 0.5},
    'gap': {'default': 0.2, 'min': 0.0, 'max': 0.6, 'step': 0.05},           # groove and clamp to the tube's sides, per side
    'groove': {'default': 4.0, 'min': 1.0, 'max': 10.0, 'step': 0.5},        # how deep the tube sits in the frame's top
    'bridge': {'default': 11.0, 'min': 8.0, 'max': 20.0, 'step': 0.5},       # the frame under the tube: groove floor to the bridge's underside
    'clamp_wall': {'default': 4.0, 'min': 2.5, 'max': 8.0, 'step': 0.5},     # the clamp's roof and walls
    'grip_len': {'default': 105.0, 'min': 80.0, 'max': 130.0, 'step': 1.0},  # the front strap
    'grip_depth': {'default': 50.0, 'min': 40.0, 'max': 60.0, 'step': 0.5},  # front strap to back strap
    'width': {'default': 28.0, 'min': 28.0, 'max': 36.0, 'step': 0.5},       # the frame's thickness = the clamp's length; >= the collet's thread
    'panel': {'default': 2.5, 'min': 1.5, 'max': 5.0, 'step': 0.5},          # each panel's rise above the frame's side
    'rake': {'default': 18.0, 'min': 0.0, 'max': 25.0, 'step': 1.0},         # deg back from straight down
    'insert_d': {'default': 6.4, 'min': 5.8, 'max': 7.0, 'step': 0.1},       # hole for the M5 x 10 heat-set insert (Ø7 knurl)
}
FRONT_UNDER = 2.0               # the bridge overhangs the front strap by this
TANG, TANG_TIP = 18.0, 5.6      # the tang's reach behind the back strap; the rounding of its tip
TANG_DROP = 4.0                 # its underside below the bridge's: a tip thick enough to round more than the straps
WEB_ROUND = 7.0                 # back strap into the tang's underside
BUTT_FRONT, BUTT_BACK = 6.0, 8.0
ARCH, ARCH_AT, ARCH_ROUND = 2.5, 0.4, 60.0   # the back strap's bulge, how far up from the butt, its rounding
STRAP_ROUND = 5.0               # both straps, across the frame
FRONT_TOP_ROUND = 3.0           # the bridge's top front edge
# The clamp: its walls end CLAMP_GAP above the frame's top, so the screws pull its roof down onto the
# tube. The ears are EAR thick; the screws stand SCREW_OUT outside the walls (room for the DIN 912
# head, Ø8.5, beside the walls' foot rounding), the ears' ends are round about them.
CLAMP_GAP, EAR, SCREW_OUT, EAR_END, EAR_ROUND = 0.5, 6.0, 5.5, 5.5, 1.0
SCREW_CLEAR = 5.5               # M5 through the ears
# The keys: under each wall, KEY_W wide along the tube, KEY_DEEP into the frame; their inner faces go on
# the groove's sides. Their pockets are KEY_FIT bigger per side and 0.3 deeper.
KEY_W, KEY_DEEP, KEY_FIT = 8.0, 3.0, 0.15
SCREW_LEN, INSERT_LEN, INSERT_DEEP = 16.0, 10.0, 11.0   # M5 x 16 into an M5 x 10 insert, its hole this deep
# Panel outline on the frame's side, measured along the front strap and back from it. With
# PANEL_EDGE = STRAP_ROUND the pocket's edge comes where the strap's rounding ends.
PANEL_TOP, PANEL_FOOT, PANEL_EDGE = 16.0, 7.0, 5.0
PANEL_ROUND_TOP, PANEL_ROUND_FOOT = 10.0, 8.0
POCKET, FIT = 3.0, 0.15         # the pocket's depth; panel to pocket, per side
PANEL_SLOPE, PANEL_CREST = 2.3, 1.5   # how far the sides lean in from the frame's side to the crest; the crest's rounding
CHECKER_PITCH, CHECKER_DEPTH, CHECKER_ANGLE, CHECKER_BORDER = 2.8, 0.7, 28.0, 2.0
# Locks. Upper end: a tongue under a lip. Lower end: a beam LATCH_BEAM wide, freed from the panel
# by a slot LATCH_SLOT wide and LATCH_LEN long, with two ridges RIDGE_SPAN apart (inner and outer
# ends, from the middle) that stand RIDGE proud of the beam and reach RIDGE_LEAD up from the
# pocket's floor before their 45 deg upper faces. Seated, the beam springs 0.3 to pass the lip
# (~1.5 % bending strain); the notch between the ridges takes a screwdriver.
TONGUE_LEN, TONGUE_W, TONGUE_T = 3.0, 12.0, 1.2
LATCH_BEAM, LATCH_SLOT, LATCH_LEN = 1.2, 1.0, 18.0
RIDGE, RIDGE_LEAD, RIDGE_SPAN = 0.45, 1.2, (2.5, 6.5)
NOTCH_W, NOTCH_DEEP, PRY = 4.0, 1.5, 0.8       # the screwdriver's notch in the frame; the chamfer it levers on
# The hollow behind the panels: the pocket's outline less a ledge CAVITY_LEDGE wide along the straps and
# CAVITY_END at the ends (room for the lips, the tongue's slot and the ridges' groove).
CAVITY_LEDGE, CAVITY_END, CAVITY_ROUND = 4.0, 6.0, 6.0
CAVITY_ROOF = 50.0              # deg from level, both faces of the hollow's lower end


def defaults():
    return {k: v['default'] for k, v in PARAMS.items()}


def half_length(p):
    """Half of the handle's length along the tube."""
    return p['width'] / 2


def collet_base(p):
    """z of the ball mount's own frame (its clip's sole) for the collet on the clamp's roof."""
    return p['tube'] / 2 + p['clamp_wall'] - ball_mount.PLATE


def slopes(p):
    a = math.radians(p['rake'])
    return dict(down=(-math.sin(a), -math.cos(a)),      # along the front strap, in (y, z)
                back=(-math.cos(a), math.sin(a)))       # square to it, towards the operator


def tang_tip(p, origin, bottom):
    """y of the tang's tip for the front strap's top at `origin`."""
    f = dict(origin=origin, **slopes(p))
    c = at(f, p['grip_len'], p['grip_depth'])
    rise = (bottom - TANG_DROP - c[1]) / -f['down'][1]   # up the back strap to the tang's underside
    return c[0] - rise * f['down'][0] - TANG


def frame(p):
    t = p['tube'] / 2
    s = t + p['gap']                                    # the groove's and the clamp's sides
    top = -t + p['groove']                              # the frame's flat top; the groove's floor at -t
    bottom = -t - p['bridge']                           # the bridge's underside, where the front strap starts
    # The front strap's top so placed that the tube's axis comes over the middle of the frame's top,
    # from the tang's tip to the bridge's front face.
    origin = (-(tang_tip(p, (0.0, bottom), bottom) + FRONT_UNDER) / 2, bottom)
    o = s + p['clamp_wall']
    return dict(t=t, s=s, o=o, top=top, bottom=bottom, origin=origin, front=origin[0] + FRONT_UNDER,
                tip=tang_tip(p, origin, bottom), screw_y=o + SCREW_OUT, **slopes(p))


def at(f, along, behind):
    """(y, z) of the point `along` the front strap from its top and `behind` it."""
    return (f['origin'][0] + along * f['down'][0] + behind * f['back'][0],
            f['origin'][1] + along * f['down'][1] + behind * f['back'][1])


def rounded(points, rounds):
    """A closed planar wire through `points` with some corners rounded: rounds = ((radius, [points]), ...)."""
    wire = cq.Wire.makePolygon(points, close=True)
    for radius, corners in rounds:
        chosen = [v for v in wire.Vertices() if any((cq.Vector(v.X, v.Y, v.Z) - c).Length < 1e-6 for c in corners)]
        wire = wire.fillet2D(radius, chosen)
    return wire


def grip(p, f):
    """The frame: its side outline pushed through `width`, the straps rounded."""
    length, depth, width = p['grip_len'], p['grip_depth'], p['width']
    a, b, c = at(f, 0, 0), at(f, length, 0), at(f, length, depth)
    under = f['bottom'] - TANG_DROP                      # the tang's underside
    rise = (under - c[1]) / -f['down'][1]                # up the back strap to it
    e = (c[0] - rise * f['down'][0], under)
    arch = (c[0] + ARCH_AT * (e[0] - c[0]) + ARCH * f['back'][0], c[1] + ARCH_AT * (e[1] - c[1]) + ARCH * f['back'][1])
    tip_low = (e[0] - TANG, under)
    # The top: flat from the tang's tip to the bridge's front face, which comes FRONT_UNDER ahead of the
    # strap. The outline runs RAISE above it, every edge is rounded across the frame, then the frame is
    # cut off at the top: its long edges come out square (the clamp stands on them), the tang's tip and
    # the bridge's front stay rounded in profile.
    raise_ = STRAP_ROUND + 1.0
    tip_high, front_top, front_low = (tip_low[0], f['top'] + raise_), (f['front'], f['top'] + raise_), (f['front'], f['bottom'])
    v = lambda q: cq.Vector(0, q[0], q[1])
    wire = rounded([v(q) for q in (a, b, c, arch, e, tip_low, tip_high, front_top, front_low)],
                   ((BUTT_FRONT, [v(b)]), (BUTT_BACK, [v(c)]), (ARCH_ROUND, [v(arch)]), (WEB_ROUND, [v(e)]),
                    (TANG_TIP, [v(tip_low)]), (TANG_TIP + raise_, [v(tip_high)]), (FRONT_TOP_ROUND + raise_, [v(front_top)])))
    body = cq.Solid.extrudeLinear(cq.Face.makeFromWires(wire), cq.Vector(width, 0, 0)).translate((-width / 2, 0, 0))
    sides = [edge for edge in body.Edges() if abs(abs(edge.Center().x) - width / 2) < 1e-6]
    body = body.fillet(STRAP_ROUND, sides)
    cap = cq.Solid.makeBox(width + 2, f['front'] - f['tip'] + 2, raise_ + 1, cq.Vector(-width / 2 - 1, f['tip'] - 1, f['top']))
    return body.cut(cap)


# ── the panel and its pocket, in the panel's own frame: s down the front strap from its top, t back
#    from it, z out of the frame's side with z = 0 on the pocket's floor ──

def span(p):
    return PANEL_TOP, p['grip_len'] - PANEL_FOOT, PANEL_EDGE, p['grip_depth'] - PANEL_EDGE


def outline(p, inset):
    s0, s1, t0, t1 = span(p)
    v = lambda s, t: cq.Vector(s, t, 0)
    return rounded([v(s0 + inset, t0 + inset), v(s1 - inset, t0 + inset), v(s1 - inset, t1 - inset), v(s0 + inset, t1 - inset)],
                   ((PANEL_ROUND_TOP - inset, [v(s0 + inset, t0 + inset), v(s0 + inset, t1 - inset)]),
                    (max(PANEL_ROUND_FOOT - inset, 0.5), [v(s1 - inset, t0 + inset), v(s1 - inset, t1 - inset)])))


def prism(wire, z0, height):
    return cq.Solid.extrudeLinear(cq.Face.makeFromWires(wire), cq.Vector(0, 0, height)).translate((0, 0, z0))


def box(s0, s1, t0, t1, z0, z1):
    return cq.Solid.makeBox(s1 - s0, t1 - t0, z1 - z0, cq.Vector(s0, t0, z0))


def section(points, t0, t1):
    """A prism along t from t0 to t1 on a closed (s, z) outline."""
    plane = cq.Plane(origin=(0, t1, 0), xDir=(1, 0, 0), normal=(0, -1, 0))
    return cq.Workplane(plane).polyline(points).close().extrude(t1 - t0).val()


def ridges_t(p):
    mid = sum(span(p)[2:]) / 2
    a, b = RIDGE_SPAN
    return [(mid - b, mid - a), (mid + a, mid + b)]


def panel_local(p, checkered=True):
    s0, s1, t0, t1 = span(p)
    mid, rise = (t0 + t1) / 2, p['panel']
    top = POCKET + rise
    base = prism(outline(p, FIT), 0, POCKET)
    lean = math.degrees(math.atan(PANEL_SLOPE / rise))
    crown = cq.Solid.extrudeLinear(cq.Face.makeFromWires(outline(p, FIT)), cq.Vector(0, 0, rise), lean).translate((0, 0, POCKET))
    crown = crown.fillet(PANEL_CREST, [e for e in crown.Edges() if abs(e.Center().z - top) < 1e-6])
    body = base.fuse(crown).clean()

    # Checkering: two families of 90 deg grooves crossing at +-CHECKER_ANGLE to the strap, on the
    # flat crest inside a plain border.
    field = prism(outline(p, FIT + PANEL_SLOPE + CHECKER_BORDER), top - CHECKER_DEPTH - 0.1, CHECKER_DEPTH + 0.5)
    centre = ((s0 + s1) / 2, mid)
    reach = math.hypot(s1 - s0, t1 - t0)
    half = CHECKER_DEPTH + 0.05
    groove = (cq.Workplane('YZ').polyline([(-half, top + 0.05), (half, top + 0.05), (0, top - CHECKER_DEPTH)]).close()
              .extrude(reach + 10).val().translate((centre[0] - reach / 2 - 5, centre[1], 0)))
    cuts = []
    for angle in (CHECKER_ANGLE, -CHECKER_ANGLE) if checkered else ():
        for k in range(-int(reach / 2 / CHECKER_PITCH) - 1, int(reach / 2 / CHECKER_PITCH) + 2):
            one = groove.translate((0, k * CHECKER_PITCH, 0)).rotate(cq.Vector(centre[0], centre[1], 0),
                                                                    cq.Vector(centre[0], centre[1], 1), angle)
            one = one.intersect(field)
            if one.Volume() > 1e-3:
                cuts.append(one)
    if cuts:
        body = body.cut(*cuts)

    # the locks: tongue up top; at the foot the beam, its ridges and the chamfer the screwdriver lifts
    body = body.fuse(box(s0 - TONGUE_LEN, s0 + 2, mid - TONGUE_W / 2, mid + TONGUE_W / 2, 0, TONGUE_T))
    e = s1 - FIT                                         # the beam's face
    for a, b in ridges_t(p):
        body = body.fuse(section([(e - 0.5, 0), (e, 0), (e + RIDGE, RIDGE_LEAD), (e, RIDGE_LEAD + RIDGE),
                                  (e - 0.5, RIDGE_LEAD + RIDGE)], a, b))
    slot = (cq.Workplane('XY', origin=(e - LATCH_BEAM - LATCH_SLOT / 2, mid, -1))
            .slot2D(LATCH_LEN, LATCH_SLOT, angle=90).extrude(top + 2).val())
    body = body.cut(slot)
    body = body.cut(section([(e + 0.1, -0.1), (e + 0.1, PRY + 0.1), (e - PRY - 0.1, -0.1)], mid - NOTCH_W / 2, mid + NOTCH_W / 2))
    return body.clean()


def pocket_local(p):
    """What the frame loses for one panel: the pocket, the tongue's slot, the ridges' groove, the notch."""
    s0, s1, t0, t1 = span(p)
    mid = (t0 + t1) / 2
    wide = (mid - TONGUE_W / 2 - 0.3, mid + TONGUE_W / 2 + 0.3)
    tools = [prism(outline(p, 0), 0, POCKET + 1),
             box(s0 - TONGUE_LEN - 0.3, s0 + 1, *wide, 0, TONGUE_T + 0.25),
             # the upper lip's top edge chamfered: room for the panel's end as it tips in about the tongue
             section([(s0 + 1, POCKET - 0.6), (s0, POCKET - 0.6), (s0 - 0.6, POCKET), (s0 - 0.6, POCKET + 1), (s0 + 1, POCKET + 1)], *wide)]
    back = s1 - FIT + RIDGE + 0.2                        # 0.2 behind the ridges' crest
    ceiling = RIDGE_LEAD + 0.15
    a, b = ridges_t(p)[0][0] - 0.5, ridges_t(p)[1][1] + 0.5
    tools.append(section([(s1 - 1, 0), (back, 0), (back, ceiling), (s1, ceiling + back - s1), (s1 - 1, ceiling + back - s1)], a, b))
    tools.append(section([(s1 - 1, POCKET - 0.6), (s1, POCKET - 0.6), (s1 + 0.6, POCKET), (s1 + 0.6, POCKET + 1),
                          (s1 - 1, POCKET + 1)], a, b))                       # the lip's lead-in
    tools.append(box(s1 - 1, s1 + NOTCH_DEEP, mid - NOTCH_W / 2, mid + NOTCH_W / 2, 0, POCKET + 1))
    return tools


def cavity_local(p):
    """The hollow through the grip from the left pocket's floor to the right one's, in the panel's frame.

    Its lower end comes to a ridge between two faces CAVITY_ROOF from level (the frame prints upside down,
    so this end is the hollow's ceiling), the ridge where both faces reach equally far up the grip.
    """
    s0, s1, t0, t1 = span(p)
    a, b, c, d = s0 + CAVITY_END, s1 - CAVITY_END, t0 + CAVITY_LEDGE, t1 - CAVITY_LEDGE
    r = math.radians(p['rake'])
    level, up = (-math.sin(r), -math.cos(r)), (-math.cos(r), math.sin(r))   # forward and up, in (s, t)
    k = math.radians(CAVITY_ROOF)
    rise = [(math.cos(k) * sign * level[0] + math.sin(k) * up[0], math.cos(k) * sign * level[1] + math.sin(k) * up[1])
            for sign in (1, -1)]
    to_c, to_d = sorted(rise, key=lambda v: v[1])               # the face that runs to t = c, the one to t = d
    # ridge at (b, m): both faces climb the same way up the grip, (m - c) / -to_c.t * -to_c.s = (d - m) / to_d.t * -to_d.s
    kc, kd = -to_c[0] / -to_c[1], -to_d[0] / to_d[1]
    m = (kc * c + kd * d) / (kc + kd)
    pc = (b + to_c[0] * (c - m) / to_c[1], c)
    pd = (b + to_d[0] * (d - m) / to_d[1], d)
    assert pc[0] > a + CAVITY_ROUND and pd[0] > a + CAVITY_ROUND, "the roof reaches the hollow's upper end"
    v = lambda s_, t: cq.Vector(s_, t, 0)
    points = [v(a, c), v(*pc), v(b, m), v(*pd), v(a, d)]
    wire = rounded(points, ((CAVITY_ROUND, [points[0], points[4]]), (3.0, [points[1], points[3]]), (1.0, [points[2]])))
    through = p['width'] - 2 * POCKET
    return prism(wire, -through - 1, through + 2)


def on_side(p, f):
    """The left (-X) panel's frame in the handle's frame."""
    return cq.Location(cq.Plane(origin=(-p['width'] / 2 + POCKET, f['origin'][0], f['origin'][1]),
                                xDir=(0, f['down'][0], f['down'][1]), normal=(-1, 0, 0)))


def collet(p):
    d = ball_mount.dims({k: v['default'] for k, v in ball_mount.PARAMS.items()})
    assert d['major'] <= p['width'] / 2 + 1e-6, "the collet's thread stands out of the clamp's sides"
    # turned as the mount stands on a tube along X (its own tube runs along Y): the nut's thread,
    # placed by that mount, then meets the collet's in phase
    return ball_mount.collet(d).rotate((0, 0, 0), (0, 0, 1), -90).translate((0, 0, collet_base(p)))


def clamp(p, f):
    """The U over the tube, its ears with the screws' holes, the collet on its roof."""
    t, side, o, w = f['t'], f['s'], f['o'], p['width']
    foot, roof = f['top'] + CLAMP_GAP, t + p['clamp_wall']
    reach = f['screw_y'] + EAR_END
    body = cq.Solid.makeBox(w, 2 * o, roof - foot, cq.Vector(-w / 2, -o, foot))
    ears = cq.Solid.makeBox(w, 2 * reach, EAR, cq.Vector(-w / 2, -reach, foot))
    ears = ears.fillet(EAR_END - 0.01, [e for e in ears.Edges() if abs(e.tangentAt(0).z) > 0.999])
    body = body.fuse(ears).clean()
    inner = [e for e in body.Edges() if e.geomType() == 'LINE' and abs(e.tangentAt(0).x) > 0.999
             and abs(e.Center().z - foot - EAR) < 1e-6 and abs(abs(e.Center().y) - o) < 1e-6]
    assert len(inner) == 2, f'{len(inner)} edges where the walls meet the ears'
    body = body.fillet(EAR_ROUND, inner)
    for sign in (-1, 1):
        y0, y1 = sorted((sign * side, sign * o))
        body = body.fuse(cq.Solid.makeBox(KEY_W, y1 - y0, foot - f['top'] + KEY_DEEP + 1,
                                          cq.Vector(-KEY_W / 2, y0, f['top'] - KEY_DEEP)))
    body = body.fuse(collet(p)).clean()
    body = body.cut(cq.Solid.makeBox(w + 2, 2 * side, t - foot + 1, cq.Vector(-w / 2 - 1, -side, foot - 1)))   # the tube; the roof on it
    for y in (-f['screw_y'], f['screw_y']):
        body = body.cut(cq.Solid.makeCylinder(SCREW_CLEAR / 2, EAR + 2, cq.Vector(0, y, foot - 1)))
    return body.clean()


def parts(p, checkered=True):
    f = frame(p)
    w = p['width']
    assert f['tip'] < -f['screw_y'] - EAR_END and f['front'] > f['screw_y'] + EAR_END, "the clamp's ears overhang the frame's top"
    body = grip(p, f)
    body = body.cut(cq.Solid.makeBox(w + 2, 2 * f['s'], p['groove'] + 1, cq.Vector(-w / 2 - 1, -f['s'], -f['t'])))   # the groove
    for y in (-f['screw_y'], f['screw_y']):
        body = body.cut(cq.Solid.makeCylinder(p['insert_d'] / 2, INSERT_DEEP + 1, cq.Vector(0, y, f['top'] - INSERT_DEEP)))
    for sign in (-1, 1):   # the keys' pockets, open into the groove
        y0, y1 = sorted((sign * (f['s'] - 1), sign * (f['o'] + KEY_FIT)))
        deep = KEY_DEEP + 0.3
        body = body.cut(cq.Solid.makeBox(KEY_W + 2 * KEY_FIT, y1 - y0, deep + 1, cq.Vector(-KEY_W / 2 - KEY_FIT, y0, f['top'] - deep)))
    side = on_side(p, f)
    pockets = [t.moved(side) for t in pocket_local(p)]
    body = body.cut(*pockets, *[t.mirror('YZ') for t in pockets], cavity_local(p).moved(side))
    left = panel_local(p, checkered).moved(side)
    return {'handle': body.clean(), 'handle_clamp': clamp(p, f), 'panel_left': left, 'panel_right': left.mirror('YZ')}


def hardware(p):
    """The two M5 x 16 DIN 912 screws on the clamp's ears and their M5 x 10 heat-set inserts, flush with the frame's top."""
    f = frame(p)
    out = {}
    for tag, y in (('front', f['screw_y']), ('back', -f['screw_y'])):
        out[f'screw {tag}'] = fasteners.din912(SCREW_LEN).translate((0, y, f['top'] + CLAMP_GAP + EAR))
        out[f'insert {tag}'] = fasteners.heat_set_insert(INSERT_LEN).translate((0, y, f['top']))
    return out


def build(p):
    return cq.Compound.makeCompound(list(parts(p).values()))

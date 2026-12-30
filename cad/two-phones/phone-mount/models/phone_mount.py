"""Phone mount for the 25 x 25 mm tube: the Easy Scanner phone clamp's base cut
in two at its sole, joined by a hinge that sets the phones' convergence.

  - base: the snap-on channel for the tube's front face, its two walls joined
    by a plate on the tube (with a slot down the plate to save material). Seen
    from the side the walls are a V: full length at the top, its outer corner
    rounded, narrowing to a lug below the tube's far face. An M5 x 35 DIN 912
    screw runs across the two lugs, its head sunk in a counterbore on +X, into
    a DIN 934 nut laid in a hex pocket on -X. The walls' teeth are 45 deg
    wedges on the tube's two far corners: tightened, the screw pulls the plate
    onto the tube's face, and the base sits on that face and those corners
    without play. Each wall has a window inside the V to save material.
  - body: the clamp's base above its sole (jaw slide, fixed jaw), with a block
    under the sole at its inner end only, round the hinge screw, between the
    walls; the two lock arms (below), each tied by a gusset under the phone to
    the slide's side and the fixed jaw; and an outrigger on each side of the
    slide's inner end. Four pads, on the gussets and the outriggers, carry the
    phone's screen: without them it lies on the slide, the rails and the jaw's
    bar, a strip 25 mm wide, and the jaws' lips press it down outside that.

At the body's inner end (away from the knurled head) an M5 x 40 DIN 912 screw
runs across, through both walls and the block, its head on +X in a spot-faced
seat, into an M5 DIN 985 nut laid in a hex pocket in a boss on the -X wall. The
body turns about it: the outer end swings away from the tube and the phone
turns in towards the middle. Tightened, the screw squeezes the walls onto the
block.

The angle lock: an arm hangs from the body's outer end beside each of the
base's walls, an arc slot in it round the hinge axis. An M5 x 16 DIN 912 screw
goes through the slot into an M5 x 10 heat-set insert in a pad on that wall and
clamps the arm to the pad, holding the angle from 0 (body parallel to the tube)
to RANGE deg. Ticks every degree are cut beside the slot on the +X arm's outer
face, longer at every fifth, numbered 0, 5, 10, 15: the tick level with the screw's
axis (the middle of its head) reads the angle.

Two versions, mirror images across the plane square to the tube: R as built
here, L mirrored, so that on both phone nodes the screws' heads (all on +X but
the lower arm's) face up and the nuts down. The scale is cut after mirroring, so it reads the
right way on both.

The sole now stands GAP above the tube's face (3.5 on the Easy Scanner
profile): the screw needs that much height under the sole.

The body is cut from the original clamp mesh, so it and the base are a remix
of Tripod Mobile Phone Clamp V2 by Stamos under CC BY-NC-SA 4.0, as the Easy
Scanner phone clamp is.

Coordinates as phone_clamp_lower: the clamp's axis along Y, the knurled head
at y 30..49, the sole at z = 0, the tube's face below it at z = -GAP, the
channel's walls at +-X. Print: the base upside down, on its walls' flat tops
(the plate bridges between them; the lugs' outer steps are chamfered 45 deg,
the clamp nut's pocket stands on a corner); the body as built, with support
under the sole and the block.
"""
import math
import sys
from pathlib import Path

import cadquery as cq

CAD = Path(__file__).resolve().parents[3]
for folder in (CAD / 'models', CAD / 'phone-clamp' / 'models', CAD / 'two-phones' / 'models'):
    sys.path.insert(0, str(folder))
import fasteners  # noqa: E402
import phone_clamp_lower  # noqa: E402
import profile_clip  # noqa: E402
from mesh_solid import cached_solid  # noqa: E402

# The snap-on channel for the 25 x 25 tube. The walls are twice as long as on the 16 x 13 profile, so
# they are thicker and the tooth deeper to keep the snap: root strain ~0.9 %, force ~0.9 of the original.
PARAMS = {
    'tube': {'default': 25.0, 'min': 24.0, 'max': 26.0, 'step': 0.1},         # as measured
    'slot_width': {'default': 25.4, 'min': 24.4, 'max': 26.6, 'step': 0.1},   # tube + 0.2 per side
    # the teeth's wedge begins this far above the tube's far face: on a corner rounded by 0.5 it bears as the walls stand,
    # a sharp one spreads them by 0.3 each
    'seat': {'default': 0.5, 'min': 0.2, 'max': 1.0, 'step': 0.1},
    'wall': {'default': 3.2, 'min': 2.4, 'max': 4.5, 'step': 0.1},
    'bulge': {'default': 0.8, 'min': 0.0, 'max': 2.5, 'step': 0.1},
    'hook': {'default': 1.2, 'min': 0.6, 'max': 2.0, 'step': 0.1},
    'pads': {'default': 0.15, 'min': 0.0, 'max': 1.0, 'step': 0.05},          # the pads above the slide
}
GAP = 10.5                  # the sole above the tube's face
PLATE = 2.0                 # the base's plate on the tube
UNDER = 0.3                 # the block above the plate
TOP = -0.6                  # the walls' top under the sole
SIDE = 0.15                 # the block to each wall: what the hinge screw has to bend the walls by before it holds the block
SOLE_Y, HEAD_Y = phone_clamp_lower.SOLE_Y, phone_clamp_lower.HEAD_Y
EDGE_X = phone_clamp_lower.EDGE_X
M5_HOLE, SEAT_D, SEAT_X = 5.5, 10.0, 16.0      # the screws' holes; the hinge screw head's seat
SCREW_LEN = 40.0
WINDOW_H, WINDOW_MARGIN, WINDOW_ROUND = 13.0, 4.0, 3.0    # the windows' height, their distance in from the V, corner radius
PLATE_SLOT_W = 13.0                             # the slot down the plate, as far in from the V as the windows
HINGE_R, CORNER_R = 6.5, 3.0                    # the V's outline round the hinge screw; its outer corner's radius
# The hinge nut (DIN 985, 5 high) in a hex pocket, flats up and down, in a boss on the -X wall, a floor between it
# and the channel.
HINGE_FLOOR, HINGE_POCKET, HINGE_BOSS_R = 1.5, 5.2, 6.8
# The clamp under the tube: its screw's axis CLAMP_BELOW under the tube's far face, in the middle of the base's length;
# each lug LUG thick from the channel's side and LUG_R round the axis.
CLAMP_BELOW, LUG, LUG_R = 6.5, 6.0, 6.5
CLAMP_LEN, HEAD_SEAT_D, HEAD_SEAT = 35.0, 9.5, 2.5    # DIN 912 M5 x 35, its head sunk 2.5 in a D9.5 counterbore
NUT_AF, NUT_POCKET = 8.2, 4.2                   # the DIN 934 nut's pocket: across flats, depth from the lug's face
# The angle lock. Its screw's axis at (LOCK_Y, LOCK_Z), low enough that the insert keeps a wall under the base's top;
# the pad on the +X wall out to PAD_X, PAD_R round the axis; the arm ARM_GAP off the pad, ARM_T thick, its band
# ARM_IN inside and ARM_OUT outside the slot's radius (the scale is on the outer side), ARM_END deg past the slot's
# end; the web joining the arm's top to the body's side, under the sole, up to WEB_TOP (the sliding jaw rides above).
LOCK_Y, LOCK_Z, RANGE = 27.5, -5.6, 15
PAD_X, PAD_R, INSERT_HOLE, INSERT_DEEP, INSERT_LEN, LOCK_LEN = 22.7, 7.0, 6.4, 11.0, 10.0, 16.0
ARM_GAP, ARM_T, ARM_IN, ARM_OUT, ARM_END = 0.2, 5.0, 6.0, 10.5, 7.0
WEB_X, WEB_TOP = 15.8, 2.0
# The gusset over the web: it fills the free space under the phone's back from the web up to GUSSET_TOP, out to the
# arm's outer face, and runs into the fixed jaw (the ear holding the phone's edge) from GUSSET_Y on, tying the arm,
# the slide's side and the ear together. ARM_FOOT: the arm's bottom cut flat, to stand on the bed.
GUSSET_TOP, GUSSET_EAR, ARM_FOOT = 9.0, 31.0, -26.0
# The pads: the slide, rails and bar, is BAR_Z above the sole. Each pad PAD_LONG along x and PAD_WIDE along y, about
# (+-PAD_AT, y); the outriggers under the inner two, OUT_Z and up, run in to the slide's rails at RAIL_X.
BAR_Z, PAD_LONG, PAD_WIDE, PAD_AT = 10.0, 7.0, 8.0, 23.5
OUTER_PAD_Y, INNER_PAD_Y, OUT_Z, RAIL_X = 24.5, -23.5, 3.2, 12.6
TICK, TICK_DEEP, FONT = 0.6, 0.6, 2.8           # the scale's lines' width and depth, the numbers' height


def defaults():
    return {k: v['default'] for k, v in PARAMS.items()}


def hinge():
    """(y, z) of the hinge axis and the radius of the block's end round it."""
    bottom = -GAP + PLATE + UNDER
    z = bottom / 2
    r = z - bottom
    return SOLE_Y[0] + r, z, r


def lock():
    """The lock screw's radius about the hinge axis and its angle there (deg, 0 along +Y, up positive)."""
    ya, za, _ = hinge()
    return math.hypot(LOCK_Y - ya, LOCK_Z - za), math.degrees(math.atan2(LOCK_Z - za, LOCK_Y - ya))


def polar(r, deg):
    """(y, z) at radius r and angle deg about the hinge axis."""
    ya, za, _ = hinge()
    return ya + r * math.cos(math.radians(deg)), za + r * math.sin(math.radians(deg))


def across(y, z, d, x0, x1):
    """A cylinder along X from x0 to x1."""
    return cq.Solid.makeCylinder(d / 2, x1 - x0, cq.Vector(x0, y, z), cq.Vector(1, 0, 0))


def box(x0, x1, y0, y1, z0, z1):
    return cq.Solid.makeBox(x1 - x0, y1 - y0, z1 - z0, cq.Vector(x0, y0, z0))


YZ = dict(xDir=(0, 1, 0), normal=(1, 0, 0))     # a plane square to X, its own axes along Y and Z


def prism_yz(points, x0, x1):
    """A prism along X from x0 to x1 over a polygon given as (y, z) points."""
    return cq.Workplane(cq.Plane(origin=(x0, 0, 0), **YZ)).polyline(points).close().extrude(x1 - x0).val()


def wedge(a0, a1, x0, x1, reach=150):
    """A prism along X over the angles a0..a1 (deg) about the hinge axis."""
    steps = [a0 + (a1 - a0) * i / 12 for i in range(13)]
    return prism_yz([polar(0, 0)] + [polar(reach, a) for a in steps], x0, x1)


def hexagon(af, x0, x1, y, z, corners):
    """A hex prism along X, across flats af, its corners on +-Y (corners='y') or +-Z ('z')."""
    xdir = (0, 1, 0) if corners == 'y' else (0, 0, 1)
    plane = cq.Plane(origin=(x0, y, z), xDir=xdir, normal=(1, 0, 0))
    return cq.Workplane(plane).polygon(6, af / math.cos(math.pi / 6)).extrude(x1 - x0).val()


def channel(p):
    """The parameters of the snap-on channel (profile_clip.py): its teeth's flat, `slot_depth` down, is the wedge's end."""
    return {**p, 'slot_depth': p['tube'] - p['seat'] + p['hook']}


def wedges(p):
    """The 45 deg faces of the teeth, from the walls in to the teeth's tips, along the whole base."""
    s, h, z = p['slot_width'] / 2, p['hook'], -GAP - channel(p)['slot_depth']
    plane = cq.Plane(origin=(0, SOLE_Y[1], 0), xDir=(1, 0, 0), normal=(0, -1, 0))
    one = cq.Workplane(plane).polyline([(s + 0.5, z - 0.1), (s - h, z - 0.1), (s - h, z), (s, z + h), (s + 0.5, z + h)]).close()
    return one.extrude(SOLE_Y[1] - SOLE_Y[0]).mirror('YZ', union=True).val()


def clamp_axis(p):
    """(y, z) of the clamp screw's axis."""
    return (SOLE_Y[0] + SOLE_Y[1]) / 2, -GAP - p['tube'] - CLAMP_BELOW


def side_view(p):
    """The V as a prism across X: the hull of the walls' top edge and circles round the hinge, the outer corner and
    the clamp screw, cut to the base's length."""
    ya, za, _ = hinge()
    yc, zc = clamp_axis(p)
    corner = (SOLE_Y[1] - CORNER_R, TOP - CORNER_R)
    # the top edge runs between the circles at its ends (an end inside or on a circle breaks the hull)
    outline = (cq.Sketch().segment((ya + HINGE_R + 1, TOP), (corner[0] - 0.5, TOP))
               .arc((ya, za), HINGE_R, 0, 360).arc(corner, CORNER_R, 0, 360).arc((yc, zc), LUG_R, 0, 360).hull())
    prism = cq.Workplane(cq.Plane(origin=(0, 0, 0), **YZ)).placeSketch(outline).extrude(40, both=True).val()
    return prism.intersect(box(-41, 41, SOLE_Y[0], SOLE_Y[1], zc - LUG_R - 1, TOP + 1))


def inside_v(prism, margin):
    """The V's outline brought in by margin, as a prism through everything along X."""
    inner = cq.Face.makeFromWires(prism.faces('>X').outerWire().offset2D(-margin)[0])
    return cq.Solid.extrudeLinear(inner, cq.Vector(-80, 0, 0))


def window(p, prism):
    """A hole through both walls at the tube's mid-height, WINDOW_MARGIN in from the V and clear of the hinge
    screw's seat, its corners rounded."""
    ya, _, _ = hinge()
    zm = -GAP - p['tube'] / 2
    hole = inside_v(prism, WINDOW_MARGIN).intersect(
        box(-41, 41, ya + SEAT_D / 2 + 1, SOLE_Y[1], zm - WINDOW_H / 2, zm + WINDOW_H / 2))
    return cq.Workplane(obj=hole).edges('|X').fillet(WINDOW_ROUND).val()


def plate_slot(prism):
    """A slot down the plate's middle, as far in from the V as the windows, its corners rounded."""
    hole = inside_v(prism, WINDOW_MARGIN).intersect(
        box(-PLATE_SLOT_W / 2, PLATE_SLOT_W / 2, SOLE_Y[0], SOLE_Y[1], -GAP - 1, -GAP + PLATE + 1))
    return cq.Workplane(obj=hole).edges('|Z').fillet(WINDOW_ROUND).val()


def lugs(p):
    """The walls carried on down below the tube, LUG thick; their outer step up to the wall is a 45 deg chamfer."""
    s, w = p['slot_width'] / 2, p['wall']
    _, zc = clamp_axis(p)
    catch = -GAP - channel(p)['slot_depth']
    z0, z1 = zc - LUG_R - 1, catch - 3.0
    plane = cq.Plane(origin=(0, SOLE_Y[1], 0), xDir=(1, 0, 0), normal=(0, -1, 0))
    lug = (cq.Workplane(plane).polyline([(s, z0), (s + LUG, z0), (s + LUG, z1), (s + w, z1 + LUG - w), (s, z1 + LUG - w)])
           .close().extrude(SOLE_Y[1] - SOLE_Y[0]))
    return lug.mirror('YZ', union=True).val()


def hinge_nut_x(p):
    """x of the hinge nut's pocket floor (the nut's bearing face) and of the boss's outer face."""
    floor = -p['slot_width'] / 2 - HINGE_FLOOR
    return floor, floor - HINGE_POCKET


def base(p):
    """The R version."""
    s = p['slot_width'] / 2
    ya, za, _ = hinge()
    yc, zc = clamp_axis(p)
    assert zc + M5_HOLE / 2 < profile_clip.foot_z(channel(p), -GAP) - 0.5, 'the clamp screw runs into the walls\' teeth'
    assert LOCK_Z + INSERT_HOLE / 2 < TOP - 1.5, 'the lock insert leaves no wall under the base\'s top'
    walls = profile_clip.walls(channel(p), SOLE_Y, -GAP, (EDGE_X, TOP), TOP)
    plate = cq.Solid.makeBox(2 * s + 0.2, SOLE_Y[1] - SOLE_Y[0], PLATE, cq.Vector(-s - 0.1, SOLE_Y[0], -GAP))
    prism = side_view(p)
    body = walls.fuse(plate, lugs(p), wedges(p)).intersect(prism)
    # the bosses (they may stand out of the V): the hinge nut's on -X, the locks' pads on both walls, up to the top only
    floor, outer = hinge_nut_x(p)
    boss = across(ya, za, 2 * HINGE_BOSS_R, outer, -s - 0.5).intersect(box(-41, 41, -60, 60, -60, TOP))
    pad = across(LOCK_Y, LOCK_Z, 2 * PAD_R, s + 0.5, PAD_X).intersect(box(-41, 41, -60, SOLE_Y[1], -60, TOP))
    body = body.fuse(boss, pad, pad.mirror('YZ')).clean()
    # the sole's inner corner swings down as the body turns: an arc cut out of the walls' and the boss's tops in its way
    corner = math.hypot(SOLE_Y[0] - ya, za)
    sweep = across(ya, za, 2 * corner + 1.6, -41, 41).cut(across(ya, za, 2 * (-za + 0.1), -42, 42))   # from just under the sole
    body = body.cut(sweep.intersect(wedge(95, 170, -41, 41)))
    body = body.cut(across(ya, za, M5_HOLE, -30, 30), across(ya, za, SEAT_D, SEAT_X, 30),
                    hexagon(NUT_AF, outer - 1, floor, ya, za, 'y'))
    body = body.cut(across(yc, zc, M5_HOLE, -30, 30), across(yc, zc, HEAD_SEAT_D, s + LUG - HEAD_SEAT, 30),
                    hexagon(NUT_AF, -s - LUG - 1, -s - LUG + NUT_POCKET, yc, zc, 'z'))
    body = body.cut(across(LOCK_Y, LOCK_Z, INSERT_HOLE, PAD_X - INSERT_DEEP, PAD_X + 1),
                    across(LOCK_Y, LOCK_Z, INSERT_HOLE, -PAD_X - 1, -PAD_X + INSERT_DEEP))
    return body.cut(window(p, prism), plate_slot(prism)).clean()


def arm_x():
    """x of the arm's inner and outer faces."""
    return PAD_X + ARM_GAP, PAD_X + ARM_GAP + ARM_T


def arm(y_end):
    """The +X lock arm with its slot, the web that joins it to the body under the sole, the body ending at y_end, and
    the gusset over the web."""
    ya, za, _ = hinge()
    rs, a = lock()
    x0, x1 = arm_x()
    band = across(ya, za, 2 * (rs + ARM_OUT), x0, x1).cut(across(ya, za, 2 * (rs - ARM_IN), x0 - 1, x1 + 1))
    band = band.intersect(wedge(a - RANGE - ARM_END, 60, x0 - 1, x1 + 1))
    y0 = polar(rs - ARM_IN, math.degrees(math.asin(-za / (rs - ARM_IN))))[0]    # the band's inner edge at z = 0
    web = box(WEB_X, x1, y0, y_end, 0, WEB_TOP)
    gusset = box(WEB_X, x1, y0, GUSSET_EAR, WEB_TOP - 0.1, GUSSET_TOP)
    shape = band.fuse(web).intersect(box(WEB_X, x1, -60, y_end, ARM_FOOT, WEB_TOP)).fuse(gusset)
    slot = across(ya, za, 2 * rs + M5_HOLE, x0 - 1, x1 + 1).cut(across(ya, za, 2 * rs - M5_HOLE, x0 - 2, x1 + 2))
    slot = slot.intersect(wedge(a - RANGE, a, x0 - 1, x1 + 1))
    ends = [across(*polar(rs, b), M5_HOLE, x0 - 1, x1 + 1) for b in (a, a - RANGE)]
    return shape.cut(slot, *ends)


def pads(p):
    """The outriggers at the slide's inner end and the four pads for the phone's screen."""
    top, half = BAR_Z + p['pads'], PAD_LONG / 2
    y0 = SOLE_Y[0]
    out = PAD_AT + half
    shape = box(RAIL_X, out, y0, INNER_PAD_Y + PAD_WIDE / 2, OUT_Z, top - 1)
    # a brace back along the rail: the pad's load bends the outrigger down
    shape = shape.fuse(cq.Workplane('XY', origin=(0, 0, OUT_Z)).polyline(
        [(RAIL_X, INNER_PAD_Y), (out, INNER_PAD_Y + PAD_WIDE / 2 - 0.1), (RAIL_X, INNER_PAD_Y + PAD_WIDE / 2 + out - RAIL_X)])
        .close().extrude(top - 1 - OUT_Z).val())
    for y in (INNER_PAD_Y, OUTER_PAD_Y):
        shape = shape.fuse(box(PAD_AT - half, out, y - PAD_WIDE / 2, y + PAD_WIDE / 2, GUSSET_TOP - 1.5, top))
    return shape.fuse(shape.mirror('YZ'))


def scale(side):
    """The ticks and numbers to cut in the arm's outer face, for the R (side 1) or the mirrored L (side -1) body."""
    rs, a = lock()
    _, x1 = arm_x()
    cuts = []
    for k in range(RANGE + 1):
        b = math.radians(a - k)
        r0, r1 = rs + 4.6, rs + (7.2 if k % 5 == 0 else 6.0)
        n = (-math.sin(b) * TICK / 2, math.cos(b) * TICK / 2)        # half the line's width, across it
        ends = [polar(r0, a - k), polar(r1, a - k)]
        pts = [(ends[0][0] + n[0], ends[0][1] + n[1]), (ends[1][0] + n[0], ends[1][1] + n[1]),
               (ends[1][0] - n[0], ends[1][1] - n[1]), (ends[0][0] - n[0], ends[0][1] - n[1])]
        cuts.append(prism_yz([(side * y, z) for y, z in pts], x1 - TICK_DEEP, x1 + 1))
        if k % 5 == 0:
            y, z = polar(rs + 7.2 + 0.4 + FONT / 2 + 0.3, a - k)
            plane = cq.Plane(origin=(x1 - TICK_DEEP, side * y, z), **YZ)
            cuts.append(cq.Workplane(plane).text(str(k), FONT, TICK_DEEP + 1, halign='center', valign='center').val())
    return cuts


def body(lower, p):
    """The R version without its scale: the clamp's base `lower` (in this frame) above its sole, the block round the
    hinge, the lock arms and the phone's pads."""
    s = p['slot_width'] / 2 - SIDE
    ya, za, r = hinge()
    bb = lower.BoundingBox()
    top = lower.cut(cq.Solid.makeBox(bb.xlen + 2, bb.ylen + 2, -bb.zmin + 1, cq.Vector(bb.xmin - 1, bb.ymin - 1, bb.zmin - 1)))
    # the block only round the screw: its end round the axis, so the body turns without touching the plate
    block = across(ya, za, 2 * r, -s, s).fuse(box(-s, s, SOLE_Y[0], ya + r, za, 0.3))
    # the hinge screw's head stands 0.15 above the sole's underside, and the sole's corner comes down on the nut as the body
    # turns: a relief round the axis on both sides, so they clear at any angle
    relief = across(ya, za, fasteners.M5['head_d'] + 1, SEAT_X - 0.3, 40).fuse(
        across(ya, za, fasteners.M5['nut_s'] / math.cos(math.pi / 6) + 0.6, -40, hinge_nut_x(p)[0] + 0.3))
    one = arm(bb.ymax)
    shape = top.fuse(block, one, one.mirror('YZ')).cut(across(ya, za, M5_HOLE, -30, 30), relief)
    return shape.fuse(pads(p)).clean()


def on_x(shape, x, y, z, sign):
    """A part standing on the z axis (bearing face at z = 0) laid along X, pointing +X (sign 1) or -X (-1)."""
    return shape.rotate(cq.Vector(0, 0, 0), cq.Vector(0, 1, 0), 90 * sign).translate((x, y, z))


def hardware(p=None):
    """The R version's screws, nuts and inserts in place: every screw's head on +X but the lower lock's."""
    p = p or defaults()
    s = p['slot_width'] / 2
    ya, za, _ = hinge()
    yc, zc = clamp_axis(p)
    floor, _ = hinge_nut_x(p)
    nut, insert = fasteners.din985()
    turn = lambda shape: shape.rotate(cq.Vector(0, 0, 0), cq.Vector(0, 0, 1), 90)   # corners to +-Y, as the pocket
    _, x1 = arm_x()
    return {'Hinge Screw': on_x(fasteners.din912(SCREW_LEN), SEAT_X, ya, za, 1),
            'Hinge Nut': on_x(turn(nut), floor, ya, za, -1), 'Hinge Nut Insert': on_x(turn(insert), floor, ya, za, -1),
            # the clamp nut's corners up and down, as its pocket
            'Clamp Screw': on_x(fasteners.din912(CLAMP_LEN), s + LUG - HEAD_SEAT, yc, zc, 1),
            'Clamp Nut': on_x(fasteners.din934(), -s - LUG + NUT_POCKET, yc, zc, -1),
            'Lock Screw': on_x(fasteners.din912(LOCK_LEN), x1, LOCK_Y, LOCK_Z, 1),
            'Lock Insert': on_x(fasteners.heat_set_insert(INSERT_LEN), PAD_X, LOCK_Y, LOCK_Z, 1),
            'Lower Lock Screw': on_x(fasteners.din912(LOCK_LEN), -x1, LOCK_Y, LOCK_Z, -1),
            'Lower Lock Insert': on_x(fasteners.heat_set_insert(INSERT_LEN), -PAD_X, LOCK_Y, LOCK_Z, -1)}


def mirrored(shape):
    """The L version of an R part: mirrored across the plane square to the tube."""
    return shape.mirror('XZ')


def parts(lower=None, p=None):
    """The bases and the bodies, R and L; `lower` defaults to the printable clamp base sewn from its mesh."""
    p = p or defaults()
    if lower is None:
        lower = cached_solid(phone_clamp_lower.STL)
    b, m = base(p), body(lower, p)
    return {'phone_mount_base_R': b, 'phone_mount_base_L': mirrored(b),
            'phone_mount_body_R': m.cut(*scale(1)).clean(), 'phone_mount_body_L': mirrored(m).cut(*scale(-1)).clean()}


def hardware_l(p=None):
    return {name: mirrored(shape) for name, shape in hardware(p).items()}


def build(p):
    """The R base and body as they stand at 0 deg; the L ones are their mirror images."""
    printed = parts(p=p)
    return cq.Compound.makeCompound([printed['phone_mount_base_R'], printed['phone_mount_body_R']])

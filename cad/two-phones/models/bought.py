"""What is bought or comes from the rest of cad/, as solids in the frames of this folder's parts: the phone clamp's parts as the
Easy Scanner's assembly draws them, the phones, the tube, the laser. For the assembly and the checks, not for printing."""
import sys
from pathlib import Path

import cadquery as cq

CAD = Path(__file__).resolve().parents[2]
for folder in (CAD / 'models', CAD / 'phone-clamp' / 'models', CAD / 'two-phones'):
    sys.path.insert(0, str(folder))
import layout  # noqa: E402
import phone_clamp_lower  # noqa: E402

TUBE_WALL, TUBE_CORNER = 1.5, 0.5


def leaves(node, loc=cq.Location()):
    """(name, shape in the root frame, colour) of every part of an imported assembly."""
    loc = loc * node.loc
    if node.obj is not None:
        shape = node.obj if isinstance(node.obj, cq.Shape) else node.obj.val()
        yield node.name, shape.moved(loc), node.color
    for child in node.children:
        yield from leaves(child, loc)


def phone_clamp():
    """{name: (shape, colour)} of the phone clamp in the phone mount's frame, its jaw as far open as for the phone of that
    drawing; under 'drawn' how wide that is. The base in it is drawn as clean solids, within a millimetre of the printable one,
    which is sewn from a mesh: in an assembly two of those make a file of 100 MB."""
    easy = cq.Assembly.importStep(str(CAD / 'assembly' / 'easy_scanner.step'))
    parts = {name: (shape, colour) for name, shape, colour in leaves(easy)}
    # The clamp's model has its channel along Y and the screw's head at y 30..49; the assembly has the profile along X with the
    # head at its -X end: a quarter turn, then the head, the profile's middle and its top face fix the three shifts.
    head, profile = parts['Phone Clamp Knurled Head'][0].BoundingBox(), parts['Profile 16x13 U'][0].BoundingBox()
    gap = phone_clamp_lower.PARAMS['head_gap']['default']
    there = cq.Location(cq.Vector(head.xmax + phone_clamp_lower.HEAD_Y, (profile.ymin + profile.ymax) / 2, profile.zmax + gap),
                        cq.Vector(0, 0, 1), 90)
    out = {name: (shape.moved(there.inverse), colour) for name, (shape, colour) in parts.items() if name.startswith('Phone Clamp')}
    return out, parts['S24 body 01'][0].BoundingBox().xlen


def phone(eye):
    """The phone in its mount's frame (R; the L one is its own drawing, for its camera is not mirrored): the body and the lens."""
    p = layout.PHONES[eye]
    low = layout.bottom(p)
    y = layout.middle(p)
    body = (cq.Workplane('XY', origin=(low + p['height'] / 2, y, layout.REST_Z)).rect(p['height'], p['width']).extrude(p['thick'])
            .edges('|Z').fillet(p['corner']).faces('|Z').edges().fillet(1.5).val())
    at_y, z, up = layout.lens_in_mount(eye, p)
    lens = cq.Workplane('XY', origin=(up, at_y, z - 0.5)).circle(6.5).extrude(2.0).val()
    return {'body': body.cut(lens), 'lens': lens}


def tube(x0, x1):
    """The square aluminium tube along X, its long edges rounded as drawn ones are."""
    size = layout.TUBE
    outer = cq.Workplane('YZ', origin=(x0, 0, 0)).rect(size, size).extrude(x1 - x0).edges('|X').fillet(TUBE_CORNER)
    return outer.cut(cq.Workplane('YZ', origin=(x0 - 1, 0, 0)).rect(size - 2 * TUBE_WALL, size - 2 * TUBE_WALL).extrude(x1 - x0 + 2)).val()

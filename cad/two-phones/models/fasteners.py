"""Bought fasteners drawn as they look, for the assembly: a hex socket, chamfers,
a nylon insert, a heat-set insert's knurl as a plain band; the threads left out. Not for printing.

Each part stands on the z axis with its bearing face at z = 0: a screw's head
above it and its shank below, a nut above it.
"""
import math

import cadquery as cq

# DIN 912 head d_k, k, socket s, t; DIN 985 nut across flats s, height h, metal part m; DIN 934 nut height m;
# heat-set insert's knurl d.
M5 = dict(d=5.0, head_d=8.5, head_k=5.0, socket=4.0, socket_t=2.5, nut_s=8.0, nut_h=5.0, nut_m=3.8, nut934_m=4.0,
          insert_d=7.0)


def revolve(points):
    """A solid of revolution about Z from an (r, z) outline."""
    plane = cq.Plane(origin=(0, 0, 0), xDir=(1, 0, 0), normal=(0, -1, 0))
    return cq.Workplane(plane).polyline(points).close().revolve(360, (0, 0, 0), (0, 1, 0)).val()


def din912(length, s=M5):
    """Socket head cap screw: head on +z, shank down to z = -length."""
    r, dk, k, tip = s['d'] / 2, s['head_d'], s['head_k'], 0.5
    body = revolve([(0, k), (dk / 2 - 0.4, k), (dk / 2, k - 0.4), (dk / 2, 0), (r, 0),
                    (r, -length + tip), (r - tip, -length), (0, -length)])
    socket = cq.Workplane('XY', origin=(0, 0, k - s['socket_t'])).polygon(6, s['socket'] / math.cos(math.pi / 6)).extrude(s['socket_t'] + 1).val()
    cone = s['socket'] / 2 * math.tan(math.radians(31))   # 118 deg drill point under the hex
    return body.cut(socket, cq.Solid.makeCone(0, s['socket'] / 2, cone, cq.Vector(0, 0, k - s['socket_t'] - cone))).clean()


def hexagon(af, h):
    """A nut's hex, h high, standing on z = 0, corners on +-X, with 30 deg chamfers on the corners at both
    faces down to the across-flats circle."""
    corner = af / math.cos(math.pi / 6) / 2
    prism = cq.Workplane('XY').polygon(6, 2 * corner).extrude(h).val()
    rise = (corner - 0.95 * af / 2) * math.tan(math.radians(30))
    return prism.intersect(revolve([(0, 0), (0.95 * af / 2, 0), (corner + 0.01, rise), (corner + 0.01, h - rise),
                                    (0.95 * af / 2, h), (0, h)]))


def din934(s=M5):
    """Plain hex nut standing on z = 0."""
    h = s['nut934_m']
    return hexagon(s['nut_s'], h).cut(cq.Solid.makeCylinder(s['d'] / 2, h + 2, cq.Vector(0, 0, -1))).clean()


def din985(s=M5):
    """Prevailing torque nut: the steel hex and the nylon insert, both standing on z = 0."""
    r, af, h, m = s['d'] / 2, s['nut_s'], s['nut_h'], s['nut_m']
    collar = af / 2 - 0.6                          # the steel's rolled lip over the insert
    metal = hexagon(af, h).cut(revolve([(0, -1), (r, -1), (r, m), (collar, m), (collar, h - 0.5), (r + 0.3, h - 0.5),
                                 (r + 0.3, h + 1), (0, h + 1)])).clean()
    insert = revolve([(r, m), (collar - 0.05, m), (collar - 0.05, h - 0.55), (r, h - 0.55)])
    return metal, insert


def heat_set_insert(length, s=M5):
    """Brass heat-set insert: its top flush with z = 0, down to z = -length; the knurl drawn as its outer diameter."""
    r, outer, lead = s['d'] / 2, s['insert_d'] / 2, 0.6
    return revolve([(r, 0), (outer, 0), (outer, -length + lead), (outer - lead, -length), (r, -length)])

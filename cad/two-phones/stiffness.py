"""How far a phone turns in its mount under its own weight and a finger: the phone mount as 1 mm cubes of printed plastic,
the phone rigid, joined only where screws and pads press the parts together.

    python stiffness.py             # the table of README.md, some minutes

An estimate, to compare designs by: E is that of a usual print (four walls, 40 % inside), pressed joints count as glued, the
tube as rigid, and creep and slip are left out. The mount's own frame: x up, y along the tube outwards, z forward.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE / 'models', HERE / 'phone-mount' / 'models'):
    sys.path.insert(0, str(folder))
import bought  # noqa: E402
import layout  # noqa: E402
import phone_mount as pm  # noqa: E402

E, NU = 2000.0, 0.35            # MPa
WEIGHT = 0.2 * 9.81             # N, a phone's
FINGER = 5.0                    # N, at the phone's upper end
LO = np.array([-33.0, -52.0, -50.0])      # the grid's corner; its nodes stand at halves: the sole's, the pads', the tube's faces
SIZE = np.array([66, 93, 75])
BASE, BODY = 1, 2


def cubes(shape):
    """Which 1 mm cubes of the grid have their middle inside the solid: rays along x through its mesh."""
    points, faces = shape.tessellate(0.05, 0.2)
    v = np.array([p.toTuple() for p in points])
    middle = LO + 1.0 + 1e-4 * np.array([1.0, 1.7, 2.3])      # off the grid by a hair: no ray meets an edge
    flips = np.zeros(SIZE + [1, 0, 0], np.int32)
    for f in faces:
        a, b, c = v[list(f)]
        area = (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1])
        if abs(area) < 1e-9:
            continue
        lo = np.maximum(np.ceil(np.min([a, b, c], 0)[1:] - middle[1:]).astype(int), 0)
        hi = np.minimum(np.floor(np.max([a, b, c], 0)[1:] - middle[1:]).astype(int), SIZE[1:] - 1)
        if (hi < lo).any():
            continue
        j, k = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing='ij')
        y, z = middle[1] + j, middle[2] + k
        s = ((y - a[1]) * (c[2] - a[2]) - (z - a[2]) * (c[1] - a[1])) / area
        t = ((b[1] - a[1]) * (z - a[2]) - (b[2] - a[2]) * (y - a[1])) / area
        inside = (s >= 0) & (t >= 0) & (s + t <= 1)
        x = a[0] + s * (b[0] - a[0]) + t * (c[0] - a[0])
        i = np.clip(np.ceil(x - middle[0]).astype(int), 0, SIZE[0])
        np.add.at(flips, (i[inside], j[inside], k[inside]), 1)
    return np.cumsum(flips, 0)[:-1] % 2 == 1


def cube_stiffness():
    """The 24 x 24 matrix of a 1 mm cube, 2 x 2 x 2 Gauss points; its corners in the order of CORNERS."""
    c = E / ((1 + NU) * (1 - 2 * NU))
    D = np.diag([c * (1 - NU)] * 3 + [c * (0.5 - NU)] * 3)
    D[:3, :3] += c * NU * (1 - np.eye(3))
    K, g = np.zeros((24, 24)), 0.5 / math.sqrt(3)
    for p in np.array(np.meshgrid([-g, g], [-g, g], [-g, g])).reshape(3, -1).T:
        d = np.zeros((8, 3))
        for n, q in enumerate(CORNERS - 0.5):
            f = 0.5 + 2 * q * p
            for a in range(3):
                d[n, a] = 2 * q[a] * f[(a + 1) % 3] * f[(a + 2) % 3]
        B = np.zeros((6, 24))
        for a in range(3):
            B[a, a::3] = d[:, a]
            b, e = (a + 1) % 3, (a + 2) % 3
            B[3 + a, b::3], B[3 + a, e::3] = d[:, e], d[:, b]
        K += B.T @ D @ B / 8
    return K


CORNERS = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])


class Mount:
    def __init__(self, turn):
        p = pm.defaults()
        lower = bought.phone_clamp()[0]['Phone Clamp Lower'][0]
        ya, za, _ = pm.hinge()
        # the phone's and the body's frame stays; the base and the tube turn under them
        base = pm.base(p).rotate((0, ya, za), (1, ya, za), -turn)
        self.turn, self.p = turn, p
        self.solid = {BASE: cubes(base), BODY: cubes(pm.body(lower, p))}
        self.solid[BASE] &= ~self.solid[BODY]

    def on_tube(self, xyz):
        """Points of this frame in the base's own."""
        t = math.radians(self.turn)
        ya, za, _ = pm.hinge()
        y, z = xyz[:, 1] - ya, xyz[:, 2] - za
        return np.stack([xyz[:, 0], ya + math.cos(t) * y - math.sin(t) * z, za + math.sin(t) * y + math.cos(t) * z], 1)

    def solve(self, arms=2, seated=True):
        """The phone's motion (shift, turn in rad about x, y, z; of its middle) for each load of `loads`."""
        n = SIZE + 1
        ids = lambda ijk: ijk[:, 0] * n[1] * n[2] + ijk[:, 1] * n[2] + ijk[:, 2]
        place = lambda i: np.stack(np.unravel_index(i, n), 1) + LO + 0.5
        many = int(np.prod(n))
        cells = {b: ids((np.argwhere(s)[:, None] + CORNERS).reshape(-1, 3)).reshape(-1, 8) for b, s in self.solid.items()}
        ya, za, _ = pm.hinge()

        # where the hinge and the lock screws press the body onto the base, both have the same nodes
        both = np.intersect1d(np.unique(cells[BASE]), np.unique(cells[BODY]))
        at, on = place(both), self.on_tube(place(both))
        near = lambda c, yz, r: np.hypot(c[:, 1] - yz[0], c[:, 2] - yz[1]) < r
        joint = near(at, (ya, za), 5.5) & (np.abs(at[:, 0]) > 11)
        locks = near(on, (pm.LOCK_Y, pm.LOCK_Z), 6.0) & (at[:, 0] > 21 if arms == 1 else np.abs(at[:, 0]) > 21)
        glued = np.zeros(many, bool)
        glued[both[joint | locks]] = True
        self.joined = int(joint.sum()), int(locks.sum())
        base = np.where(glued[cells[BASE]], cells[BASE], cells[BASE] + many)
        cell = np.concatenate([base, cells[BODY]])

        nodes, cell = np.unique(cell, return_inverse=True)
        cell = cell.reshape(-1, 8)
        is_base, xyz = nodes >= many, place(nodes % many)
        on = self.on_tube(xyz)

        # the base on the tube: seated, its plate on the tube's face and its teeth on the far corners; else the teeth alone
        far = -pm.GAP - self.p['tube']
        held = is_base & (np.abs(on[:, 2] - far) < 1.2) & (np.abs(on[:, 0]) > 11) & (np.abs(on[:, 0]) < 13.6)
        if seated:
            held |= is_base & (np.abs(on[:, 2] + pm.GAP) < 0.6) & (np.abs(on[:, 0]) < 12.6)
        # the phone on the body: the fixed jaw and the four pads
        x, y, z = xyz.T
        rest = ~is_base & (np.abs(z - 10) < 0.7) & (np.abs(np.abs(x) - pm.PAD_AT) < 4)
        rest &= (np.abs(y - pm.OUTER_PAD_Y) < 4.6) | (np.abs(y - pm.INNER_PAD_Y) < 4.6)
        jaw = ~is_base & (np.abs(y - layout.JAW_Y) < 0.7) & (z > 13) & (np.abs(x) > 19)
        carried = rest | jaw
        self.touching = int(held.sum()), int(rest.sum()), int(jaw.sum())

        # unknowns: three per free node and the phone's six
        kind = np.zeros(len(nodes), int)
        kind[held], kind[carried] = 1, 2
        free = np.cumsum(kind == 0) - 1
        dofs = 3 * int((kind == 0).sum()) + 6
        phone = layout.PHONES['b']
        middle = np.array([layout.bottom(phone) + phone['height'] / 2, layout.middle(phone), layout.REST_Z + phone['thick'] / 2])
        rows, cols, vals = [], [], []
        f = np.flatnonzero(kind == 0)
        for a in range(3):
            rows.append(3 * f + a), cols.append(3 * free[f] + a), vals.append(np.ones(len(f)))
        c = np.flatnonzero(kind == 2)
        arm = xyz[c] - middle
        for a in range(3):
            rows.append(3 * c + a), cols.append(np.full(len(c), dofs - 6 + a)), vals.append(np.ones(len(c)))
            b, e = (a + 1) % 3, (a + 2) % 3           # (turn x arm)_a = turn_b arm_e - turn_e arm_b
            rows.append(3 * c + a), cols.append(np.full(len(c), dofs - 3 + b)), vals.append(arm[:, e])
            rows.append(3 * c + a), cols.append(np.full(len(c), dofs - 3 + e)), vals.append(-arm[:, b])
        T = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (3 * len(nodes), dofs)).tocsr()
        dof = (3 * cell[:, :, None] + np.arange(3)).reshape(len(cell), 24)
        K = coo_matrix((np.tile(cube_stiffness().ravel(), len(cell)), (np.repeat(dof, 24, 1).ravel(), np.tile(dof, (1, 24)).ravel())),
                       (3 * len(nodes),) * 2).tocsr()
        K = T.T @ K @ T
        # pieces that hang on nothing (a corner cube) get a hair of stiffness
        K = K + diags(np.full(dofs, 1e-7 * E))
        scaled = diags(1 / K.diagonal())
        out = {}
        upper = np.array([layout.bottom(phone) + phone['height'] - 5, middle[1], layout.REST_Z]) - middle
        for name, force, where in (('weight down', (-WEIGHT, 0, 0), np.zeros(3)), ('weight along the tube', (0, WEIGHT, 0), np.zeros(3)),
                                   ('weight forward', (0, 0, WEIGHT), np.zeros(3)), ('finger on the upper end', (0, 0, FINGER), upper)):
            rhs = np.zeros(dofs)
            rhs[-6:-3], rhs[-3:] = force, np.cross(where, force)
            u, bad = cg(K, rhs, rtol=1e-6, maxiter=20000, M=scaled)
            assert not bad, f'{name}: not solved'
            out[name] = u[-6:]
        lens = np.array(layout.lens_in_mount('b', phone))[[2, 0, 1]] - middle
        return {name: (np.degrees(u[3:]), u[:3] + np.cross(u[3:], lens)) for name, u in out.items()}


def beam(length, load, wall=bought.TUBE_WALL, size=layout.TUBE, young=69000.0):
    """The tube held at the handle: how far its end turns (deg) under `load` across it, N, and under the same at 35 mm before it."""
    inner = size - 2 * wall
    bend = load * length ** 2 / (2 * young * (size ** 4 - inner ** 4) / 12)
    middle = size - wall
    twist = load * 35 * length / (young / 2.66 * middle ** 3 * wall)
    return math.degrees(bend), math.degrees(twist)


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    m = Mount(layout.TURN)
    print('cubes: base', int(m.solid[BASE].sum()), 'body', int(m.solid[BODY].sum()))
    print('turn of the phone, thousandths of a degree about the vertical / the tube / the view; shift of its lens, mm')
    for name, how in (('as it is', {}), ('with the upper lock arm alone', dict(arms=1)), ('held on the tube by its teeth alone', dict(seated=False))):
        result = m.solve(**how)
        print(f'{name}   (nodes: hinge, locks {m.joined}; tube, rest, jaw {m.touching})')
        for load, (turn, shift) in result.items():
            print(f'  {load:26s}' + ' / '.join(f'{1000 * v:6.1f}' for v in turn) + f'    {np.linalg.norm(shift):.3f}')
    for eye in 'ab':
        far = max(abs(layout.node(eye) + layout.SIDE[eye] * v) for v in layout.BASE_Y) - 14
        print(f'the tube at phone {eye}, {far:.0f} mm from the handle, 3 N there: turned by {1000 * beam(far, 3.0)[0]:.1f}, twisted by {1000 * beam(far, 3.0)[1]:.1f} thousandths of a degree')

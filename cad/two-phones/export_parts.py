"""Write the printable parts of the two-phone scanner in their print orientation: export/, and phone-mount/export/ for what is a
remix (its own licence). Then `python check.py`.

    python export_parts.py

STL for all of them, STEP for those that are drawn as solids; the phone mount's bodies are cut from the clamp's mesh, and as
STEP each would be 40 MB. The jaw, screw and knurled head of the phone clamp are in ../phone-clamp/export, the laser's ball, its
nut and its clamp for a 21.6 mm pointer in ../export.
"""
import sys
from pathlib import Path

import cadquery as cq
import numpy as np

HERE = Path(__file__).resolve().parent
for folder in (HERE / 'models', HERE / 'phone-mount' / 'models', HERE.parent / 'models'):
    sys.path.insert(0, str(folder))
import handle  # noqa: E402
import laser_clamp_cross  # noqa: E402
import phone_mount  # noqa: E402

OUT, MOUNT_OUT = HERE / 'export', HERE / 'phone-mount' / 'export'
# (axis, deg) from the drawing to the bed: the frame and its clamp on a side, the panels' checkering up, the mount's bases upside
# down on their walls' flat tops, its bodies as drawn, on the ends of their lock arms
LAY = {'handle': ((0, 1, 0), 90), 'handle_clamp': ((0, 1, 0), 90), 'panel_left': ((0, 1, 0), 90), 'panel_right': ((0, 1, 0), -90),
       'phone_mount_base_R': ((1, 0, 0), 180), 'phone_mount_base_L': ((1, 0, 0), 180)}


def snap(path):
    """Corners to a ten-thousandth of a millimetre: where two faces meet, the kernel writes some of them a rounding apart, and
    a strict reader then sees a slit."""
    raw = path.read_bytes()
    tris = np.frombuffer(raw, np.dtype([('normal', '<f4', (3,)), ('v', '<f4', (3, 3)), ('attr', '<u2')]), offset=84).copy()
    tris['v'] = np.round(tris['v'].astype(float), 4) + 0.0
    path.write_bytes(raw[:84] + tris.tobytes())


def write(name, shape, folder, step):
    axis, angle = LAY.get(name, ((0, 0, 1), 0))
    lying = shape.rotate((0, 0, 0), axis, angle)
    lying = lying.translate((0, 0, -lying.BoundingBox().zmin))
    lying.exportStl(str(folder / f'{name}.stl'), 0.02, 0.1)
    snap(folder / f'{name}.stl')
    if step:
        cq.exporters.export(cq.Workplane(obj=shape), str(folder / f'{name}.step'))
    size = lying.BoundingBox()
    print(f'{name:22s} {size.xlen:6.1f} x {size.ylen:5.1f} x {size.zlen:5.1f} mm, {shape.Volume() / 1000:5.1f} cm3')


if __name__ == '__main__':
    for name, shape in handle.parts(handle.defaults()).items():
        write(name, shape, OUT, step='panel' not in name)        # the panels' checkering makes 4 MB of STEP each
    module = {k: v['default'] for k, v in laser_clamp_cross.PARAMS.items()} | {'laser_d': 12.0}
    write('laser_clamp_cross_12', laser_clamp_cross.build(module), OUT, step=True)
    for name, shape in phone_mount.parts().items():
        write(name, shape, MOUNT_OUT, step='base' in name)

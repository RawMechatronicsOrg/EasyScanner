"""The two-phone scanner assembled: two phones on a 25 x 25 mm tube, a line laser between them, a handle under the middle.

    python build_assembly.py              # two_phones.step, .glb and renders/*.jpg
    python build_assembly.py --no-render  # or --render-only

What is placed is what is printed, but for the phone clamp's base, which stands here as the Easy Scanner's assembly draws it
(models/bought.py), and the grip panels, whose checkering is left out: it would be half of the file. The phones, the tube, the
laser and the screws are stand-ins. Where everything goes, and the frame, is in ../layout.py.
"""
import sys
from pathlib import Path

import cadquery as cq

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE.parent / 'models', HERE.parent / 'phone-mount' / 'models', HERE.parents[1] / 'models'):
    sys.path.insert(0, str(folder))
import ball_mount as bm  # noqa: E402
import bought  # noqa: E402
import fasteners  # noqa: E402
import handle  # noqa: E402
import laser_clamp_cross  # noqa: E402
import layout  # noqa: E402
import phone_mount  # noqa: E402

GREEN, PINK, SAND = (0.235, 0.29, 0.196), (0.925, 0.392, 0.58), (0.72, 0.6, 0.36)
ALU, FRAME, WALNUT, STEEL = (0.8, 0.8, 0.82), (0.2, 0.21, 0.23), (0.36, 0.2, 0.12), (0.55, 0.56, 0.6)
NYLON, BRASS, GLASS, LENS = (0.2, 0.4, 0.9), (0.78, 0.63, 0.3), (0.05, 0.05, 0.06), (0.35, 0.45, 0.6)
LASER_D, LASER_LEN = 12.0, 30.0
# Where the strobe's LEDs can go: over the laser, midway between the lenses, behind both. Left free, nothing is drawn there.
LEDS = ((-24.0, 24.0), (5.0, 28.0), (92.0, 124.0))


def put(eye):
    """The mount's own frame on the tube: its x up, its y along the tube, its z forward."""
    return cq.Location(cq.Plane(origin=(layout.node(eye), layout.GAP + layout.TUBE / 2, 0), xDir=(0, 0, 1), normal=(0, 1, 0)))


def node(eye, clamp, drawn, mounts):
    """{name: (shape, colour)} of one phone with all that holds it. b is the R version, a the L one, its mirror image."""
    tag = {'a': 'L', 'b': 'R'}[eye]
    ya, za, _ = phone_mount.hinge()
    turn = lambda shape: shape.rotate((0, ya, za), (1, ya, za), layout.TURN)
    flip = (lambda shape: shape) if eye == 'b' else phone_mount.mirrored
    out = {'Phone Mount Base': (mounts[f'phone_mount_base_{tag}'], GREEN),
           'Phone Mount Body': (flip(turn(flip(mounts[f'phone_mount_body_{tag}']))), SAND)}
    for name, shape in phone_mount.hardware().items():
        out[name] = flip(shape), NYLON if 'Nut Insert' in name else BRASS if 'Insert' in name else STEEL
    phone = layout.PHONES[eye]
    out_by = phone['width'] + 2 * layout.lean(phone) - drawn       # the jaw's way
    for name, (shape, _) in clamp.items():
        if name != 'Phone Clamp Lower':
            jaw = 'Upper' in name
            out[name] = flip(turn(shape.translate((0, -out_by, 0)) if jaw else shape)), GREEN if jaw else PINK
    for name, shape in bought.phone(eye).items():
        out[f'Phone {name}'] = flip(turn(shape)), GLASS if name == 'body' else LENS
    at = put(eye)
    return {f'{name} {eye}': (shape.moved(at), colour) for name, (shape, colour) in out.items()}


def laser(p, diameter=LASER_D, length=LASER_LEN):
    """The ball, its nut backed off, the clamp across the screw and the laser in it, on the handle's collet."""
    mount = {k: v['default'] for k, v in bm.PARAMS.items()}
    d = bm.dims(mount)
    own = {k: v['default'] for k, v in laser_clamp_cross.PARAMS.items()} | {'laser_d': diameter}
    seat = d['zc'] + d['flat_z'] + own['boss'] + laser_clamp_cross.CLAMP_FLOOR            # under the screw's head
    axis = seat + bm.HEAD_H + (diameter - own['laser_grip']) / 2
    up = lambda shape: shape.translate((0, 0, handle.collet_base(p)))
    return {'Laser Mount Ball': (up(bm.ball(d)), PINK), 'Laser Mount Nut': (up(bm.nut(mount, d).rotate((0, 0, 0), (0, 0, 1), -90)), PINK),
            'Laser Clamp': (up(laser_clamp_cross.build(own)), GREEN), 'Laser Clamp Screw': (up(fasteners.din912(25.0).translate((0, 0, seat))), STEEL),
            'Laser': (up(cq.Solid.makeCylinder(diameter / 2, length, cq.Vector(0, length / 2, axis), cq.Vector(0, -1, 0))), BRASS)}


def tube_ends():
    return [layout.node(e) + layout.SIDE[e] * (layout.BASE_Y[1] + 5) for e in 'ab']


def parts(mounts=None, own=None):
    """{name: (shape, colour)} of everything in place. `mounts`, `own`: phone_mount.parts() and handle.parts(), if built already."""
    assert abs(phone_mount.hinge()[0] - layout.HINGE[0]) + abs(phone_mount.hinge()[1] - layout.HINGE[1]) < 1e-6, 'layout.HINGE'
    assert (phone_mount.GAP, phone_mount.SOLE_Y) == (layout.GAP, layout.BASE_Y), 'layout.GAP, BASE_Y'
    assert abs(phone_mount.BAR_Z + phone_mount.defaults()['pads'] - layout.REST_Z) < 1e-6, 'layout.REST_Z'
    clamp, drawn = bought.phone_clamp()
    mounts = mounts or phone_mount.parts(clamp['Phone Clamp Lower'][0])
    p = handle.defaults() | {'tube': layout.TUBE}
    out = {'Tube 25x25': (bought.tube(*tube_ends()), ALU)}
    for eye in 'ab':
        out |= node(eye, clamp, drawn, mounts)
    out |= laser(p)
    own = own or handle.parts(p, checkered=False)
    out |= {'Handle Frame': (own['handle'], FRAME), 'Handle Clamp': (own['handle_clamp'], FRAME),
            'Grip Panel Left': (own['panel_left'], WALNUT), 'Grip Panel Right': (own['panel_right'], WALNUT)}
    for name, shape in handle.hardware(p).items():
        out[f'Handle {name}'] = shape, BRASS if 'insert' in name else STEEL
    return out


def render(items, folder, size=(1500, 1000)):
    """The VIEWS as pictures. One window for all: a second one takes minutes to open on Windows."""
    import vtkmodules.all as vtk
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    import numpy as np

    ren = vtk.vtkRenderer()
    ren.SetBackground(1, 1, 1)
    for shape, colour in items:
        points, faces = shape.tessellate(0.05, 0.2)
        data = vtk.vtkPolyData()
        pts, tri = vtk.vtkPoints(), vtk.vtkCellArray()
        pts.SetData(numpy_to_vtk(np.array([v.toTuple() for v in points]), deep=True))
        f = np.array(faces, np.int64)
        tri.SetCells(len(f), numpy_to_vtkIdTypeArray(np.hstack([np.full((len(f), 1), 3), f]).ravel(), deep=True))
        data.SetPoints(pts), data.SetPolys(tri)
        smooth, edges = vtk.vtkPolyDataNormals(), vtk.vtkFeatureEdges()
        smooth.SetInputData(data), smooth.SetFeatureAngle(30)
        edges.SetInputData(data), edges.SetFeatureAngle(35), edges.ColoringOff()
        edges.BoundaryEdgesOff(), edges.NonManifoldEdgesOff()
        for source, dark in ((smooth, 1.0), (edges, 0.25)):
            mapper, actor = vtk.vtkPolyDataMapper(), vtk.vtkActor()
            mapper.SetInputConnection(source.GetOutputPort()), mapper.ScalarVisibilityOff()
            actor.SetMapper(mapper), actor.GetProperty().SetColor(*(dark * c for c in colour))
            actor.GetProperty().SetSpecular(0.15 if dark == 1 else 0), actor.GetProperty().SetAmbient(0.25)
            ren.AddActor(actor)
    win = vtk.vtkRenderWindow()
    win.SetOffScreenRendering(1), win.SetMultiSamples(8), win.SetSize(*size), win.AddRenderer(ren)
    cam = ren.GetActiveCamera()
    for name, (eye, focus, up, angle) in VIEWS.items():
        cam.SetPosition(*eye), cam.SetFocalPoint(*focus), cam.SetViewUp(*up), cam.SetViewAngle(angle)
        ren.ResetCameraClippingRange()
        win.Render()
        grab, write = vtk.vtkWindowToImageFilter(), vtk.vtkJPEGWriter()
        grab.SetInput(win), grab.ReadFrontBufferOff(), write.SetQuality(88)
        write.SetInputConnection(grab.GetOutputPort()), write.SetFileName(str(folder / f'{name}.jpg')), write.Write()
        print('wrote', folder / f'{name}.jpg')


VIEWS = {'front': ((-420, 760, 330), (-22, 0, 15), (0, 0, 1), 19), 'operator': ((330, -800, 330), (-22, 0, 5), (0, 0, 1), 19),
         'mount': ((330, -330, 250), (25, 20, 10), (0, 0, 1), 25)}

if __name__ == '__main__':
    placed = parts()
    if '--render-only' in sys.argv:
        render(placed.values(), HERE / 'renders')
        raise SystemExit
    assembly = cq.Assembly(name='Two-phone scanner')
    for name, (shape, colour) in placed.items():
        assembly.add(shape, name=name, color=cq.Color(*colour))
    assembly.export(str(HERE / 'two_phones.step'))
    assembly.export(str(HERE / 'two_phones.glb'), tolerance=0.1, angularTolerance=0.3)
    print('wrote', HERE / 'two_phones.step', HERE / 'two_phones.glb')
    if '--no-render' not in sys.argv:
        (HERE / 'renders').mkdir(exist_ok=True)
        render(placed.values(), HERE / 'renders')

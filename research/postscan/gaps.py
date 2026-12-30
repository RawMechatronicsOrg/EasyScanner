"""What the scan missed and where to stand to get it, while the object still lies there.

  gaps.py <capture>        a minute or two: a quick cloud from a part of the frames, then the picture gaps.png
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from camera import project
from views import coverage, pinholes

FEW = 3  # frames: fewer than this do not make a colour
SHOULD = 1.0  # cm2: a smaller hole is not worth going back for, unless the object is small itself


def worth_it(mesh):
    """The smallest hole that counts, mm2."""
    return min(100 * SHOULD, 0.02 * mesh.area[~mesh.under].sum())


def missed(mesh, frames_seen):
    """Faces nobody measured or hardly any frame shows, the underside aside; in pieces worth going back for."""
    bad = np.where((mesh.unseen | (frames_seen < FEW)) & ~mesh.under)[0]
    n = np.full(len(mesh.F), -1)
    n[bad] = np.arange(len(bad))
    e = np.sort(np.concatenate([mesh.F[:, [0, 1]], mesh.F[:, [1, 2]], mesh.F[:, [2, 0]]]), 1)
    o = np.lexsort((e[:, 1], e[:, 0]))
    a, b = np.tile(np.arange(len(mesh.F)), 3)[o].reshape(-1, 2).T
    k = (n[a] >= 0) & (n[b] >= 0)
    if not len(bad):
        return bad
    lab = connected_components(csr_matrix((np.ones(k.sum()), (n[a[k]], n[b[k]])), shape=(len(bad),) * 2), directed=False)[1]
    return bad[np.bincount(lab, mesh.area[bad])[lab] > worth_it(mesh)]


def hidden(cap, poses, small, height, cell=3.0):
    """Where the print of the board is never seen: under the object, all of it, scanned or not. -> mask over cells
    (x, y) of the board. A window of 33 mm must look like the print in several frames to count as paper."""
    w, h = cap.board_size
    x, y = np.arange(cell / 2, w, cell), np.arange(cell / 2, h, cell)
    P = np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)
    P = np.c_[P, height(P)]
    sheet = cv2.GaussianBlur(cap.board.cv().generateImage((int(w * 2), int(h * 2))), (0, 0), cell * 0.8).astype(np.float32)
    shape = len(x), len(y)
    want = cv2.remap(sheet, (P[:, 0] * 2 - 0.5).reshape(shape).astype(np.float32), ((h - P[:, 1]) * 2 - 0.5).reshape(shape).astype(np.float32), cv2.INTER_LINEAR) / 255

    def mean(a):
        return cv2.boxFilter(a.astype(np.float32), -1, (11, 11), borderType=cv2.BORDER_CONSTANT)

    votes, looks = np.zeros(shape), np.zeros(shape)
    for k, im in zip(small["pose"], small["picture"]):
        if poses.without[k] or poses.own[k] < 4:
            continue  # no board in it, or hardly any
        Y = P @ poses.R[k].T + poses.t[k]
        uv = ((project(Y, poses.lens(k)) + 0.5) / 3 - 0.5).reshape(*shape, 2).astype(np.float32)
        ok = ((Y[:, 2].reshape(shape) > 50) & (uv > 1).all(2) & (uv < np.array(cap.sizes[poses.phone[k]]) / 3 - 2).all(2)).astype(np.float32)
        got = cv2.remap(im, uv, None, cv2.INTER_LINEAR).astype(np.float32)
        n = np.maximum(mean(ok), 1e-3)
        a, b = mean(got * ok) / n, mean(want * ok) / n
        va, vb = mean(got * got * ok) / n - a * a, mean(want * want * ok) / n - b * b
        like = (mean(got * want * ok) / n - a * b) / np.sqrt(np.maximum(va, 1) * np.maximum(vb, 1e-4))
        can = (ok > 0) & (n > 0.8) & (vb > 0.02)
        looks += can
        votes += can & (like > 0.75)
    paper, asked = votes >= np.maximum(3, 0.08 * looks), looks >= 5
    m = cv2.morphologyEx((asked & ~paper).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0  # the window's own reach


def beyond(mesh, mask, cell=3.0):
    """The part of the object the scan never touched: cells hidden from every frame outside the measured body. ->
    (middles, normals, areas) of a wall as high as the object about them and of a lid over them; the area they cover."""
    mid = np.stack(np.meshgrid(*[(np.arange(n) + 0.5) * cell for n in mask.shape], indexing="ij"), -1)
    P = mesh.object_frame(np.concatenate([mid, np.zeros((*mask.shape, 1))], -1).reshape(-1, 3))
    known = np.zeros(mask.shape, np.uint8)
    v = (mesh.V[~mesh.guessed] @ mesh.R + mesh.o)[:, :2]
    c = (v / cell).astype(int)
    c = c[(c >= 0).all(1) & (c < mask.shape).all(1)]
    known[c[:, 0], c[:, 1]] = 1
    known = cv2.morphologyEx(known, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    whole = cv2.dilate(known, np.ones((5, 5), np.uint8))
    extra = cv2.morphologyEx((mask & (whole == 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(extra)
    reach = cv2.dilate(whole, np.ones((5, 5), np.uint8)) > 0  # only what touches the body is the body's
    keep = [i for i in range(1, n) if (reach & (lab == i)).any() and (lab == i).sum() * cell**2 > 300]
    extra = np.isin(lab, keep)
    if not extra.any():
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), extra
    high, inside = mesh.V[:, 2].max(), np.pad(extra | (whole > 0), 1)
    M, N, A = [P[extra.ravel()] + [0, 0, high]], [np.tile([0, 0, 1.0], (extra.sum(), 1))], [np.full(extra.sum(), cell**2)]
    for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        edge = extra & ~inside[1 + d[0]:inside.shape[0] - 1 + d[0], 1 + d[1]:inside.shape[1] - 1 + d[1]]
        M.append(P[edge.ravel()] + mesh.R @ np.array([*d, 0]) * cell / 2 + [0, 0, high / 2])
        N.append(np.tile(mesh.R @ np.array([*d, 0.0]), (edge.sum(), 1)))
        A.append(np.full(edge.sum(), cell * high))
    return np.concatenate(M), np.concatenate(N), np.concatenate(A), extra


def shown(scene, C, N, p, apart=0.0):
    """Which of the places C, normals N, a phone at p sees, and not too much from the side. Of two phones, `apart` mm from each
    other on a level about p: which either sees and the laser between them reaches."""
    def free(p, steep):
        d = p - C
        r = np.linalg.norm(d, axis=1, keepdims=True)
        hid = scene.test_occlusions(o3d.core.Tensor(np.c_[C + N * 0.05, d / r].astype(np.float32))).numpy()
        return ((d * N).sum(1) / r[:, 0] > steep) & ~hid
    if not apart:
        return free(p, 0.35)
    side = np.array([-p[1], p[0], 0]) / max(np.hypot(*p[:2]), 1e-6) * apart / 2
    return free(p, 0.1) & (free(p + side, 0.35) | free(p - side, 0.35))


def stands(mesh, C, N, area, most=4, apart=0.0):
    """Places for the phone, or for the middle between two, the one that shows most of what is missing first: (place mm, cm2 it shows)."""
    far = float(np.clip(1.4 * np.ptp(mesh.V, axis=0).max(), 260, 420))
    mid = np.r_[C[:, :2].mean(0) / 2, mesh.V[:, 2].max() / 2]
    s = mesh.scene()
    places, shows = [], []
    for up in (25, 40, 58, 80):
        for turn in range(0, 360, 15):
            u, a = np.radians(up), np.radians(turn)
            p = mid + far * np.array([np.cos(u) * np.cos(a), np.cos(u) * np.sin(a), np.sin(u)])
            places.append(p)
            shows.append(shown(s, C, N, p, apart))
    left, out, whole = np.ones(len(C), bool), [], area.sum()
    while len(out) < most:
        gain = [area[v & left].sum() for v in shows]
        i = int(np.argmax(gain))
        if gain[i] < max(worth_it(mesh), 0.08 * whole):
            break
        out.append((places[i], float(gain[i] / 100)))
        left &= ~shows[i]
    return out, float(area[left].sum() / 100)


def find(mesh, poses, cap, small, height, report):
    """-> faces of the mesh that are missing, and the cells of the object that lie outside of it"""
    i = np.unique(np.linspace(0, len(poses.frame) - 1, 300).astype(int))
    R, t = mesh.poses(poses.R[i], poses.t[i])
    seen = coverage(mesh, R, t, pinholes(poses, i), np.array(cap.sizes)[poses.phone[i]])
    bad = missed(mesh, seen)
    M, N, A, extra = beyond(mesh, hidden(cap, poses, small, height))
    if extra.any():  # the cut ends of the model there are no surface of the object
        c = ((mesh.middle[bad] @ mesh.R + mesh.o)[:, :2] / 3).astype(int)
        near = cv2.dilate(extra.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        c = np.clip(c, 0, np.array(near.shape) - 1)
        bad = bad[~near[c[:, 0], c[:, 1]]]
    C, N, A = np.concatenate([mesh.middle[bad], M]), np.concatenate([mesh.Fn[bad], N]), np.concatenate([mesh.area[bad], A])
    put, lost = stands(mesh, C, N, A, apart=poses.apart()) if len(C) else ([], 0.0)
    if poses.apart():
        report.update(phones=2)
    side = mesh.area[~mesh.under].sum() + A[len(bad):].sum()
    report.update(missed_cm2=round(float(A.sum() / 100), 1), missed_share=float(A.sum() / side), never_touched_cm2=round(float(extra.sum() * 9 / 100), 1),
                  out_of_reach_cm2=round(lost, 1),
                  stand=[{"place_mm": [round(float(v)) for v in p], "up_deg": round(float(np.degrees(np.arcsin(p[2] / np.linalg.norm(p))))),
                          "shows_cm2": round(g, 1)} for p, g in put])
    return bad, extra


def advice(report, surface=()):
    """The same in words; `surface`: the report of that step."""
    out = []
    if surface and surface.get("averaged_over_mm", 0) > 0.75:
        out.append("The laser line passed too rarely: move it more slowly, or go over the same places again.")
    if report["never_touched_cm2"]:
        out.append(f"The object is bigger than what was scanned: the laser did not reach a part of it, {report['never_touched_cm2']:.0f} cm² on the table.")
    for i, s in enumerate(report["stand"], 1):
        p = np.array(s["place_mm"])
        out.append(f"{i}. Stand at arrow {i}: {'the middle between the phones' if report.get('phones') else 'phone'} {p[2] / 10:.0f} cm above the table, tilted {s['up_deg']}°, {np.linalg.norm(p) / 10:.0f} cm from the object. "
                   f"It shows {s['shows_cm2']:.0f} cm² of {report['missed_cm2']:.0f}.")
    if report["out_of_reach_cm2"] > min(SHOULD, 0.3 * report["missed_cm2"]):
        out.append(f"{'Another ' if out else ''}{report['out_of_reach_cm2']:.0f} cm² cannot be seen with the object lying like this: turn it over and scan it a second time.")
    return out or ["Nothing is missing, the object can be taken away."]


def draw(mesh, bad, extra, poses, cap, report, path):
    """The film's most upright frame, what is missing in red, an arrow for every place to stand."""
    R, t = mesh.poses(poses.R, poses.t)
    corners = np.array([[x, y, z] for x in (mesh.V[:, 0].min(), mesh.V[:, 0].max()) for y in (mesh.V[:, 1].min(), mesh.V[:, 1].max()) for z in (0, mesh.V[:, 2].max())])
    Y = np.einsum("nij,mj->nmi", R, corners) + t[:, None]
    uv = project(Y, poses.lens(np.arange(len(Y)))[..., None])
    whole = ((uv > 40) & (uv < np.array(cap.sizes)[poses.phone][:, None] - 41)).all((1, 2)) & (Y[..., 2].min(1) > 30)
    k = int(np.argmax(-R[:, 2, 2] + whole + 0.1 * poses.sharp / poses.sharp.max()))
    im = cap.each(_same, [poses.frame[k]])[0]
    size = np.array(cap.sizes[poses.phone[k]])
    at = lambda P: np.round(project(P @ R[k].T + t[k], poses.lens(k))).astype(int)
    red, eye = im.copy(), -R[k].T @ t[k]
    front = bad[((eye - mesh.middle[bad]) * mesh.Fn[bad]).sum(1) > 0]
    for tri in at(mesh.V[mesh.F[front]].reshape(-1, 3)).reshape(-1, 3, 2):
        cv2.fillConvexPoly(red, tri, (40, 40, 255))
    high = mesh.V[:, 2].max()
    for i, j in np.argwhere(extra):
        q = mesh.object_frame(np.array([[i + a, j + b, 0] for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]) * 3.0) + [0, 0, high]
        cv2.fillConvexPoly(red, at(q), (40, 40, 255))
    im = cv2.addWeighted(red, 0.6, im, 0.4, 0)
    long = float(np.ptp(mesh.V, axis=0).max())
    for i, s in enumerate(report["stand"], 1):
        d = np.array([*s["place_mm"][:2], 0.0])
        d = d / max(np.linalg.norm(d), 1e-6)
        a, b = at(np.stack([d * (0.95 * long), d * (0.62 * long)]))
        a, b = (np.clip(p, 30, size - 31) for p in (a, b))
        for colour, thick in (((0, 0, 0), 14), ((0, 220, 255), 8)):
            cv2.arrowedLine(im, a.tolist(), b.tolist(), colour, thick, cv2.LINE_AA, tipLength=0.35)
        cv2.circle(im, a.tolist(), 24, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.putText(im, str(i), (int(a[0]) - 11, int(a[1]) + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 220, 255), 3, cv2.LINE_AA)
    cv2.imwrite(str(path), im)


def _same(_, im):
    return im


def make(job, mesh, poses, cap, height, name="gaps"):
    def run(r):
        bad, extra = find(mesh, poses, cap, np.load(job.work / "small.npz"), height, r)
        draw(mesh, bad, extra, poses, cap, r, job.out / f"{name}.png")
    job.step(name, [f"{name}.png"], run)
    return advice(job.report[name], job.report.get("surface", {}))


def main():
    from capture import Capture
    from stages import Job, make_cloud, make_mesh
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("capture", nargs="+", help="several: scans that go on with each other, the board and the thing on it untouched in between")
    p.add_argument("--seconds", nargs=2, type=float, metavar=("FROM", "TO"))
    p.add_argument("--out", help="default: <capture>.gaps beside the last")
    p.add_argument("--poses", metavar="boardless.jsonl", help="the tracker's poses, for frames without the board (default: the live run's own, <capture>.engine/boardless.jsonl)")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cap = Capture(a.capture, a.seconds, most=900, told=a.poses)
    job = Job(a.out or f"{Path(a.capture[-1])}.gaps", again=True)
    poses, _, s, ground = make_cloud(cap, job, fine=False)
    print("\n".join(make(job, make_mesh(job, s, ground, faces=40000), poses, cap, ground.height)))
    print(job.out / "gaps.png")


if __name__ == "__main__":
    main()

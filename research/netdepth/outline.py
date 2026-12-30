"""Two smaller questions: does the net part the object from the table where no line passed, and would its shape have told early where to
scan next.

    gpy outline.py WORK [scan ...] [--net base]

With `bands-40-0` and `passes-0-0` (a twentieth of the passes) of hide.py."""

import argparse

import numpy as np
import open3d as o3d
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

import common
import depth
import hide
import trial

OVER = 2.5  # mm over the paper: the object, as postscan has it


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work")
    p.add_argument("scan", nargs="*")
    p.add_argument("--net", default="base")
    a = p.parse_args()
    for name in a.scan or common.scans(a.work):
        scan = common.Scan(a.work, name)
        T, pic, M = hide.Truth(scan), depth.Pictures(scan, a.net), scan.mesh
        full = trial.scene(M.V @ M.R + M.o, M.F)
        z = np.load(scan.dir / "trial" / "bands-40-0.npz")
        near, got = cKDTree(z["rest_P"]), []
        known = z["F"][(near.query(z["V"])[0] < trial.IN_GAP)[z["F"]].mean(1) > 0.5]
        told = depth.Told(z["rest_P"].astype(float), z["rest_n"].astype(float), trial.scene(z["V"], known), pic)
        wh = [depth.whole(pic, told, k) for k in range(len(pic))]
        misses = depth.Misses(pic, told, wh)
        for k, w in list(enumerate(wh))[::6]:
            if w is None:
                continue
            ray = pic.rays(k) @ pic.R[k]
            hit = full.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(pic.C[k], ray.shape), ray], -1).astype(np.float32)))["t_hit"].numpy()
            true = np.isfinite(hit)
            X = pic.C[k] + np.where(true, hit, 0)[..., None] * ray
            tall = true & (scan.ground.over(X.reshape(-1, 3)).reshape(true.shape) > OVER)
            gap = np.zeros_like(true)
            gap[tall] = near.query(X[tall])[0] > 5
            told_ = (scan.ground.over(pic.world(k, depth.tied(pic, told, k, w, misses)[0]).reshape(-1, 3)).reshape(true.shape) > OVER)
            about = binary_dilation(true, iterations=int(15 * pic.K[k, 0, 0] / np.linalg.norm(pic.C[k] - X[true].mean(0))))
            far = ~true & about  # the table 15 mm about it
            got.append([(told_ & tall).sum() / (told_ & (tall | far) | tall).sum(), told_[gap].mean() if gap.any() else np.nan, told_[far].mean()])
        g = np.nanmedian(got, 0)
        print(f"{name}: object against table by the net's height: overlap {g[0]:.0%}; of the object further than 5 mm from any line {g[1]:.0%} is told as object; of the table 15 mm about it {g[2]:.0%} is", flush=True)
        for f in sorted((scan.dir / "trial").glob("passes-0-?.npz")):
            z = np.load(f)
            P, n = T.P[z["gap"]], T.n[z["gap"]]
            s = trial.scene(z["V"], z["F"]).compute_closest_points(o3d.core.Tensor(P.astype(np.float32)))["primitive_normals"].numpy()
            m = z[f"net_{a.net}_n"][cKDTree(z[f"net_{a.net}_P"]).query(P)[1]]
            deg = lambda v: np.degrees(np.arccos(np.clip((v * n).sum(1), -1, 1)))  # noqa: E731
            print(f"   {f.stem}: {len(P) / T.sure.sum():.0%} of the object not reached yet; the way it faces there, off by (half of it, share within 30 degrees): "
                  f"smooth {np.median(deg(s)):.0f} deg, {(deg(s) < 30).mean():.0%}; net {np.median(deg(m)):.0f} deg, {(deg(m) < 30).mean():.0%}", flush=True)


if __name__ == "__main__":
    main()

"""Step 2. Where each frame was taken from, by COLMAP 4, from the pictures alone; the lens stays as calibrated.

    python poses.py <work folder> [--colmap "docker run --rm --gpus device=0 -v {work}:/w -w /w IMAGE colmap"]

Where the walk falls apart, at a blank wall, more frames are taken from the film round the gap, and the largest piece
is carried on through them. Leaves colmap/model, COLMAP's model as text, in units of its own.
"""

import argparse
import json
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from common import Work, read_model
from frames import between, write_all

FIXED = ["--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_principal_point", "0", "--Mapper.ba_refine_extra_params", "0"]


class Colmap:
    def __init__(self, work, command):
        # a Windows path in the command keeps its backslashes
        self.command = [x.replace("{work}", str(work.dir.resolve())) for x in shlex.split(command)]
        self.work, self.log = work, open(work / "colmap" / "log.txt", "w", encoding="utf8")
        self.t0 = time.time()

    def __call__(self, what, *args):
        r = subprocess.run([*self.command, what, *map(str, args)], cwd=self.work.dir, stdout=self.log, stderr=subprocess.STDOUT)
        self.log.flush()
        if r.returncode:
            raise SystemExit(f"colmap {what} failed, see {self.work / 'colmap' / 'log.txt'}")
        print(f"{time.time() - self.t0:5.0f} s  {what}", flush=True)

    def features(self, *args):
        lens = ",".join(f"{x:.6f}" for x in (self.work.K[0, 0], self.work.K[1, 1], self.work.K[0, 2], self.work.K[1, 2], *[*self.work.dist, *[0.0] * 5][:5], 0, 0, 0))
        self("feature_extractor", "--database_path", "colmap/db.db", "--image_path", "images", "--ImageReader.mask_path", "masks", "--FeatureExtraction.use_gpu", 1,
             "--SiftExtraction.max_num_features", 8000, *(args or ("--ImageReader.single_camera", 1, "--ImageReader.camera_model", "FULL_OPENCV", "--ImageReader.camera_params", lens, "--SiftExtraction.peak_threshold", 0.004)))

    def match(self, pairs):
        (self.work / "colmap" / "pairs.txt").write_text("\n".join(f"{a}.jpg {b}.jpg" for a, b in pairs), newline="\n")
        self("matches_importer", "--database_path", "colmap/db.db", "--match_list_path", "colmap/pairs.txt", "--match_type", "pairs", "--FeatureMatching.use_gpu", 1)

    def text(self, model):
        (self.work / "colmap" / "model").mkdir(exist_ok=True)
        self("model_converter", "--input_path", model, "--output_path", "colmap/model", "--output_type", "TXT")
        return read_model(self.work / "colmap" / "model")[0]


def gaps(there):
    """The stretches of frames to thicken: round the two ends of each run that was left out."""
    out, i = [], 0
    while i < len(there):
        j = i
        while j < len(there) and not there[j]:
            j += 1
        if j > i:
            out += [(i - 6, i + 20), (j - 10, j + 5)]
        i = j + 1
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work", type=Path)
    p.add_argument("--colmap", default="colmap", help="how to start it; {work} is the work folder, where it has to run")
    a = p.parse_args()
    work = Work(a.work)
    shutil.rmtree(work / "colmap", ignore_errors=True)
    (work / "way.npz").unlink(missing_ok=True)
    (work / "colmap" / "sparse").mkdir(parents=True)
    colmap = Colmap(work, a.colmap)
    first = [n for n, *_ in json.loads((work / "picked.json").read_text()) if "_" not in n]
    # each frame with the fourteen after it; and every third with every third, for places come back to
    n = len(first)
    pairs = [(first[i], first[j]) for i in range(n) for j in range(i + 1, n) if j - i <= 14 or (i % 3 == 0 and j % 3 == 0)]
    print(f"{n} frames, {len(pairs)} pairs")
    colmap.features()
    colmap.match(pairs)
    colmap("mapper", "--database_path", "colmap/db.db", "--image_path", "images", "--output_path", "colmap/sparse", *FIXED, "--Mapper.multiple_models", 1, "--Mapper.min_num_matches", 20)
    pieces = {m.name: colmap.text(f"colmap/sparse/{m.name}") for m in sorted((work / "colmap" / "sparse").iterdir())}
    best = max(pieces, key=lambda m: len(pieces[m]))
    print("pieces of the walk:", ", ".join(f"{len(x)} frames" for x in pieces.values()))
    there = np.array([x in pieces[best] for x in first])
    if not there.all():
        new = between(np.load(work / "frames.npy"), [r[:2] for r in json.loads((work / "picked.json").read_text())], gaps(there))
        write_all(work, new)
        names, new = [r[0] for r in json.loads((work / "picked.json").read_text())], set(new.values())
        print(f"{len(new)} more frames round the gaps")
        (work / "colmap" / "new.txt").write_text("\n".join(f"{x}.jpg" for x in sorted(new)), newline="\n")
        colmap.features("--image_list_path", "colmap/new.txt", "--ImageReader.existing_camera_id", 1, "--SiftExtraction.peak_threshold", 0.003)
        colmap.match([(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, min(len(names), i + 41)) if names[i] in new or names[j] in new])
        (work / "colmap" / "joined").mkdir()
        colmap("mapper", "--database_path", "colmap/db.db", "--image_path", "images", "--input_path", f"colmap/sparse/{best}", "--output_path", "colmap/joined", *FIXED,
               "--Mapper.multiple_models", 0, "--Mapper.abs_pose_min_num_inliers", 18, "--Mapper.abs_pose_min_inlier_ratio", 0.15, "--Mapper.min_num_matches", 12)
        there = colmap.text("colmap/joined")
        print(f"{len(there)} of {len(names)} frames in one piece")
    elif list(pieces)[-1] != best:
        colmap.text(f"colmap/sparse/{best}")


if __name__ == "__main__":
    main()

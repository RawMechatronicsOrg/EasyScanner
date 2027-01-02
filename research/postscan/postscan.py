"""From a capture of a strobed scan to a cloud, a model, a passport of the scan. See README.md."""

import argparse
import sys
from pathlib import Path

import gaps
import passport
from capture import Capture
from stages import Job, make_cloud, make_mesh, make_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", nargs="+", help="several: scans that go on with each other, the board and the thing on it untouched in between")
    p.add_argument("--level", choices=("cloud", "model", "full"), default="model")
    p.add_argument("--fill", action="store_true", help="at the level model: stereo, but only where the laser did not reach. A pair of phones is filled so by itself")
    p.add_argument("--out", help="default: <capture>.post beside the last")
    p.add_argument("--poses", metavar="boardless.jsonl", help="the tracker's poses, for frames without the board (default: the live run's own, <capture>.engine/boardless.jsonl)")
    p.add_argument("--seconds", nargs=2, type=float, metavar=("FROM", "TO"), help="this part of the film instead of the scan's own start and stop")
    p.add_argument("--curve", metavar="camera_curve.json", help="the camera's curve from light to video as curve.py found it (default: the capture's own calibration/camera_curve.json, else what this film tells where its flashes differ, else a screen's)")
    p.add_argument("--by-exposure", action="store_true", help="colours by how well each pixel was lit, nothing by burnt ones, also where every flash was as long as the next; done by itself where they differ")
    p.add_argument("--again", action="store_true", help="every step anew, also those whose files are there")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cap = Capture(a.capture, a.seconds, told=a.poses)
    job = Job(a.out or f"{Path(a.capture[-1])}.post", a.again)
    poses, stripes, s, ground = make_cloud(cap, job)
    M = make_mesh(job, s, ground)
    gaps.make(job, M, poses, cap, ground.height)
    name = Path(a.capture[-1]).name
    kind, why = passport.write(job, passport.newest(job), name)  # now already: what follows needs Blender and a free graphics card
    if a.level != "cloud":
        M = make_model(cap, job, poses, stripes, s, ground, M, full=a.level == "full", fill=a.fill or len(cap.lens) > 1, curve=a.curve, weigh=a.by_exposure)
        kind, why = passport.write(job, M, name)
    print("", passport.WORDS[kind], *why, job.out / "passport.html", sep="\n")


if __name__ == "__main__":
    main()

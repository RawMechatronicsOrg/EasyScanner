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
    p.add_argument("capture")
    p.add_argument("--level", choices=("cloud", "model", "full"), default="model")
    p.add_argument("--out", help="default: <capture>.post beside it")
    p.add_argument("--seconds", nargs=2, type=float, metavar=("FROM", "TO"), help="this part of the film instead of the scan's own start and stop")
    p.add_argument("--again", action="store_true", help="every step anew, also those whose files are there")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cap = Capture(a.capture, a.seconds)
    job = Job(a.out or f"{Path(a.capture)}.post", a.again)
    poses, stripes, s, ground = make_cloud(cap, job)
    M = make_mesh(job, s, ground)
    gaps.make(job, M, poses, cap, ground.height)
    name = Path(a.capture).name
    kind, why = passport.write(job, M, name)  # now already: what follows needs Blender and a free graphics card
    if a.level != "cloud":
        M = make_model(cap, job, poses, stripes, s, ground, M, full=a.level == "full")
        kind, why = passport.write(job, M, name)
    print("", passport.WORDS[kind], *why, job.out / "passport.html", sep="\n")


if __name__ == "__main__":
    main()

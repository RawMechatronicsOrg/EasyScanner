"""What the tracker must be told once of a phone and its board, from one strobed film of the board from all sides:

  python phone.py CAPTURE --out FOLDER

FOLDER is the `--calibrations` of `easyscanner-host live`. It gets `live_intrinsics.json`, the lens as the engine reads it, and
`boardless.json`, for `--boardless`: the lens again, where each corner of the board really is (a print does not lie flat), how
the gyroscope and the accelerometer sit in the phone and how late they are. The film the camera is calibrated on will do, a
minute and more of it, the board alone. It may be turned by hand, but not all the time: the sensors are placed by the longest
stretch it lies still. The laser's plane is fitted with a lens: calibrate it anew after.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import sequence
from gyro import Gyro
from judge import board_turned
from reference import adjust, look


def calibrate(capture, corners=None, log=print):
    """(live_intrinsics.json, boardless.json) as dicts."""
    seq = sequence.load(capture)
    ref = adjust(look(seq, keep=corners), seq.board, seq.cam, log=log)
    if len(ref["t"]) < 600:
        raise SystemExit(f"{len(ref['t'])} frames show the board well: too few to find the lens by")
    gyro = Gyro(seq.gyro)
    turn = gyro.calibrate(ref["t"], ref["R"])
    if turn is None:
        raise SystemExit("the gyroscope: the camera turned too little to calibrate it by")
    # the longest stretch between two times the board was turned by hand
    t = ref["t"]
    moved = np.r_[t[0], board_turned(ref, gyro), t[-1]]
    k = int(np.diff(moved).argmax())
    still = (t >= moved[k] + (k > 0) * 0.5) & (t <= moved[k + 1] - (k + 2 < len(moved)) * 0.5)
    if np.ptp(t[still]) < 20:
        raise SystemExit("the board was turned by hand too often: it never lay still for 20 s")
    if not still.all():
        log(f"the board was turned by hand: the sensors by {t[still][0]:.0f} to {t[still][-1]:.0f} s of the film")
        turn = gyro.calibrate(t[still], ref["R"][still])
        if turn is None:
            raise SystemExit("the gyroscope: the camera turned too little to calibrate it by")
    log(f"gyroscope: {turn:.3f} deg, {1000 * gyro.offset:+.2f} ms late")
    c = ref["cam"]
    lens = dict(fx=c[0], fy=c[1], cx=c[2], cy=c[3], dist=list(c[4:9]), width=seq.cam.w, height=seq.cam.h)
    out = dict(
        schema="easyscanner.boardless.v1", film=seq.name, camera=lens,
        board=dict(squares_x=seq.board.squares_x, squares_y=seq.board.squares_y, square_mm=seq.board.square_mm, corners=[list(x) if s else None for x, s in zip(ref["X"], ref["seen"])]),
        gyroscope=dict(axes=gyro.R.tolist(), late_s=gyro.offset, bias=list(gyro.bias)), accelerometer=None,
    )
    if seq.acc is not None:
        from inertia import Accelerometer

        acc = Accelerometer(seq.acc)
        mm = acc.calibrate(gyro, t[still], ref["R"][still], ref["T"][still])
        if mm is None:
            raise SystemExit("the accelerometer: too few seconds of the board's poses to calibrate it by")
        log(f"accelerometer: {mm:.3f} mm, {1000 * acc.offset:+.2f} ms late, {acc.lever.round(1)} mm from the lens")
        out["accelerometer"] = dict(axes=acc.axes.tolist(), lever_mm=list(acc.lever), late_s=acc.offset)
    camera = json.loads((Path(capture) / "capture.json").read_text(encoding="utf8"))["camera"]
    intrinsics = lens | dict(calibrated=True, camera_id=camera["camera_id"], focus_diopters=camera["focus_diopters"], rms_px=float(np.median(ref["rms"])))
    return intrinsics, out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("capture")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--corners", type=Path, help="a file to keep the corners found in, so the next run need not look")
    a = p.parse_args()
    intrinsics, told = calibrate(a.capture, a.corners)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, o in (("live_intrinsics.json", intrinsics), ("boardless.json", told)):
        (a.out / name).write_text(json.dumps(o, indent=1, default=float) + "\n", encoding="utf8")
        print(a.out / name)


if __name__ == "__main__":
    main()

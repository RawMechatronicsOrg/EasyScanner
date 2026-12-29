# What fitting the lines is worth, on a real box

The PC can fit a scan's frames to each other by the laser's lines
([android/README.md](../../android/README.md#fitting-a-scans-frames-to-each-other)).
In simulation that takes the shape's error down to what the line's own noise
leaves. Here it is measured on a real scan, against calipers: passes that agree
are no proof, an error all frames share stays in and looks the same.

```
python research/lines/scan.py --true 60.02x40.05x25.10
```

About 10 minutes: the camera calibrated (or checked), the laser plane calibrated
on the bare board, a box scanned from its four sides. It needs the phone on adb,
the printed board lying flat, the laser, steady bright light, and a box with
sharp edges, 40 to 100 mm, matt and light, measured with calipers. `--keep`
leaves the new calibrations on the phone in place of its own.

| File | |
|---|---|
| `scan.py` | Guides the scan in beeps, then compares the clouds |
| `size.py` | A box's length, width and height in a cloud: `size.py scan.ply scan_adjusted.ply --true LxWxH` |
| `test_size.py` | `size.py` on boxes whose sizes are known |
| `strobed.py`, `strobed.html`, `shelf.py` | A scan in a dark room by flashes ([strobe/](../../strobe/README.md)), guided on this PC's screen, http://127.0.0.1:8770: [below](#the-guided-scan) |
| `test_strobed.py` | The guide without a phone, on frames made up there |
| `room.py` | A walk through a room, the laser's plane calibrated from 0.7 to 1.6 m. By itself it leaves a film for [splat/](../splat/README.md); the guide's third mode, the [Scan Tool](../../scantool/README.md), stands on it and builds the room meanwhile |
| `test_room.py` | The far plane on lines whose place is known |

A capture is kept of every run, of one broken off too: `easyscanner-host replay
<capture> --adjust end` runs it again, through another build of the engine or
the fit.

## The guided scan

```
python research/lines/strobed.py --phone http://PHONE:8080 --strobe http://BOARD --config engine.json --out DIR --open
```

The start screen says whether the phone, the flash controller and the calibration are there, and lists the scans in the folders
beside `DIR`: size, number of points, a picture, a name to be changed by a click. What it keeps of them is in `.guide` there.
It asks how the scan is to go:

- **Board-driven.** The board is turned with the object on it. While it turns, faster than twice what a scan allows, the scan waits.
  A few seconds after it, with the board in view, points are taken again; what lies around is learnt anew meanwhile.
- **World-anchored.** Nothing moves but the phone. A moved board is asked about: go on from there, or switch to board-driven.

Both are the same stream and the same tracker ([boardless/](../boardless/README.md)), which some fifteen seconds into a scan needs the
board no more; `--no-boardless` leaves it out. They differ in what the person is told and asked.

Then: the room dark until the flash outshines it, the scan, the gaps and where to stand to get them, and the model
([postscan/](../postscan/README.md)). "Scan more" scans the same thing, untouched, once more, and the model is made of all these scans.
The first time, or by "Calibrate again", the camera and the laser are calibrated before it. While the room is dark the page is dim too.
The numbers and the log on the screen are the engine's, the tracker's and the host's own. The voice is off; the loudspeaker in the page
or `--voice` switches it on.

`python research/lines/test_strobed.py` tests it without a phone. What only a phone can show, the flash, the picture and the engine, it does not.

## How to read it

| | Good | Bad |
|---|---|---|
| Length and width against the calipers | No further off than `scan.ply`'s by more than 0.1 mm, and nearer in most scans | Further off although the visits agree: an error is being hidden, look to the laser plane and the lens |
| Pieces kept back | Nearer to the fitted surface | No nearer: the lines, not the poses, are what limits the scan |
| Visits apart | At most half of what they were | Less than a fifth better |

The first row decides; three scans at least. The height is held by the board and
moves little. Where `scan_adjusted_laser.ply` is nearer to the calipers than
`scan_adjusted.ply`, the laser plane's calibration is off, by about what the
table says the plane moved.

No real scan has been measured yet (2026-12-25).

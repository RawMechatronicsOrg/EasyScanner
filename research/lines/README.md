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
| `strobed.py`, `strobed.html` | A scan in a dark room by flashes ([strobe/](../../strobe/README.md)), guided on this PC's screen, http://127.0.0.1:8770, and by voice: light, camera, laser plane, scan. Once the voice says so, some fifteen seconds into the scan, it needs the board no more ([boardless/](../boardless/README.md)); `--no-boardless` leaves that out. After it the screen shows what was missed and where to stand to get it; "Доснять" scans the same thing, untouched, once more, and the model is made of all these scans ([postscan/](../postscan/README.md)) |
| `room.py` | The same for a walk through a room, the laser's plane calibrated from 0.7 to 1.6 m; what comes of it is in [splat/](../splat/README.md) |
| `test_room.py` | The far plane on lines whose place is known |

A capture is kept of every run, of one broken off too: `easyscanner-host replay
<capture> --adjust end` runs it again, through another build of the engine or
the fit.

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

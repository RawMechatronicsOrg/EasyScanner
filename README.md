# Easy Scanner

![Status: under active development](https://img.shields.io/badge/status-under%20active%20development-orange)
[![android](https://github.com/RawMechatronicsOrg/EasyScanner/actions/workflows/android.yml/badge.svg?branch=main)](https://github.com/RawMechatronicsOrg/EasyScanner/actions/workflows/android.yml)
[![live-e2e](https://github.com/RawMechatronicsOrg/EasyScanner/actions/workflows/live-e2e.yml/badge.svg?branch=main)](https://github.com/RawMechatronicsOrg/EasyScanner/actions/workflows/live-e2e.yml)

> **Under active development.** Things change from one release to the next,
> and the newest parts have not all run on a real phone yet — see the
> status below and each [release's notes](https://github.com/RawMechatronicsOrg/EasyScanner/releases).

A hand-held laser line scanner built around an Android phone: the phone's
camera, a cheap line laser clamped next to it, and a printed ChArUco board as
the world anchor. The phone finds its own pose from the board, triangulates
the laser stripe against a calibrated laser plane and accumulates a coloured
point cloud in millimetres — all on the device, in real time. It can also take
posed full-resolution photos alongside the scan: the scan session
([docs/SCAN_SESSION.md](docs/SCAN_SESSION.md)) is meant for photogrammetry
tools that import it to make a textured mesh.

There are three ways to scan with it:

| | What for | What it takes |
|---|---|---|
| **The app alone** ([Quick start](#quick-start)) | A thing on the board | A phone, a laser, a printed board |
| **Guided from a PC** ([research/lines](research/lines/README.md)) | A thing on the board, in a dark room: flashes in step with the camera freeze the hand's shake, the scan goes on where the board is hidden, and a closed, coloured model comes out | The same, a PC, a flash controller ([strobe](strobe/README.md)) |
| **[Scan Tool](scantool/README.md)** (advanced) | A room, built up on the screen while you walk through it | All of that, one or more graphics cards and a depth model that you set up yourself |

The second and the third are research, in one workshop with one phone. The third
has walked through that workshop live: on 2 January 2027 a room of 3.5 x 2.6 m in
four minutes, about 0.6 % too small by two shelves of known size
([how it went](scantool/README.md#a-live-walk-held-against-two-shelves)).

The second takes [two phones on one mount](docs/TWO_PHONES.md) as well, lit by
the same flashes, the laser between them. **Tried on rendered films and with
made-up phones only.** By those it reaches more of a thing where the hand cannot go
round it, 65 % instead of 47 from one side; all round, two phones at 15 frames a
second are no better than one at 30.

This is **not a finished product**. It's a kit of working pieces — an Android
app and printable parts — so other people can build something similar without
re-deriving everything from scratch. Adapt it to whatever phone, laser and
profile you have on the shelf.

**Status**: the app scans on a real phone — camera calibration, laser-plane
calibration and a hand-held scan exported as PLY ([first scan](#first-scan-on-a-real-phone)).
On the emulator the engine's end-to-end tests put the camera within
0.07–1.3 mm at ~500 mm and the laser plane within 0.005°; the accuracy of
real scans by the app alone has not been measured yet. There are ready
[APKs](https://github.com/RawMechatronicsOrg/EasyScanner/releases), the
[assembly](cad/assembly/README.md) (STEP, FreeCAD, glTF) and printable
[ChArUco boards](#charuco-boards) from A4 to A0 with their generator.

Since v0.5 the app calibrates on every launch and then leads through a scan of its own;
only frames and points that can be trusted enter the cloud, and only points
that independent views agree on are exported; the gyroscope checks the board
pose; [ring markers](#ring-markers) carry the pose where the object hides
the board; and a PC can control the phone in [hosted mode](#hosted-mode).
The rules of what a scan may trust are shared with an iOS app
([docs/SHARED_CORE.md](docs/SHARED_CORE.md)). These parts are tested on the
host, the JVM and the emulator; v0.5 as a whole has not run on a phone yet.
v0.6 gives the hosted mode and the scan session formats of the app's own
([docs/HOSTED.md](docs/HOSTED.md), [docs/SCAN_SESSION.md](docs/SCAN_SESSION.md)),
also not yet run on a phone.
v0.7 makes the phone a sensor head that a PC can think for: a scan can keep
its raw capture ([docs/CAPTURE.md](docs/CAPTURE.md)), the phone can stream
its camera, motion sensors and photos live to a PC that runs the same engine
and sends the results and the cloud back ([docs/STREAM.md](docs/STREAM.md)),
and the scan screen can run its engine on that PC. The PC's side is
`easyscanner-host`, for Linux ([android/README.md](android/README.md#the-host-on-a-pc)).
The engine also uses each frame's exposure and rolling-shutter readout. This
is tested on the host, the JVM and between the app's code and the real host;
not yet on a phone.

## Required setup

![How a scan works: the phone looks down at the ChArUco board, the laser draws a line across the board and the object](docs/images/scan_schematic.jpg)

The laser must project a **line**, not a dot: a line laser module (a rod or
Powell lens in front of the diode) fans the beam into a flat sheet of light.
Where the sheet meets the object it draws a stripe; the camera sees the stripe
and the board at once, so every stripe pixel becomes a 3D point in the board's
frame. Keep the board in view while you sweep the line over the object.

| Side | From above | From below |
|---|---|---|
| ![Side view of the scanner](docs/images/assembly_side.jpg) | ![The scanner from above](docs/images/assembly_top.jpg) | ![The scanner from below](docs/images/assembly_under.jpg) |

The phone sits in the clamp with its cameras facing down; the clamp snaps
onto an aluminium U profile, and the ball-head mount at the profile's end
holds the laser. The assembly as 3D files: [`cad/assembly`](cad/assembly/README.md).

What you need:

- An Android phone, Android 10 (API 29) or newer, arm64.
- A line laser (red or green). The clamp is drawn for a Ø21.6 mm laser
  pointer; `laser_d` in [`cad/models/ball_mount.py`](cad/models/ball_mount.py)
  fits it to yours (the first build used a Ø12 mm module).
- A 16 × 13 × 1.5 mm aluminium U profile, about 120 mm — the scanner's frame.
- An M5 × 25 socket head cap screw and an M5 tap (for the ball).
- The printed parts from [`cad/`](cad/README.md) (PLA is fine).
- A ChArUco board printed flat on a stiff sheet — see [ChArUco boards](#charuco-boards).
- Optional: printed [ring markers](#ring-markers), for objects that hide the
  board.

## Quick start

1. **Print the parts**: `cad/export/` (ball-head laser mount: the snap-on
   block `ball_mount_clip.stl` or the flange clip `ball_mount_flange_clip.stl`)
   and `cad/phone-clamp/export/` (phone clamp). Print orientations and
   settings are in [cad/README.md](cad/README.md).
2. **Assemble**: clamp the phone and the laser mount onto the profile, put
   the laser into the ring, tilt the ball so the stripe crosses the camera's
   view, tighten the nut.
3. **Install the app**: download `easyscanner-<version>.apk` from
   [Releases](https://github.com/RawMechatronicsOrg/EasyScanner/releases) and
   open it on the phone (allow installing from this source), or
   `adb install easyscanner-<version>.apk`. To build it yourself
   ([android/README.md](android/README.md) → Toolchain):
   ```powershell
   cd android
   .\gradlew assembleDebug
   adb install app\build\outputs\apk\debug\app-debug.apk
   ```
4. **Print a board**, then follow the app. Every launch calibrates afresh,
   one step at a time; each step says what to do and moves on by itself
   when it is done:
   1. **Board**: pick the board you printed (its numbers are on the sheet)
      and point the phone at it.
   2. **Focus**: hold the phone at the scanning distance and lock the focus
      where autofocus settled (a calibration holds only at its focus).
   3. **Camera**: a calibration saved for this focus is checked in a few
      seconds while you tilt the phone around the board; without one, or
      when it no longer fits, move the phone slowly around the board at
      varied tilts until the calibration is saved.
   4. **Laser plane**: laser on, nothing on the board; sweep the stripe
      across the board, changing the phone's tilt and its distance between
      sweeps. It is fitted afresh on every launch, since the mount may have
      moved.

   Then the scan's setup (photos, the object's size, the laser colour) and
   the scan: put the object on the board, Start, sweep the laser over it
   and walk slowly around it, the board always in view; photos are taken on
   the way. Finish copies the whole scan to `Download/EasyScanner/<time>/` —
   `scan.ply` (binary PLY, mm, Z up, the object standing over the board),
   `laser.ply`, the photos with their poses and `session.json`, a scan
   session in the format of [docs/SCAN_SESSION.md](docs/SCAN_SESSION.md) —
   where a computer sees it over USB.

   Nothing is lost on the way: the scan's cloud is written into its session
   on every pause and whenever the app leaves the screen, the session carries
   on after it comes back, and a scan that never reached `Download` (the app
   was killed) is offered for copying on the next start. Settings → Expert
   mode brings back the four tool modes (View, Camera, Laser, Scan).

   The gallery button next to Settings lists the scans on the phone as
   cards: share the PLY, copy the scan to Download, delete it. A tap opens
   the cloud, coloured by height or in its own colours (drag to orbit, pinch
   to zoom, two fingers to pan, double tap to frame it again), and the
   scan's photos, full screen on a tap.

## First scan on a real phone

2026-10-19, from the phone's screen recording: calibrating the camera (64
views of the board), the laser plane (rms 0.35 mm), scanning a phone
and exporting the cloud — 254 219 points.

| Camera calibration | Laser plane | Scanning | Export |
|---|---|---|---|
| ![Camera calibration on the phone](docs/images/phone_camera_calibration.jpg) | ![Laser plane calibration, rms 0.35 mm](docs/images/phone_laser_plane.jpg) | ![Scanning: the laser stripe and the growing cloud](docs/images/phone_scanning.jpg) | ![Exported 254219 points](docs/images/phone_exported.jpg) |

![The exported cloud of that scan](docs/images/first_scan_cloud.jpg)

The recording predates the rename, so the screens still say HandScanner and
export in the old board frame.

## ChArUco boards

Ready-made boards in [`charuco/boards`](charuco/boards), vector PDF at true
scale. All use `DICT_5X5_100` (dictionary id 5) and marker ids from 0.

| Paper | Squares (X × Y) | Square | Marker | File |
|---|---|---|---|---|
| A4 | 4 × 6 | 45 mm | 33.3 mm | [charuco_A4_4x6_45mm.pdf](charuco/boards/charuco_A4_4x6_45mm.pdf) |
| A3 | 6 × 8 | 45 mm | 33.3 mm | [charuco_A3_6x8_45mm.pdf](charuco/boards/charuco_A3_6x8_45mm.pdf) |
| A2 | 8 × 10 | 45 mm | 33.3 mm | [charuco_A2_8x10_45mm.pdf](charuco/boards/charuco_A2_8x10_45mm.pdf) |
| A1 | 9 × 13 | 60 mm | 44.4 mm | [charuco_A1_9x13_60mm.pdf](charuco/boards/charuco_A1_9x13_60mm.pdf) |
| A0 | 10 × 14 | 80 mm | 59.2 mm | [charuco_A0_10x14_80mm.pdf](charuco/boards/charuco_A0_10x14_80mm.pdf) |

Pick the smallest board that the object leaves mostly visible; bigger squares
are read from further away. In the app's Settings → ChArUco board enter
Squares X, Squares Y, Square (mm) and Marker (mm) from the table (or from the
line printed on the sheet); the app's default is 8 × 8 of 45 mm.

Printing: print at 100 % ("Actual size"), never "Fit to page", and check the
100 mm scale bar with a ruler — the square size is what makes the scan
metric; if it printed slightly off, enter the measured square and marker sizes. Glue the sheet
flat onto something stiff (foam board, glass); a wavy sheet bends the frame.

The guided scan on a PC ([research/lines](research/lines/README.md)) can read the measured sizes off
the board itself. Measure as many squares together as the ruler takes, divide, and print a code to
stick on the board's white border:

```
python charuco/make_board.py --code 8x10:43.8:45 -o code.pdf
```

that is a board of 8 × 10 squares which measure 43.8 mm and were drawn as 45. Of several boards the
guide so knows which one lies there. The app alone does not read these codes yet: there the sizes are
entered in Settings.

Other sizes: [`charuco/make_board.py`](charuco/make_board.py) draws any board.

```powershell
pip install opencv-python numpy reportlab pymupdf
cd charuco
python make_board.py                                        # every preset above into boards/
python make_board.py --paper A3 --squares 7x9 --square 40 -o my_board.pdf
python make_board.py --check                                # rasterise the PDFs and detect every corner
```

`--marker` sets the marker size (default 0.74 of the square), `--dict` the
ArUco dictionary; a board needs at most as many markers as the dictionary has
(half its squares).

## Ring markers

Where a large object hides the board, the pose can come from ring markers
stuck on and around it: the app maps them while the board is in view and
takes the pose from them where it is not. Print
[`markers/sheets/rings_A4_0-14.pdf`](markers/sheets/rings_A4_0-14.pdf) at
100 %, cut the markers out, stick them flat (never over a corner of the
board's squares) and turn on Settings → Ring markers. How to place them and
where the scale comes from: [`markers/README.md`](markers/README.md),
[`docs/MARKER_POSE.md`](docs/MARKER_POSE.md).

## Hosted mode

A program on a PC, the *host*, can control the phone over Wi-Fi (Settings →
Hosted mode): it locks the camera, takes stills, films, reads the motion
sensors and pulls every file, while the app's own scan stands still. The
phone speaks the `easyscanner.hosted` protocol, version 1, specified in
[docs/HOSTED.md](docs/HOSTED.md); how to switch the mode on and what it
holds on the phone: [android/README.md](android/README.md#hosted-mode).
A phone attached with adb needs no hand on it at all: `android/tools/phone.py`
starts the app, switches the mode, changes the settings and presses the scan's
buttons from the PC, for one phone or several
([docs/REMOTE.md](docs/REMOTE.md)).

The heavy lifting can move to a PC as well. `easyscanner-host` runs the
phone's engine on Linux: it replays a raw capture, records one from a phone
in hosted mode, takes a phone's live stream and answers with the results and
the cloud (`live`), or waits for phones that bring their own scan to it
(`serve`, Settings → Advanced → Engine on the phone). How to build and run it:
[android/README.md](android/README.md#the-host-on-a-pc).

## Repository map

```
EasyScanner/
├── README.md        ← you are here
├── LICENSE          ← Apache-2.0 (default for source code)
├── android/         ← the Android app: Kotlin UI + Rust core (OpenCV ChArUco, laser, geometry); easyscanner-host, the engine on a PC
├── cad/             ← printable parts, CadQuery sources + STL
│   ├── LICENSE      ← CERN-OHL-S-2.0 (hardware)
│   ├── assembly/    ← the whole scanner: STEP, FreeCAD, glTF, render script
│   ├── phone-clamp/ ← the phone clamp, a remix of a third-party model
│   │   └── LICENSE  ← CC BY-NC-SA 4.0
│   └── two-phones/  ← a mount for two phones with the laser between them
│       └── phone-mount/LICENSE ← CC BY-NC-SA 4.0
├── charuco/         ← ChArUco board generator and ready PDFs (A4–A0)
├── markers/         ← ring markers: the sheet, the code table and what makes them
├── scantool/        ← Scan Tool: a room built up while you walk through it, on your own graphics cards
├── viewer/          ← the scan as it grows in a window beside the guided scan's page; what it reads is open to other programs
├── strobe/          ← an ESP32 that flashes LEDs and the laser in step with a phone's frames: circuit, firmware
└── docs/            ← ring-marker pose, the core shared with iOS, the hosted mode's protocol, the scan session, raw capture and live stream formats, the feed of a running scan; images/: renders used here
```

## License

| What                                                     | License                                       |
|----------------------------------------------------------|-----------------------------------------------|
| Source code (Android app, Rust core, scripts, configs, `charuco/`) | [Apache-2.0](LICENSE)               |
| Hardware designs in `cad/` (CadQuery models, `export_stl.py`, STL, the assembly) | [CERN-OHL-S-2.0](cad/LICENSE) |
| The phone clamp in `cad/phone-clamp/` and its parts in `cad/assembly/` | [CC BY-NC-SA 4.0](cad/phone-clamp/LICENSE) |
| `cad/two-phones/phone-mount/`, a remix of that clamp, and the assembly's files and renders in `cad/two-phones/assembly/` | [CC BY-NC-SA 4.0](cad/two-phones/phone-mount/LICENSE) |
| Renders in `docs/images/` (they show the phone clamp)    | [CC BY-NC-SA 4.0](cad/phone-clamp/LICENSE)    |

The phone clamp is [Tripod Mobile Phone Clamp V2](https://www.printables.com/model/25969-tripod-mobile-phone-clamp-v2)
by Stamos, remixed for the scanner; it keeps its original non-commercial
share-alike licence. Files outside `cad/` are covered by the root `LICENSE`
(Apache-2.0) unless the table says otherwise.

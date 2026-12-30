# The camera's pose from ring markers, with one camera

Easy Scanner takes the phone's pose from the ChArUco board. A large object
hides the board, and the scan stops there. With **ring markers** stuck on and
around the object the scan goes on: the app learns where they are while the
board is in view, and takes the pose from them where it is not.

The markers ([`markers/`](../markers/README.md)) and their detector
(`android/core/algo/src/ring.rs`) come from a two-phone scanner; why they are as they
are is in [`markers/DESIGN.md`](../markers/DESIGN.md). What is new here is one camera
instead of two: `android/core/algo/src/marker_map.rs`.

## Using it

1. Print `markers/sheets/rings_A4_0-14.pdf` at 100 %, cut the markers out and
   stick them flat: some on the table around the board, some on the object,
   at different heights. Each number once.
   **Never over a corner of the board's squares**: half a corner is found in
   the wrong place and spoils the board's pose (2 px rms in the test, every
   frame refused). Beside the board, or in the middle of a black square.
2. Settings → *Ring markers*. It is off by default: the search costs time in
   every frame.
3. Scan as usual, starting where the board is well in view, and go around
   slowly. The HUD counts `rings N seen, M mapped`; a mapped marker gets a
   green dot.
4. Where the object hides the board, the HUD says `pose from them, ±0.4 mm`
   and the scan continues. Five mapped markers must be in view, or two and
   at least four board corners. The scan gates must be on (they are by
   default): they choose the frames the markers are mapped from.

## Where the scale comes from

One camera cannot measure a length. A two-phone scanner gets it from the
distance between its phones; here it comes from the board. Every frame
whose board pose the scan gate accepts is a camera at a known place, and a
marker seen from several such places is where its rays meet. The map is
therefore in the board's frame, in millimetres, and a pose from it is a board
pose like any other: the cloud, the working volume and the photos do not know
the difference.

Only poses of the board alone teach the map. A pose from the map never does,
or the map would be confirming itself.

## The map

A marker has a place when it was seen from 6 views or more, the farthest
apart by 8° or more as seen from the marker, which agree within 1.5 px rms. A
view is kept only when it is from somewhere new (2° around the marker), so
standing still adds nothing. A number seen twice in one frame is not used.

A marker seen away from its place in five such frames in a row was moved: it
is forgotten and mapped again. (While the board is well in view, every third
frame is searched for markers.)

The map is forgotten with a new scan, another board, another camera
calibration, or the setting switched off. It is not saved between launches.

## The pose

Solved on everything in view at once, the mapped markers and the board
corners that are left, when the board alone does not give a pose the gate
would take (too few corners, a loose fit, or two tilts that fit alike).

Nothing has to be known beforehand: the solver starts from 24 directions
over the board and from the last pose. It returns the best solution and the
runner-up, because points in one plane have the same flip ambiguity as the
board. The gyroscope's prediction picks between two that fit alike, and the
margin still tells the gate that there were two.

With six or more in view, one that was moved is found and left out, when the
rest agree without it and do not agree without any other. With five, such a frame is refused
instead: five is the least that shows something is wrong (with four, the review
got a marker moved by 3 mm past the gate in 22 scans of 300).

### What the gate asks of it

The gate's other checks (fit, margin, gyroscope, speed, jump) are unchanged.
The corner count says nothing about five markers, so a marker pose answers
instead for `sigma_mm`: how far the pixel noise and the markers' own mapping
error are expected to put a point
where objects stand (around the middle of the board, up to 0.65 of the
volume's height; `Volume::probes`). Over 1.2 mm (`gate.max_sigma_mm`) the frame
is refused as `imprecise`. The places and the limit are the iOS app's, so the
two apps mean the same by it. `frames.jsonl` has it per frame, a photo has
`pose_sigma_mm`.

The camera calibration, the laser plane's calibration and the gyroscope's use
board poses only. The gyroscope's check does take a marker pose for its
reference, when the gate would take it too.

## Two cameras, later

`MarkerMap::locate` takes points in the board's frame and where they were seen.
A second camera rigidly mounted to the first adds its own sightings through
the stereo pose; the map, the solver's shape and the gate stay. It also gives
the map its scale without a board: the distance between the two cameras is a length.

## iOS

The iOS app uses the same code through `scan-algo`
([`SHARED_CORE.md`](SHARED_CORE.md)): Settings → *Ring markers*, in the laser
mode. There the markers are mapped only while measuring, not while the laser
is being calibrated, because the part may still be moved.

## What was measured, and what was not

Synthetic only:

- `marker_map.rs` tests: six markers at three heights, f = 1000 px, 0.2 px of
  noise, 72 views all around at 330 to 510 mm, no prior: the worst point of a
  270 × 360 × 150 mm volume is 0.8 mm off, `sigma_mm` up to 0.5 mm.
- The same, 100 scans of 3 s each through the scan gate (a test): with one
  marker moved by 3 or 6 mm, or a map made over only 25° of jittering board
  poses, no scan lets a frame through that is over 3 mm off. The price is
  frames: of the moved cases with five markers almost none pass, with six
  about 80 %; from the poor map a third, from a good one 90 %.
- The engine on rendered frames, with the board painted over:
  five markers in the board's plane, mapped over a 20° arc, then 60 frames
  without any board corner. The camera is within 0.73 mm of the truth at
  450 mm and the gate takes all 60 frames (a test,
  `ring_markers_carry_the_scan_where_the_board_is_hidden`).

**Not verified**: a real phone. In particular the detector's time per frame
(5 to 10 ms on a desktop for 1920 × 1440), how well markers map from real
board poses, which fit to 0.7–1.0 px rather than the synthetic 0.1, and the
step between a board pose and a marker pose at the edge of the board's view.
`sigma_mm` takes the markers' mapping errors for independent of each other; an
error all board poses share (a wrong camera calibration, a bent board) is in
the map and not in the number.

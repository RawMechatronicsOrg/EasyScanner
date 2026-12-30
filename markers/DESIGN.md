# Why the ring marker is as it is

The marker, its code table and the detector were made for a scanner with two
phones at a known distance apart, and are used here unchanged, for the pose
with one camera ([`docs/MARKER_POSE.md`](../docs/MARKER_POSE.md)). The
detector's steps are written out at the head of
[`ring.rs`](../android/core/algo/src/ring.rs); this is why, and what was
measured.

## Why a dot with a coded ring

A marker need not give a pose by itself, as an ArUco tag does with its four
corners. One well-located point is enough: it gets its place from several views
(two cameras, or one camera that moves while the board gives its pose), and a
few such points give the pose.

- **A dot is the best-located thing a camera can see.** Its centre comes from
  an ellipse fitted to its whole edge, to a few hundredths of a pixel. A
  marker's corner is located from two edges that meet, and blurs away first.
- **A code makes the matching trivial.** The number says which marker this is
  in the next frame or in the other camera; nothing is guessed from the
  distances between unnamed dots.
- **Black on white, found in the luma.** The laser's colour is no part of it,
  and a stripe across a marker spoils some edge points of an ellipse fit, not
  the marker.
- **Small.** 22 mm across, with the dot still 13 px wide and a ring segment
  7 px long at 600 mm (a focal length of about 1300 px).

All of it is concentric circles: the dot (radius 3 mm), white, the ring of `N`
segments (6 to 9 mm), white to 11 mm. The hairline at 11.5 mm is for cutting
and no part of the marker. Seen from the front the ring reads clockwise from
the marker's +x; a camera never sees it mirrored.

The ellipse's centre is not exactly the projected centre of the circle
(perspective shifts it towards the far side). For a 3 mm radius at 250 mm and a
tilt of 60° the shift is about 0.03 mm on the marker's face: left as it is, and
written here so that it is not found again.

## The code table

A ring has no start, so a code is a word of `N` bits up to rotation. The table,
[`codes.json`](codes.json), is made once by
[`make_codes.py`](make_codes.py) and committed; the sheet and the detector read
it and never make their own. The rule, so that the table can be checked
(`make_codes.py --check`):

1. Take every `N`-bit word in its smallest rotation (as a number, bit 0 the
   least significant).
2. Keep those whose rotations are at least **4 bits** from each other (the ring
   then says how the marker is turned as surely as which marker it is), whose
   **mirror image** (the word read backwards, as a marker printed mirrored
   reads) is at least **2 bits** from every rotation of the word, that are
   **balanced** (between `N/3` and `2N/3` ones: a ring nearly all white or all
   black is a blob, not a code) and that have **no run** of equal bits longer
   than `N/3` around the ring.
3. Go through them in increasing order and keep a word when every rotation of
   it is at least **4 bits** from every rotation of every word kept so far, and
   every rotation of its mirror image at least **2 bits**.
4. The identifier is the position in the kept list, from 0.

`N` is 14, which gives 15 markers. What the rule gives, by `N` and the distance
from mirror images:

| | mirror ≥ 4 | mirror ≥ 3 | mirror ≥ 2 | mirrors not checked |
|---|---|---|---|---|
| `N = 12` | 2 | 2 | 6 | 6 |
| `N = 14` | 5 | 7 | **15 (built)** | 18 |
| `N = 16` | 25 | 26 | 57 | 59 |

`N = 16` (57 markers) was tried first and refused: its 2.9 mm segments are read
less well (more views of small dots missed, at 60° above all), and a wide laser
stripe through a small marker made it read another number (four bits wrong, an
exact match). `N = 14` gave another number in no test.

**No bit is corrected.** A read is accepted when it is exactly one rotation of
one word, or, with one doubtful bit, when all the others match exactly one.
With one-bit correction, three segments whitened by a stripe were enough for
another number, the correction supplying the fourth. A distance of 3 instead of
4 lets two wrong bits land one bit from another word; rotations only 2 bits
apart give the right number turned wrong; and without the mirror rule a
mirrored sheet read as other markers.

What the distances then guarantee, as `make_codes.py --check` and the table's
test in `ring.rs` both prove by enumerating every number and rotation:

- With up to **3 wrong bits**, or up to **2 wrong and one doubtful** (read
  either way): the right number at the right rotation or nothing (721 980
  reads: 11 970 right, 710 010 nothing, 0 other). One doubtful bit alone is
  always read (5 880 of 5 880).
- A **mirrored** marker read exactly, with one wrong bit or with one doubtful
  bit is never a marker. With one wrong and one doubtful it can be (2 744 of
  82 320 such reads, 3.3 %), and with two wrong (19 894 of 554 190, 3.6 %);
  with three wrong, never (0 of 76 440). A mirrored marker is normally read
  cleanly and gives nothing, but it is not impossible that it reads as one.

The detector compiles `codes.json` itself in (`include_str!`): one file, no
generated copy to fall out of step, and cargo rebuilds when it changes.

## The sheet

[`make_sheet.py`](make_sheet.py) writes a vector PDF at true scale, like the
board's: each marker with its number outside the cutting circle, a 100 mm scale
bar and how to print. An A4 has 80 places (8 × 10 at a pitch of 25 mm, 2 mm
between two cutting circles, nothing closer than 6 mm to the paper's edge), so
the whole table is one sheet.

## What the detector's tests measure

The tests in `ring.rs`, on a marker rendered through a camera's homography
(f = 1500 px) into a 1920 × 1440 frame. All synthetic.

- **Centre**, against the centre of the dot's own image. Without noise, dots of
  8 to 60 px at tilts up to 60°: all found, at most 0.034 px off. With noise (4
  luma), blur (0.8 to 1.6 px) and light falling off 40 % across, dots of 10 px
  and more: median 0.022 px, worst 0.15 px; from 30 px on under 0.05 px. Of
  these 168 views 5 are missed, all of dots under 20 px at 60° under the
  heavier blurs. Of 24 views of dots of 8 px, 10 are missed.
- **Reading** (blur 0.8 px, noise 3, 12 views each, by the dot's diameter): all
  are read for 6 px up to 30°, 7 px at 45° and 55°, 8 px at 60°, 9 px at 65°,
  12 px at 70°; never another number, below these sizes neither. Every number
  at every rotation is read, the rotation within 0.4°.
- One or two segments printed the wrong colour: nothing. A mirrored frame:
  nothing.
- A saturated stripe across a marker (72 stripes 1 to 4 px wide): the right
  number 43 times, nothing 29, another never. A wide stripe (sigma 4 px)
  through the ring of dots of 8 to 10 px (540 views): the right number 4 times,
  nothing 536, another never.
- Nothing is found on a checker with ArUco-like blocks, on random blobs and
  dots, or on noise.

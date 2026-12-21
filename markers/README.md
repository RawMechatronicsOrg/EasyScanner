# Ring markers

A black dot with a coded ring around it, 22 mm across: what Easy Scanner can
take its pose from where the object hides the ChArUco board
([`docs/MARKER_POSE.md`](../docs/MARKER_POSE.md)).

| file | |
|---|---|
| `sheets/rings_A4_0-14.pdf` | the 15 markers, to print at 100 % |
| `codes.json` | the code table, compiled into the detector (`android/core/algo/src/ring.rs`) |

Both are copies from the repository of the two-phone scanner the markers were
designed for, which has the scripts that make and check them and the reasons
behind the code. Do not edit them here: a sticker sheet must mean the same to
every scanner that reads it.

- **Print** at 100 % ("Actual size") on matte paper, no toner saving, and
  check the 100 mm bar at the top of the page. Never mirrored.
- **Cut** along the light grey circle; the white ring outside the code must
  stay whole.
- **Stick** each flat, on a flat face or a gentle curve (radius over 50 mm),
  with nothing over it. Each number once.
- **Not over a corner of the board's squares**: beside the board, or in the
  middle of a black square.

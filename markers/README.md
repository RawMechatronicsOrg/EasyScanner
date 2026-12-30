# Ring markers

A black dot with a coded ring around it, 22 mm across: what Easy Scanner can
take its pose from where the object hides the ChArUco board
([`docs/MARKER_POSE.md`](../docs/MARKER_POSE.md)). Why the marker and its code
are as they are: [`DESIGN.md`](DESIGN.md).

| file | |
|---|---|
| `sheets/rings_A4_0-14.pdf` | the 15 markers, to print at 100 % |
| `codes.json` | the code table, compiled into the detector (`android/core/algo/src/ring.rs`); the identifier is the position in `words` |
| `make_codes.py` | makes the table by the rule and writes `codes.json`; `--check` writes nothing and fails if the file is not what the rule gives or one of its properties does not hold (needs numpy) |
| `make_sheet.py` | writes `sheets/rings_A4_<first>-<last>.pdf` from `codes.json` (needs reportlab) |

Do not change the table: stickers already printed would mean something else.

## Printing

- Print at **100 %** ("Actual size"), never "Fit to page", and check the 100 mm
  bar at the top of the page. The scan's scale comes from the board, not from
  the markers, but a sheet printed smaller has smaller markers, which are read
  from less far.
- **Matte** paper or matte sticker paper. Gloss and laminate give highlights,
  and a highlight on the dot moves its edge.
- Black must be black: no toner saving, no "draft".
- Never mirrored (some sticker or transfer modes flip the page): a mirrored
  marker is no marker.

## Cutting and sticking

- Cut along the light grey circle (23 mm) with scissors or a 22 to 25 mm hole
  punch. The white ring outside the code (2 mm) must stay whole.
- Stick each **flat**, on a flat face or a gentle curve (radius over 50 mm). On
  a tighter curve, an edge or a corner the dot is no longer an ellipse, and its
  centre is not where the scanner takes it to be.
- Nothing over it: no tape (tape is gloss), no overlap with another marker or
  with the object's edge.
- Each number **once** in a scene: the same number seen twice in a frame is not
  used.
- **Not over a corner of the board's squares**: beside the board, or in the
  middle of a black square.
- Some on the table around the board, some on the object, at different heights,
  not in a row. Where the object hides the board, the pose needs five mapped
  markers in view, or two and four board corners.

## How far and how steeply they are read

With a focal length of about 1300 px (in a picture 1920 px across) the dot is
13 px wide at 600 mm and 31 px at 250 mm. In the synthetic tests every view of
a dot of 6 px is read up to a tilt of 30°, of 7 px up to 55°, of 8 px at 60°.
A laser stripe across a marker hides it or leaves its number, never another.
Not yet measured on a real phone.

## Other sheets

```
python make_sheet.py                  # from id 0, every id that fits an A4: sheets/rings_A4_0-14.pdf
python make_sheet.py --ids 5-12       # another range: sheets/rings_A4_5-12.pdf
python make_sheet.py --ids 1-3 -o my.pdf
```

A PDF holds the time it was made, so writing the committed sheet again shows as
a change though the page is the same. A table of more markers is another `BITS`,
`MIN_DISTANCE` or `MIN_MIRROR_DISTANCE` in `make_codes.py`
([`DESIGN.md`](DESIGN.md) says what each costs), then `python make_codes.py`,
the sheet, and a new build of the app and the PC host, which compile the table
in.

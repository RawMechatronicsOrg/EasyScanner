# Two phones on one mount

The hardware for [two phones in one scan](../../docs/TWO_PHONES.md): two
phones upright on a square aluminium tube, each turned in by a hinge, the line
laser midway between their lenses, a pistol grip under the middle.

**State: drawn and calculated, not printed as it is here.** Every number below
is from the drawing or from an estimate; what only a print can show is
[listed](#not-known-before-it-is-printed).

![From the front](assembly/renders/front.jpg)

![The phone mount and its two locks, from behind](assembly/renders/mount.jpg)

| Path | What it is |
|---|---|
| `layout.py` | Where everything stands: the phones' sizes, the baseline, the angle. Prints what follows from them, draws `geometry.svg` |
| `models/handle.py` | The grip, its clamp over the tube with the laser's ball seat on top, two grip panels |
| `phone-mount/` | What holds a phone: a base on the tube and a body on a hinge. A remix of the phone clamp, **under its own licence** |
| `models/fasteners.py`, `models/bought.py` | Screws, tube, phones as stand-ins for the assembly, not for printing |
| `export_parts.py` → `export/`, `phone-mount/export/` | The printable parts in print orientation |
| `assembly/` | All of it together as glTF, the renders, and the script that makes them and a STEP file of 30 MB |
| `check.py` | Meshes closed, parts not in each other, nothing in front of the lenses |
| `stiffness.py` | How far a phone turns in its mount under load |

`PARAMS` and `build(params)` are as in the rest of [`cad/`](../README.md); the
phone clamp's other parts, the ball and its nut come from there.

## The geometry

![From above](geometry.svg)

| At | Both cameras see | Of the picture | The line, at most | Laser to camera | A pixel is, in depth |
|---|---|---|---|---|---|
| 300 mm | 292 mm across | 92 % | 394 mm | 16.7° | 0.99 mm |
| 350 mm | 357 mm | 97 % | 459 mm | 14.4° | 1.32 mm |
| 450 mm | 408 mm | 86 % | 591 mm | 11.3° | 2.13 mm |

For the A23's picture of 1440 × 1080, 67° along the phone and 52° across it.
"Of the picture" is the smaller of the two cameras' shares. A line is found to a
fraction of a pixel; the last column is there to compare by.

- **180 mm between the lenses.** Both lenses are off the middle of their phones
  to the same side, about 24 mm on the A23. With the phones placed evenly about
  the laser, 160 mm apart as in the older project, the lenses would stand 56
  and 104 mm from its plane, and one camera would see depth almost half as well
  as the other. So the phones stand unevenly and the lenses evenly. Less than
  180 does not fit: phone b's jaw comes to the handle.
- **12° in.** The share both see, %, at 300 / 350 / 450 mm: 39 / 48 / 59 with the
  phones straight, 83 / 92 / 95 at 10°, 92 / 97 / 86 at 12°, 91 / 83 / 73 at 15°.
- **The picture lies on its side.** The phones are upright, the sensor's long
  side is along the phone. So the distance between the cameras runs along the
  picture's *short* side and the laser's line along the long one. `layout.py`
  prints `b_in_a` as `pair.json` has it: about `[0, -174, 47]` mm.

## What a small movement costs

The two cameras and the laser are calibrated once and then taken for fixed. At
350 mm, by how much points are off in depth, mm (in all directions together):

| What moved | b's laser points | Points found in both pictures | The two lines of sight miss by |
|---|---|---|---|
| Phone b by 0.05° about the vertical | **1.24** (1.28) | **0.63** (0.67) | 0.05 px |
| … about the tube | 0.09 (0.31) | 0.05 (0.16) | 0.93 px |
| … about its line of sight | 0.33 (0.38) | 0.17 (0.19) | 0.24 px |
| Phone b by 0.1 mm along the tube | 0.38 (0.40) | 0.19 (0.21) | 0 |
| … forward | 0.10 (0.10) | 0.05 (0.05) | 0.08 px |
| … up | 0.00 (0.10) | 0.00 (0.05) | 0.31 px |
| The laser by 0.05° about the vertical | **1.26** (1.36), a's alike | 0 | 0 |

(`python layout.py`; the largest over 200 mm of the line. Phone a is b's mirror
image.) The worst turn is also the one that the pictures do not show: turned about
the vertical, b's points move in depth while its lines of sight still meet a's.

**So the mount has to hold each phone to 0.01° about the vertical**, which is
0.25 mm of depth and as well as the calibration knows it. That is 8 µm over the
48 mm between the pads. About the other two axes 0.03° will do, and 0.05 mm along
the tube.

### What holds, and what was weak

**The plastic is stiff enough.** The phone mount as 1 mm cubes of printed
plastic (2000 MPa), joined where screws press, the phone's 200 g on it
(`python stiffness.py`), thousandths of a degree:

| Load | About the vertical / the tube / the line of sight | With the upper lock arm alone | On the tube by the teeth alone |
|---|---|---|---|
| The phone's weight, down | 0.0 / 3.6 / 1.7 | 1.5 / 6.1 / 2.3 | 0.1 / 18.1 / 7.7 |
| The same, along the tube | 0.9 / 1.7 / 3.3 | 1.1 / 2.6 / 4.5 | **22.8** / 2.8 / 35.6 |
| The same, forward | 0.1 / 5.1 / 1.7 | 2.8 / 9.3 / 1.4 | 1.1 / 12.5 / 2.9 |
| A finger, 5 N, on the phone's upper end | 0.6 / 38.7 / 13.0 | **29.1** / 80.7 / 7.6 | 2.2 / 94.8 / 21.6 |

The first column is the mount as it is here, the other two are what two of the
mends below are worth.

The weight itself is in the calibration; what counts is how it goes from one row
to another when the scanner is held otherwise. The tube adds next to nothing: 3 N
where phone a's mount ends bend it by 2 thousandths of a degree and twist it by 2.

**Play is what moves a phone**, and there the older design was mended:

| Where | Before | Now |
|---|---|---|
| The base on the tube | The teeth caught the tube with 0.2 mm to spare, which over the base's 65 mm is up to 0.18° about the vertical; only the walls' friction held it | The teeth are 45° wedges on the tube's two far corners: the clamp screw pulls the plate onto the tube's face |
| The hinge's lock | One arm, on the upper side. The lower side hung on the hinge alone, so a push on the phone also turned it about the vertical | An arm and a screw on both sides |
| The phone in its clamp | It lay on the slide in the middle, a strip 25 mm wide, half of it the movable jaw's bar. The jaws' lips press it down 22 to 29 mm from the middle, outside that strip, so it can rock | On four pads of the body, 20 to 27 mm from the middle, under the lips |
| The hinge's block | 0.25 mm of air to each wall: the screw's force went into bending the walls | 0.15 mm |
| The hinge's nut | The sole ran into it when turned past 5° | Cleared |

**Tighten, then glue.** The hinge is for finding the angle once. With both locks
tight it holds: friction there is many times the phone's weight. But plastic under
a screw gives way over weeks, more so when it is warm. So, once the angle is set
and a first calibration is good:

- a drop of epoxy across each lock arm and its pad, and where the base meets the
  tube (it breaks off again);
- the same on the laser: the ball in its seat, and the laser in its ring. A laser
  that turns costs as much as a phone that turns, and it stands on one ball. The
  scan can follow the laser's plane by the line both cameras see, not a phone.
- The phones are not glued. **A phone that was taken out is a new calibration.**

What else moves a phone:

- **Hands.** Hold the grip only. A finger on a phone's upper end turns it by
  0.04° for as long as it presses. Start and stop from the PC.
- **Cables.** Tie each to the tube a hand's breadth from its plug, with slack. A
  pull of 2 N on a plug is as much as the phone's weight.
- **Heat.** A phone that films and streams is warm, PLA softens from 55 °C and
  creeps long before. Print the phone mounts from PETG, or ASA, if they get warm to
  the touch; keep the scanner out of a car in the sun.
- **The camera itself.** A lens with optical stabilisation floats. The app switches
  it off, or says `"ois": true` where it cannot: such a phone will not do here.

## The phones

The clamp takes 70 to 80 mm of width and up to 10 mm of thickness, without a case.
At 10 mm the lips just reach over the edge: it has to be rounded there by 1.5 mm.
The screen lies on the pads, the camera looks away from the tube.

Measure on each phone and set in `PHONES` in `layout.py`:

| | What | The A23 |
|---|---|---|
| `width`, `height`, `thick` | Without a case and without the camera's bump | 76.9, 165.4, 8.4: the maker's |
| `lens_x` | From the phone's middle line to the middle of the main camera's lens, positive to the left seen from the back | 24: **an estimate** |
| `lens_top` | From the upper edge down to it | 18: **an estimate** |
| `corner` | The radius of the lower corners, seen from the front | 10: **an estimate** |

Then `python layout.py` says where the bases go on the tube. The printed parts
stay the same; only `python check.py` should be run again.

Look also for **buttons**: the jaws hold the edges from 12 to 74 mm above the
phone's lower edge, and there must be none.

A phone whose lens is on the other side of the middle takes a negative `lens_x`.

## Parts

Printed, about 270 cm³:

| Part | How many | From |
|---|---|---|
| `handle`, `handle_clamp`, `panel_left`, `panel_right` | 1 each | `export/` |
| `phone_mount_base_L`, `phone_mount_body_L` (phone a), `…_R` (phone b) | 1 each | `phone-mount/export/` |
| `updated_phone_clamp_upper_no_plate`, `screw_bottom_print_orientation`, `screw_top_print_orientation`, `knurled_head_upright` | 2 each | [`../phone-clamp/export/`](../phone-clamp/README.md) |
| `ball_mount_ball`, `ball_mount_nut` | 1 each | [`../export/`](../README.md) |
| The laser's clamp: `laser_clamp_cross_12` for a 12 mm module, or `ball_mount_laser_clamp_cross` for a 21.6 mm pointer | 1 | `export/`, or `../export/` |

Another laser between 12 and 21.6 mm: `laser_d` in
[`laser_clamp_cross.py`](../models/laser_clamp_cross.py).

Bought:

| Part | How many | For |
|---|---|---|
| Aluminium square tube 25 × 25 × 1.5 mm, 300 mm long | 1 | At least 290 |
| Screw M5 × 16, DIN 912 | 6 | 2 on each hinge's locks, 2 on the handle's clamp |
| Screw M5 × 25, DIN 912 | 1 | The laser's clamp into the ball |
| Screw M5 × 35, DIN 912 | 2 | The bases round the tube |
| Screw M5 × 40, DIN 912 | 2 | The hinges |
| Nut M5, DIN 934 | 2 | On the M5 × 35 |
| Lock nut M5, DIN 985 | 2 | On the M5 × 40 |
| Washer M5, Ø10, DIN 125 | 4 | Under the lock screws' heads: the slots leave them little to press on |
| Heat-set insert M5 × 10, Ø7 outside | 6 | 4 in the bases, 2 in the handle |
| Epoxy, 10 g; cloth tape 0.2 mm thick | | The locks; the pads |

And an M5 tap for the ball, a 4 mm hex key, a soldering iron for the inserts.

## Printing

0.2 mm layers or finer, 0.4 mm nozzle, PLA; PETG for the phone mounts as said above.

| Part | On the bed | Support | Walls, infill |
|---|---|---|---|
| `handle` | On its side | Under the ledge of the lower pocket | 3, 20 % |
| `handle_clamp` | On its side, the channel open sideways | A little under the thread | 4, 40 % |
| Panels | Flat, checkering up | None | 3, 20 % |
| Bases | Upside down, on the walls' flat tops | None but the clamp nut's pocket, if it sags | **5, 50 %** |
| Bodies | As they lie, on the ends of the lock arms | Under the sole, the outriggers and the hinge's block | **5, 50 %** |
| The laser's clamp | Boss down | None | 5, 50 % |

The bases and bodies are what the calibration stands on: no thin settings there.
The teeth of the bases load the walls across the layers, so print them hot.

## Assembly

1. Melt the six inserts in, flush: two in the handle's top, one in each side of
   both bases. Tap the ball's hole M5, 8 mm deep.
2. Try the block of each body between the walls of its base. It should go in with a
   little force. File it if it does not; it must not rattle.
3. The jaw, the screw's two halves and the knurled head go into each body as into the
   Easy Scanner's phone clamp. Then the hinges: M5 × 40 from
   above, the lock nut in its pocket, tight enough that the body just turns by hand;
   and the two M5 × 16 with washers through each body's lock arms, loose.
4. Snap both bases onto the front of the tube, a (L) on the left seen from behind,
   b (R) on the right, all but the lower lock's screw heads up. M5 × 35 and its nut
   under the tube's back, loose.
5. The handle under the tube, its clamp over it, the keys in their pockets, two
   M5 × 16. The laser stands over the middle of the clamp: that is X = 0.
6. Set the bases by a ruler. For two A23, from the **side of the handle's clamp**,
   which is 14 mm from X = 0, to the near end of the base:
   **a 84.1 mm, b 37.1 mm.** For other phones, `python layout.py`.
   Tighten the M5 × 35 to about 0.5 N·m, two fingers on the short end of the key:
   the plate must lie on the tube without light between them.
7. Turn both bodies to 12 on the scale, level with the middle of the screw's head.
   Tighten both locks, then the hinge, to about 0.5 N·m.
8. One layer of tape on each of the four pads. The phones in, screen to the
   pads, lower edge 12 mm under the jaws; turn the knurled heads until nothing
   gives. The phone must lie on all four pads: press on each corner, none may tick.
9. The laser: ball into the seat, clamp on it with the M5 × 25, laser in the ring.
   Turn the line upright and its plane to the middle between the lenses: on a wall
   450 mm away it is as far from the point before each lens. Tighten the nut.
10. Cables tied to the tube. Then calibrate, scan, calibrate again and compare:
    [below](#not-known-before-it-is-printed). Glue when that holds.

## Where the LEDs go

Over the laser, midway between the lenses: a plate of up to 48 × 32 mm at
X −24…+24, Z 92…124 above the tube's axis, its front no further forward than
Y = 28. `check.py` keeps that room free. There it is

- as far from one lens as from the other, 90 mm, so neither gets the longer shadows;
- behind both lenses, so in neither picture and with no light straight into them;
- above the laser's fan.

Hold it by a strip of aluminium, 25 × 3 mm, that goes up behind the laser from the
tube between phone a and the handle, where 50 mm of tube are free. It is the LEDs'
heat sink too. **Not on a phone, a phone mount or the laser's clamp**: its cable
would pull on them. More LEDs than fit there: beside it over phone a and phone b
alike, above their upper edges (Z over 125), again behind the lenses.

## Not known before it is printed

- Whether the snap of the wedge teeth works on a real tube. Its corners are drawn
  rounded by 0.5 mm; a sharp one spreads the walls by 0.3 mm each. `seat` sets it.
- What the joints give under load: the estimate counts them as glued. And how a
  curved screen protector lies on the pads.
- How it creeps. The check for that is the calibration: twice with an hour of
  scanning between, once with the scanner turned over in between. `b_in_a` may
  differ by 0.01° and 0.05 mm.
- Whether the lens of a camera with optical stabilisation, switched off, stays
  where it is when the phone is tilted. The same calibration shows it.
- The A23's `lens_x`, `lens_top` and `corner`. They move the bases on the tube, not
  the parts.
- The balance. Phone a stands further out than b: about 0.15 N·m turn the grip to
  the left.

## Checks

`python export_parts.py`, then `python check.py`. 2026-12-30, CadQuery 2.7:

- all nine meshes closed, each in one piece;
- the 48 parts of the assembly, intersected in pairs by the CAD kernel: none in
  another by more than 0.5 mm³, at 0, 5, 12 and 15° and with phones of
  70 × 145 × 7 and 80 × 170 × 10 mm. Not counted: inserts in their holes, the laser
  clamp's screw in the ball's hole, the phone clamp's screw in the jaw's thread,
  which is not turned to match in the drawing;
- a 21.6 mm pointer 120 mm long fits in place of the module;
- nothing stands in what the cameras see, and the LEDs' room is free.

The phone clamp's base stands in the assembly as a clean drawing, up to about a
millimetre from the printed mesh in places. So the body as it is printed was
intersected once by itself with its base, the screws, the jaw and an A23, at 0, 12 and
15°: nothing.

## Where it comes from, and the licences

The grip, its clamp and the phone mount are from the Normal Scanner, this project's
earlier try at two phones. Not taken:

| | Why |
|---|---|
| Its assembly script | Written again: it took each part's place from the Easy Scanner's drawing; now `layout.py` says it |
| The assembly with the "up" axis along Y | A copy for one CAD program |
| STEP of the phone mounts' bodies | 38 MB each: they are cut from a mesh. As solids they are in the assembly |
| 160 mm between the phones | [Above](#the-geometry) |

| | |
|---|---|
| `layout.py`, `models/`, `export/`, `geometry.svg`, the scripts | [CERN-OHL-S-2.0](../LICENSE), as the rest of `cad/` |
| `phone-mount/` | [CC BY-NC-SA 4.0](phone-mount/LICENSE): cut from Tripod Mobile Phone Clamp V2 by Stamos |
| `assembly/two_phones.glb` and the renders | They show the phone mount: CC BY-NC-SA 4.0 for those parts |

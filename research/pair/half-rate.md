# Half the frame rate: what it does to the pose and to the scan

Measured on 2026-12-30, for [two phones](../../docs/TWO_PHONES.md), which film at 15 frames a second. No constant was changed for it.

Recorded one-phone films, a flash and the laser in every frame, with every second frame taken out (15 a second) or two of three
(10); the inertial samples whole. The same frames are judged at each rate.

**15 frames a second cost the tracker nothing up to 200 mm/s and 40 deg/s, the limits the scan takes points up to under a flash.**
The sensors carry the pose from one picture to the next: the expected pose puts the points 0.33 px from where they are found at 30
frames a second and 0.43 at 15 (95 %: 0.69 and 1.03; two slow films), and a point is looked for at least 3 px about.

| | |
|---|---|
| Error of the pose | the same |
| The way lost | at the same moments, to a tenth of a second |
| … and found again | later: 1.0 to 1.5 s instead of 0.5 to 0.9, at the one place where that could be compared |
| Points a second, each phone | half: two phones at 15 give what one gives at 30 |
| The fitted cloud | as good, a little less of the surface covered |
| The engine's own gate, where the scan goes without `--boardless` | accepts half as many frames: 34 % at 30, 16 % at 15, none at 10 |

So a pair at 15 frames a second is to be scanned with `--boardless`.

## The tracker, begun many times

8 s of the board, then up to 12 s without; the error is the worst of 27 points over the board. Two slow films (run3, run4) and two of a
quick hand (A, B). "No pose" is of all frames asked; "within 1.2 mm" of all frames that can be judged.

| Film, hidden | Frames/s | No pose, % | Error, median / 95 %, mm | Within 1.2 mm, % | Times lost a minute | Longest, s |
|---|---|---|---|---|---|---|
| run3, nothing, 9 starts | 30 | 0 | 0.25 / 0.50 | 100 | 0 | |
| | 15 | 0 | 0.25 / 0.51 | 100 | 0 | |
| | 10 | 0 | 0.25 / 0.51 | 100 | 0 | |
| run4, nothing, 14 starts | 30 | 0.30 | 0.37 / 1.26 | 94.6 | 0.36 | 0.5 |
| | 15 | 0.28 | 0.34 / 0.99 | 97.5 | 0.36 | 0.5 |
| | 10 | 0.28 | 0.34 / 0.86 | 99.6 | 0.36 | 0.5 |
| A, nothing, 9 starts | 30 | 1.22 | 0.47 / 1.65 | 85.8 | 1.67 | 0.9 |
| | 15 | 2.31 | 0.44 / 1.42 | 87.3 | 1.12 | 1.5 |
| B, nothing, 11 starts | 30 | 8.04 | 0.43 / 0.98 | 89.0 | 0.47 | 10.4 |
| | 15 | 8.04 | 0.42 / 1.06 | 89.2 | 0.47 | 10.4 |
| run3, the print | 30 | 0 | 0.45 / 1.36 | 92.6 | 0 | |
| | 15 | 0 | 0.48 / 1.42 | 91.7 | 0 | |
| | 10 | 0 | 0.46 / 1.38 | 92.1 | 0 | |
| run4, the print | 30 | 3.86 | 0.67 / 3.35 | 77.8 | 1.07 | 6.4 |
| | 15 | 3.98 | 0.66 / 2.83 | 72.5 | 1.08 | 6.4 |
| | 10 | 5.56 | 0.67 / 2.25 | 72.1 | 1.32 | 6.6 |

- B's 8 % are one start of eleven. It goes at over 1000 mm/s to where its eight seconds of map know nothing, and is lost there for good at
  both rates.
- With the print hidden 15 frames a second may be a little worse: 0.9 points on run3 (worse in 5 starts of 9, better in none), 5.2 on run4.
  On run4 that says little: the two halves of the film, each at 15, are 18 points apart from each other in the same start.

## By the hand's speed

Nothing hidden, all four films, 30 and 15 frames a second. The speed is the board's, over 0.2 s of the whole film.

| mm/s | Frames | No pose, % | Median / 95 %, mm | Within 1.2 mm, % |
|---|---|---|---|---|
| 0-25 | 6012 | 1.7, 1.7 | 0.26 / 0.85, 0.26 / 0.88 | 96.0, 96.6 |
| 25-50 | 4882 | 2.0, 2.0 | 0.41 / 1.38, 0.40 / 1.17 | 91.7, 93.5 |
| 50-75 | 1830 | 2.2, 2.2 | 0.40 / 1.45, 0.39 / 1.24 | 90.5, 92.1 |
| 75-100 | 864 | 1.5, 1.5 | 0.41 / 1.43, 0.38 / 1.19 | 92.2, 93.5 |
| 100-150 | 701 | 3.0, 2.9 | 0.41 / 1.63, 0.40 / 1.33 | 88.9, 90.9 |
| 150-200 | 222 | 3.6, 3.6 | 0.59 / 1.33, 0.58 / 1.18 | 89.6, 91.4 |
| over 200 | 435 | **6.0, 13.1** | 0.70 / 1.85, 0.67 / 1.55 | 72.0, 75.4 |

| deg/s | Frames | No pose, % | Median / 95 %, mm | Within 1.2 mm, % |
|---|---|---|---|---|
| 0-5 | 6866 | 1.0, 1.0 | 0.28 / 0.86, 0.28 / 0.86 | 96.7, 97.4 |
| 5-10 | 3609 | 2.5, 2.5 | 0.40 / 1.51, 0.39 / 1.24 | 91.1, 92.3 |
| 10-15 | 1859 | 2.1, 2.2 | 0.42 / 1.62, 0.41 / 1.32 | 88.2, 90.6 |
| 15-20 | 969 | 3.1, 3.5 | 0.46 / 1.53, 0.45 / 1.30 | 86.7, 89.7 |
| 20-30 | 719 | 3.6, 4.2 | 0.38 / 1.18, 0.37 / 1.10 | 91.9, 92.9 |
| 30-40 | 284 | 2.8, 2.5 | 0.39 / 1.03, 0.38 / 1.04 | 93.3, 94.7 |
| over 40 | 640 | **7.7, 10.9** | 0.62 / 1.79, 0.60 / 1.45 | 78.8, 82.0 |

Over 200 mm/s the difference is one jerk of film A (450 mm/s, 87 deg/s), seen by two starts. The way is lost there at both rates, in
the same tenth of a second, and found again after 0.9 and 0.5 s at 30, after 1.5, 1.5, 1.3 and 1.0 s at 15. One place is too few for a number.
It is what the code would give: a search after a loss grows with each lost *frame*, and each frame tries one more place.

## The whole host

`easyscanner-host replay --boardless`, the scan from beginning to end, nothing hidden.

| | run3, 30 / 15 / 10 | B, 30 / 15 / 10 |
|---|---|---|
| Frames of the scan | 2779 / 1389 / 926 | 3618 / 1796 / 1184 |
| Without a pose, % | 0 / 0 / 0 | 0 / 0 / 1.7 (twice, 1.9 s the longest) |
| Error by the map, median / 95 %, mm | 0.14 / 0.28, 0.13 / 0.26, 0.14 / 0.26 | 0.41 / 0.99, 0.39 / 0.96, 0.33 / 0.89 |
| Frames the gate accepts, % | 98.4 / 97.6 / 98.4 | 86.4 / 84.5 / 82.6 |
| … refused only for being just after another refused one | 0.7 / 1.4 / 1.1 | 2.0 / 3.8 / 4.9 |
| Points taken a second | | 2020 / 997 / 651 |
| Points confirmed after the fit | | 223 389 / 106 499 / 67 002 |
| Visits to one place apart, before and after the fit, mm | | 0.35 → 0.216, 0.36 → 0.215, 0.34 → 0.221 |
| Pieces held out, before and after, mm | | 0.29 → 0.37, 0.31 → 0.36, 0.35 → 0.38 |
| … with the laser's plane freed | | 0.31 / 0.30 / 0.30 |
| Point to the surface made of the whole film, median / 90 %, mm | | 0.153 / 0.48, 0.155 / 0.48, not measured |
| Of that surface, with a point within 1 / 2 mm, % | | 96.8 / 99.0, 93.4 / 98.0, not measured |

At 10 frames a second the way was lost twice on B, where 30 and 15 never lost it. So 15 is not far above where it begins to fail.

**The engine's own gate is another matter.** It predicts a frame's pose from the ones before and needs three of them within 250 ms
(`gate.rs`): at 15 frames a second those are all there are, at 10 there are two. And the hand's push between two frames counts four times
as much. On B it accepted 34.0, 16.0 and 0 % of the frames, and its own cloud had 68 743, 12 094 and no confirmed points. With
`--boardless` the host's gate takes its place as soon as the print's shape is known.

## What is counted in frames and means a time

None was changed. At 15 frames a second each lasts twice as long as it was meant to.

Felt in the measurements:

| Where (`android/core/`) | Now | At 15 a second | What it does |
|---|---|---|---|
| `algo/src/gate.rs:306` `PREDICT_WINDOW_NS`, with `:310` `PREDICT_SUPPORT` 3 | 250 ms | 500 ms | The engine's gate, above. The phone's code |
| `algo/src/gate.rs:161` `recover_frames`, asked in `host/src/boardless.rs:1135` | 5 | 3 | A setting (`gate.recover_frames`). Reckoned from the logs: B 84.5 → 85.9 % of the frames accepted, run3 97.6 → 98.1 |
| `track/src/tracker.rs:812` reach of the search, `REACH * (1 + lost)` | 1 a frame | 2 a frame | How soon the way is found again |
| `tracker.rs:805`, `:818` `lost > 6` | 6 | 3 | From when the turn is doubted, and other places are tried |
| `tracker.rs:821` `lost > 3` | 3 | 2 | From when a place found must have no rival |

By reading only, no effect seen:

| Where | Now | At 15 a second | What it does |
|---|---|---|---|
| `tracker.rs:192` `adrift` | 20 | 10 | How long the sensors are trusted alone |
| `tracker.rs:208` a room's `adrift`, `bridge` | 90, 90 | 45, 45 | The same in a room |
| `host/src/boardless.rs:114` `ANEW` | 10 | 5 | From when a new part is begun |
| `tracker.rs:65` `YOUNG_LOST`, `:86` `MUTE`, `:88` `FRESH`, `:90` `HELD` | 8, 10, 3, 15 | 4, 5, 2, 8 | The parts after a loss |
| `tracker.rs:81` `ASK` | 2, 6 | 1, 3 | How often the parts before are searched |
| `tracker.rs:1291` `missed > 25` | 25 | 13 | When a new point not found again is dropped |
| `tracker.rs:193`, `:194` `turn_deg`, `shift_mm`; `:604`, `:628` half of the old speed; `:1800` 0.8 | a frame's | 0.07, 12 or more; a quarter; 0.64 | Only without an accelerometer or a gyroscope |
| `boardless.rs:75` `DRIFT_FRAMES`, `:91` `IN_SIGHT`, `:98` `IDLE` | 15, 30, 90 | 8, 15, 45 | The board seen again, a new shape taken up, what is said |
| `boardless.rs:108` `MOVED_FRAMES`, `:124` `HOME_FRAMES` | 3, 10 | 2, 5 | A board turned by hand; a walk's way home |
| `boardless.rs:1096` | 30 | 15 | The share accepted that is shown |
| `boardless.rs:1151` `SPEED_S / 3` | 66.7 ms | 50 ms | Two frames at 15 are 66.6 ms apart: just too near to tell a speed, so one more is waited for |
| `host/src/adjust.rs:59` `NEIGHBOUR_NS`, `host/src/refine.rs:83` `TURN_NS` | 100 ms | 200 ms | One frame missing at 15 is a gap of 133 ms: the fit then ties the two neither by the gyroscope nor by the hand's motion. On B 13 of 1515 steps |
| `refine.rs:78`, `:79` `FIRST_FIT`, `NEXT_FIT` | 60, 15 | 30, 8 | The fits on the way, live only |
| `algo/src/gate.rs:146` `BLUR_CLOSES_AFTER`, `:387` `RATE_FRAMES` | 3, 30 | 2, 15 | The engine's gate |
| `engine/src/engine.rs:119` `MAX_INTERP_GAP_NS`, `:126` `MOTION_GAP_NS`, `:122` `STILL_PATIENCE_FRAMES` | 140 ms, 100 ms, 60 | 280 ms, 200 ms, 30 | Stills, the speed by the board. The phone's code |
| `host/src/strobe.rs:42` `EXPOSURE_NS` | 33 ms | 66 ms | The exposure, as long as the frame |

To be left as they are: what counts evidence and not time (`tracker.rs:327` five views of a point, `:1611` five findings,
`adjust.rs:66` `CELL_FRAMES`, `voxel.rs:132` `min_frames`, `strobe.rs:48` `WARM_FRAMES`, `:64` `MEASURE_FRAMES`), what counts kept
pictures (`tracker.rs:73`-`97` but for the ones above: a picture is kept by how far the camera went), and `adjust.rs:52` `FRAME_S`, which only
says what the gyroscope's error is told for.

**What is not known**

- **No film was made at 15 frames a second.** These are films of 30 with frames taken out: exposed for 33 ms, not 66, so with half the room's
  light, and compressed for 30.
- **A quick hand with the board really away.** The print was hidden on the slow films only.
- The changed constants were not tried.

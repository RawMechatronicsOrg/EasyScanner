# A room that gets better by itself, and knows what is in it

What was found out for the Scan Tool ([`scantool/`](../../scantool/README.md)) on 30 December 2026, about two questions:

1. Can small loops, that go on all through a walk, shake the data down so that the room gets better while one walks?
2. What are the things in the room: names, bounds, plain shapes, how likely they move, and does that help the first?

Several lines were tried side by side, all judged by one measure on data that was kept back, and the best were attacked by others who had no part in them. What held
is in the Scan Tool behind switches, off by default; with all of them off a room comes out as before.

## In short

| | Before | Now | Switch |
|---|---|---|---|
| Laser of whole places, 40 cm each, that was kept back, from the finished room, 90 % of the points | 62 mm | 43 mm (9 to 42 nearer) | `--steady` |
| Laser of whole visits, 20 s each, kept back | 73 mm | 47 mm (9 to 51 nearer) | |
| The first surface along the light is over 3 cm off, or there is none: places, visits | 30, 34 % | 28, 26 % | |
| From a frame's coming to its being in the room: median, 90 %, most | 0.46, 2.3, 6.0 s | 0.44, 0.54, 1.6 s | |
| Cameras from the reference while the walk goes on, 90 %, mean over the walk (12-27, 12-29) | 38, 21 mm | 24, 4 mm | `--firm`, part of `--steady` |
| What stands in the room | nothing | 66 to 67 % of the places named right, 71 to 74 with a second right name | `--names`, `label.py` |

How exact is the room, then? Within a centimetre of where the laser's line passed nine points in ten lie within 2 cm of what the laser itself measures; more than 4 cm from any line between a third and three quarters of
the points are over 3 cm off or missing. The ruler is the phone's own laser along the phone's own way: nothing here was held against a tape measure.

The Scan Tool's own number, the laser of every tenth picture, goes from 25.9 to 16.4 mm. That flatters: seven in ten of those points lie within 4 mm of a line that was used, so it is mostly the laser held against itself.

## How it was judged

Two recorded walks through the same workshop, 4 x 3 m, two days apart, four minutes each. On that of 12-27 the tracker drifts by 5 cm and slips at a blank wall; on that of 12-29 it
hardly drifts at all, so it shows whether something does harm. Each was given to the net once and written down (`record.py`), so that every idea was tried on the same depths
(`bench.py`, whose head says what each measure can see and what not):

- the laser's lines of every tenth picture (`tenth`), or of two seconds in every ten (`spells`), which nothing was told of, against the surface; in the end, by those who tried to refute it, of whole
  places and whole visits, which is the hard and the honest way;
- the laser against itself on another visit, which has no depth of the net in it;
- cameras solved apart from the Scan Tool, for both walks; on 12-29 the printed board, which had no part in it, agrees to 0.3 to 1.5 mm;
- `pierced`: light of the laser that would have had to come through a surface.

A gain is told with the range that chance gives in 95 of 100, by drawing ten-second pieces of the walk anew. Five other sets kept back move the 90 % by 0.4 mm (`tenth`) and 2.8 (`spells`).

Three measures were found wanting on the way. The share of surface that "stands twice", which the README of the Scan Tool counted (16 to 5 %), mostly counts thin things that stand before a wall
by right: a way 5 cm off changes it by a tenth. The distance to the nearest point has a floor of some 5 mm, for the points lie 15 mm apart. And the error at the held-back laser does not
show sheets that a slip leaves: for that slips were put in, and what stood at the wrong places was counted.

## Loops: what held

**Each pixel by its own doubt, the laser in the grid** (`worth.py`, `sums.py`). How far off a pixel's depth is can be told beforehand: by what the laser's points about it are still off, the range,
the distance to the next such point, the slant, an edge. Fitted on one walk, a predicted 10 mm is 10 to 13 on the other. The laser's own points go into the grid as well, five times as loud. 90 % of the held-back points,
mm, against the settled room of today:

| | 12-27 `spells` | 12-27 `tenth` | 12-29 `spells` | 12-29 `tenth` |
|---|---|---|---|---|
| Today | 30.1 | 26.0 | 30.8 | 24.0 |
| Pixels by their doubt | -3.4 (-7.1 to -1.4) | -4.0 (-5.8 to -2.5) | -4.2 (-6.8 to -1.9) | -3.7 (-5.6 to -2.4) |
| and the laser, loud | -9.5 (-16.6 to -5.3) | -13.6 (-18.5 to -10.2) | -12.8 (-20.8 to -5.5) | -13.4 (-19.2 to -8.7) |

The gain is there up to 4 cm from where a line passed. Further off, in places that were kept back whole, the median does not move, and there are more sheets that are not there: 5.7 % of the light against 3.7.

**Loud only where the place is known again** (`ties.py`). A loud laser at a wrong pose builds sheets that are not there, and the error at the held-back points does not show it. So a line is loud only
if the kept pictures on both sides of it share matches with another visit's. With slips of 5 cm and 3 degrees left in, 49 % of the wrong points had a surface when all lines were loud, 10 % by this rule, 8 % today
(12-29); on 12-27 57, 27 and 11 %: there it holds only by half. The laser's light also clears what stands before its points.
For false sheets away from the laser 14 rules were asked for what counts as surface; none cleared them without losing more that is there. Specks, heaps of fewer than 50 points, are taken out of the finished room.

**A little all the time, not all of it now and then** (`swap.py`, `steady.py`). The grid keeps whole-number sums, so a picture or a line can be taken out exactly and put in where it belongs now:
500 pictures and 1,600 lines moved about, no cube of 8 million differs from a room made afresh. A loop does so with twelve pictures a second, those furthest from where they should be first, and rests when the
live path falls behind. It never feeds the way or the depth, so it cannot confirm itself; it stops when nothing lies more than 4 mm wrong. A wrong mend of the way that is taken back leaves the room as it was. The price of forgetting nothing: a thing
that is carried away during the walk stays in the room, where today's room lets go of it.

**The tracker heard all through the solve** (`places.py`, `--firm`). Where nothing old was seen again the mended way was worse than the tracker's, 155 mm against 85 at 90 %: in its first round the solve listened to
sightings up to 30 px off, and at a blank wall wrong ones outshouted the tracker. And the whole way hung on the tracker's first map, even one that was lost at once: on 12-29 the room stood 20 mm off. Finished
rooms are no nearer to the laser by this.

**A way that strays is not believed** (`ties.py`, `--firm`). Two faults of the mended way were found by playing the builder again and again. A piece of 40 s that never comes back to a place was bent by up to 0.28 m, each time, by a few
matches found by chance between pictures 8 s apart: worse than today's 0.11 and the tracker's own 0.05. And once, in one play of 12-29, a way jumped by 0.3 m after a blank wall and was put right 40 s later; 219 further solves at such places
did not show it again, so its cause is not known. Now a part of a new way that is further from the tracker's motion than six times its doubt stays with the tracker, unless two places known again, sharing no picture, say otherwise. The
first fault is then 53 mm, today's solve 106. Of faults put in, four in five of 1 degree and 30 mm are caught and nearly all of twice that; half a degree and 15 mm passes. In 66 ways solved from pieces of both walks it held back two pictures, and none was worse for it.

**What the finished version did in the hands of those who tried to break it.** They played the builder itself at the camera's pace, with a net at work on the same card, one play of each kind and walk:

- No cube of the finished room differed from a room made afresh, in 23 plays: also with slips, on a card of 3 GB, and without a board.
- Two equal runs are not equal to the bit, for the pictures come at other moments: they lie 1.3 and 9.9 mm apart (50 and 90 %), two of today's 1.7 and 13.6.
- From film to room, 50 and 90 %: 0.44 and 0.56 s against 0.43 and 6.4 on one machine; on a slower one 0.8 to 1.5 and 2.7 to 5.1 against 9.1 and 14.9.
- A slip that is noticed later leaves nothing. With a slip in a piece that never comes back the new room is not surely better than today's.
- With 3 GB of a card the room was the same, where today's builder could not finish (52.8 mm); with 2 GB it was full again and again, and the room stayed whole.
- With all switches off each step gives the same to the bit, or as near as two runs of the version before. One thing is different by reading: a new room that cannot be judged is refused now.

Their verdict: fit to be the default for walks with a board, if it is said plainly that what is carried away stays. It is left off until it has been walked live.

**When each stops, and what it does with a wrong pose**

| Loop | Goes on | Stops | A wrong pose |
|---|---|---|---|
| The way (`--firm`) | when a place is known again | when nothing new is known | is not believed where it strays far from the tracker; a slip of 1.5 cm passes |
| Pictures and lines put where they belong (`--steady`) | all through the walk, 30 s after it at most | when nothing lies more than 4 mm wrong; waits while the live path is behind | is built in like a right one, and leaves nothing once the way is mended |
| How loud a line is | when pictures beside it are known again | with the way | stays quiet until another visit agrees; a slip nobody notices still leaves some twice the false sheets of today |

## Loops: what did not hold

| Tried | What came of it |
|---|---|
| Asking the net again where it is worst, with mended poses, more or other pictures, a finer size | No gain in twelve ways on 12-27, worse on 12-29. The spread of five askings does tell the error |
| A better net for single pictures (Depth Anything 3 METRIC-LARGE), beside the one in use | Single frames 6.0 to 3.7 mm, the room 0.0: hundreds of frames are averaged, and what one has wrong by itself goes. In place of the net in use it may be worth it, see below |
| Teaching the net by the walk's own laser | The same: frames 7.0 to 4.2 mm, room -0.3 (-3.6 to 2.0) |
| All frames' corrections solved together, with ties where they overlap | The ties add next to nothing: frames agree with each other, what is wrong is common to them |
| Holding the depth closer to the laser's points, picture by picture | Half to two thirds of the gain above, and none on top of it |
| Planes as a ruler for the depth | Never better than the grid, worse by 1 to 1.6 mm in three of six |
| Right angles between walls | The two walks disagree by 2.3 degrees about one of them: what is missing to 90 is our error. Not forced |
| Leaving movable things out when places are known again | No better on 12-29, worse on 12-27: within one walk nothing moves, and it is only fewer things to hold on to |
| Solving the way with the laser's lines of different visits | Better by itself, but with a laser that is not quite true it bends the way to take that up |
| The laser's plane put right by the walk itself | The laser of 12-27 is twisted by some 0.1 degrees, and the corner of the lens is off on both walks: two lines found it, a third confirmed it by pictures alone. But the correction took a third too much, and found a twist where there was none in up to half of the trials with a way that wanders. Better: calibrate the laser at 0.6 to 1.5 m over the whole line, and the lens with something in the corners |
| A map of flat blobs with sums in place of cubes | A map of 13 to 36 MB in place of 1 GB, corrections exact and quick; 13 % of the true surface lost, and no wall is one blob. Cubes only near surfaces would take 70 MB. What takes the memory are the pictures kept for mending the way |

## Things

What `label.py` does, and how well, is in the [Scan Tool's README](../../scantool/README.md#the-things-in-the-room); its files are in [THINGS.md](THINGS.md). The test set was made by hand before any net was run: 40 pictures by
a rule, 391 places, 34 names, 130 things. What the nets weigh was chosen on ten of them, all numbers are of the other thirty.

- **Nets.** On single pictures EoMT, LLMDet, SAM and SigLIP 2 together name 68 to 69 % right, any of them alone 43 to 53. A small language model that looks (Qwen3.5-2B) and Grounding DINO add nothing on top. The best open one by its
own tables, SAM 3, asks for a sign-in with personal data and was left out.
- **One thing is one**, for 65 % of the pairs on one walk and 85 on the other; in the end 57 and 62 % of the things have more than half of themselves under one number. Pieces are joined by the cubes they cover in the picture, not by lifted clouds: a depth is off as a whole. What does the most is to take the room's planes out of the pieces first: a net's outline of a frame-like
thing has the wall in it that is seen through.
- **How likely it moves.** Two days apart, 20 of 36 things of the kinds that are carried about stood elsewhere, of 17 large ones none. Comparing the two walks the program found 8 of 20 that were moved, with 2 false among 33 that stood.
- **Shapes.** Planes are good enough to use: those over 1 m2 lay 6 to 8 mm apart between the walks. Boxes are not yet: of 67 to 105 things a walk whose name says box or round 1 to 4 become one, the rest are refused, for a side nobody saw or a
neighbour's points among theirs. Of 15 looked at 9 stood right. The sizes were told too sure, 15 mm where a chair hid 100; they are told wider now (radiator 614 to 665 mm high, told to 15 to 89), and what has only one known size is refused.
- **What it is worth beside dull answers.** All "box": 13 to 15 %; the commonest name of its size and height: 26 to 30; this: 66 to 67. But things that stood in one of the ten pictures the weights were chosen on do better, 72 to 76 %, than
those that did not, 53 to 62: in another room expect the lower.
- **Back into the first question** it helped nowhere: not as planes for the depth, not as weights for knowing places again. It is good for order, and for comparing days.

## Built since, the same day

Three of what stood here as worth building next, each by a line of its own, then put together and attacked once more. All numbers and what speaks against each are in [`scantool/README.md`](../../scantool/README.md).

| | What came of it | Where |
|---|---|---|
| METRIC-LARGE in place of BASE | A third of the time. One RTX 2060 SUPER does the net and the room, and no mend is lost for want of memory. The finished room is as good, with a larger picture better where whole cells were held back; worse in one case far from any laser | [Which model](../../scantool/README.md#which-model) |
| Cubes only near surfaces | 0.15 to 0.31 GB of the card in place of 1.0, for a room that may be as large as a house; the same to the last bit in whatever order things come. The light that went through is told in cells of 3 cm, which costs less than a tenth of a per cent | [A larger room](../../scantool/README.md#a-larger-room) |
| The lens and the laser's plane by a film of the room | The lens 1.0 to 1.6 px from that of the other film in place of 2 to 9, the left end of the laser's line straight (the right end of one walk hardly mended), facing walls of the two walks 4 to 20 mm apart in place of 10 to 39 | [Calibrate for a room](../../scantool/README.md#calibrate-for-a-room) |

Two things came out by the way:

- **`--steady` had made the walls rougher**, 1.8 to 2.1 mm in place of 1.1 to 1.5, by the laser's loud points. No measure of ours had looked at that; somebody who looked at the pictures saw it. The finished room is eased now.
- **The print was 2.7 % too small.** The phone's accelerometer had said so on both walks (2.0 and 2.1 %), nobody believed it, and a ruler proved it right. Every length in this report is too long by as much; shares, and what is held against what, stay.

## Worth building next

1. **A slip that nobody notices**: the blank wall of 12-27 is 5 cm off still. No older picture and no other line saw it.
2. **The laser that moves on the phone.** On 12-27 it seems to have turned by a thousandth when the phone was picked up for the walk. No calibration before a walk can know of that; the walk itself could tell, once the first point is solved.
3. **Pieces of the way of some seconds kept as sums** in place of their pictures: what waits to be put better grows with the walk still. (The time of a solve was a reason too; since 31 December 2026 it takes a fifth, see `scantool/README.md`, "A larger room".)
4. **Cleaner outlines of things** where they touch, before anything else about boxes.

## What is owed

- A live walk with the phone: all of this was played from films. `--steady end` first, for it changes nothing while walking.
- A third walk, another room, and a tape measure: two walks of one workshop chose the numbers and judged them.

## The files here

| | |
|---|---|
| `record.py` | A recorded walk given to the net once and written down |
| `bench.py` | The one measure, and today's room as the number to beat |
| `THINGS.md` | The format of a room's things |

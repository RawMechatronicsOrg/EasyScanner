# The room's twin, measured

How right a model of a known room is about what the camera should see, asked in every frame of the tracker's loop, and whether that is any
good to the tracker. What it is and how to run it: [`../../android/twin`](../../android/twin/README.md).

| File | |
|---|---|
| `judge.py` | A recorded walk with a twin: the points it hides against those not found, the laser's line against its walls, when that tells of a slip and when falsely, the poses against a reference |
| `made_up.py` | The twin against a made-up room whose distances are known by a formula (`../pair/scene.py`, which came with the work on two phones) |
| `test_judge.py` | The judge on lines whose numbers are known |

**In short.** It fits into the loop: some 1.5 ms of a frame's 33. **What it is good for is the laser's line**: against a room that is known, the line tells within a
second that the map has slipped at a bare wall, by how much and to which side, where the tracker itself says it is sure to 2 mm. That needs a room known from before:
the room of the same walk so far does not know the wall at which it happens. Six large planes do it nearly as well as the whole room, and more quietly. Of the points it says little that helps: the tracker hardly looks for what is hidden.

## What it was tried on

Two walks through one workshop, two days apart, by flashes, begun at the board. On A (four minutes) the map slips by 91 mm before a bare wall and stays off until the board
is seen again 50 s later. On B (five minutes) it does not: 4 mm off at the median, 29 at most. The references are the two walks solved anew with all that is
known of them. The rooms: each walk's own, its depths put together along the reference's cameras, so that the tracker's errors are not in it; and the
**other day's**, laid on this one's by its shape (the board had been moved by 7 cm and 4 deg). That is the honest case: about half of what one walk saw the
other did not see, or it stood elsewhere by then.

## The slip

A frame's line falls on a wall (25 points and more whose surfaces look the same way, their middle nearer than 1.3 m, half of them within 20 mm of it). How far behind that wall in the room does
the laser have it, across it? The middle of what a wall said within one second is what is told; **over 30 mm it is a slip**. What is over 150 mm is none, but a thing
that the room does not have.

**How early.** On A the pose is off by 10 to 30 mm from 126 s on, wavering. At 131.2 s it is over 30 and runs away, 91 at 133.7 s. The other day's room tells at 132.1 s, when it is
68 mm off: 0.9 s after it passed 30 mm, half of which is the second that is waited for. The walk's own room tells at 131.9 s, and once, for 0.3 s at 126, too early. All that time and for the 50 s after it the tracker
told its poses, with 1 to 2.5 mm for their error. (From 127 to 134 s the reference has no pose of its own; there it is the way by the cameras of the splat made of this walk.)

**How much.** Across the wall that the line is on, by 20 s from 120 s on: truly 54, 54, 51 mm, told 53, 63, 51; by the other day's room truly 46, 52, 53, told 45, 55, 46.

**How often it cries wolf**, over all of both walks, where the pose is truly within 15 mm across that wall:

| | seconds with a wall | told, of the readings truly over 30 mm off | told, of those under 15 mm | times, and the longest |
|---|---|---|---|---|
| A, its own room | 72 % | 84 % | 0.4 % of 901 | 1, 0.3 s |
| A, the other day's | 54 % | 95 % | 1.2 % of 599 | 4, 0.3 s |
| B, its own room | 67 % | none was | 0 % of 1402 | 0 |
| B, the other day's | 57 % | none was | 11 % of 1203 | 4, 7.3 s |

(Every third frame; with the laser's own part taken off, as below. `judge.py` on the log of every frame, nothing taken off, with the other day's rooms: A 92 % and falsely 2.0 % of 2405, B falsely 13 % of 4059, the longest 9.6 s.) What B has false is a table that is not where it was, or not as empty: for two spells of 7 s the line is on it, 35 to 41 cm away. One surface cannot tell
a slip from a thing that was moved. At 20 mm the other day's room is wrong in 10 % (A) and 31 % (B), at 40 in 0.8 and 5 %, and the slip is told at 132.1 s still.

**Which way it can tell, and which not.** A wall tells how far the camera is off across it, and nothing along it. So one wall gives one of three directions; the floor or the ceiling gives the second,
a wall round the corner the third. Of the seconds of A (B), the line of that one second told

| directions | none | one | two | all three |
|---|---|---|---|---|
| of 1 s | 13 % (15) | 21 % (34) | 33 % (31) | 33 % (20) |
| of the last 5 s | 4 % (4) | 22 % (28) | 19 % (34) | 55 % (34) |

The slip on A is 55 mm across the bare wall, 67 up and 26 along it. In its first 8 s the wall says 44 of 49 across, something level 50 of 65 up; along it is not told (-1 of 18, by a strip of another wall). Of five spells after the slip, by either room, the wall
with the most points is right within 8 mm in nine, and once 21 off; a second or third with a few points may be wrong altogether. All that the line crossed in five seconds, asked for one shift, takes off half: of 89 mm 50 are left.
How the camera is turned was not asked.

**The room as it was so far** cannot do it. Put together as a live walk has it, by the tracker's own poses, 5 s behind, it had a surface on a third to a half of the rays when A slipped, and from the bare wall nothing: the map slips just
where nothing is known yet. After that it is built on along the slipped poses, and slips along: where the camera is truly 59 mm off it says 10. Of the readings over 30 mm off it tells 18 %, and of those under 15 falsely 15 % (A) and 6 % (B).
What a room of the same walk that is no longer built on after the slip would say, once the camera is back where it had been, was not tried.

**The laser's own error** is kept apart in three ways. It belongs to a place of the line, the same in every frame whatever is seen, as so much of 1/range: so it is found piece by piece (24 across the picture) as the middle over the
walk, from the one half of the walk for the other. On A it is 5 to 15 mm at 1 m, up to 29 at the left end and 36 at the right. Then the same without taking anything off: the slip is told at the same moment (131.9 and 132.1 s), of the readings over 30 mm
off 83 and 93 %, wolf is cried in 0 and 2.8 %. Then with the left 15 and 30 % of the picture left out: told within 0.2 s of that. And a slip is no slope along the line but the whole of it
at once: a wall that lies the same way, at the same places of the line, said 4 mm at 124 s and -50 at 133.

**A few planes do nearly as well as the whole room.** The research on rooms fits planes to a room's surface (`things.json`), 90 and 92 of them on these two walks. Of
those measured well enough to be taken only the large ones, floor, walls and ceiling, in the place of the mesh, laid on the other walk by their own room's shape:

| the other day's | seconds with a wall, A / B | A: told, of those over 30 mm off | A: falsely | B: falsely | the slip told at |
|---|---|---|---|---|---|
| the mesh, 450 000 to 605 000 triangles | 54 / 57 % | 95 % | 1.2 %, 4 times | 11 %, 4 times, up to 7 s | 132.0 s |
| planes over 1 m2, 6 (for A) and 7 (for B) | 43 / 25 % | 92 % | 3.0 %, twice, up to 1 s | 0.2 %, once | 132.1 s |
| planes over 0.5 m2, 13 and 13 | 51 / 51 % | 87 % | 0.5 %, twice | 0.1 %, once | 132.5 s |
| all planes, 78 and 68 | 55 / 57 % | 84 % | 4 %, 6 times | 0 | not looked at |

The table that cried wolf on B is not among the large ones: that is the gain. What they say is less exact, 16 mm from the truth at the median during the slip against 8 by the mesh, for a plane's direction is good to a
degree only and so is how one walk lies on the other; so with planes of another day the laser's own part must be taken off: without that of A's readings over 30 mm off 57 % are told, not 92.
They are hardly faster: the points in 0.29 ms at the median where the mesh takes 0.40 over the same 30 s, for each outline has some 150 corners; that is not where the time goes.

Whether planes of the **same walk, so far**, would do was only looked at for one wall, chosen because it is the one at which A slips. A plane goes on past the piece of it that was seen, and the line had been on this wall from 95 s on. Fitted to what the line
had shown of it before 121 s (1.9 by 0.5 m), by the tracker's own poses, and without an end, it tells the slip at 133.1 s, a second late, and 31 mm of 55: it is a degree askew. Fitted until 126 s, when the map wavers already, it tells a third of the
readings only. So it may be done live, with planes that are not learnt from a pose in doubt; that it is easy is not shown.

**To put the pose right by it** is not built. Done safely it would not move the pose: told of a slip by two surfaces that agree and are known to stand (walls, floor), the tracker would stop learning, look for the map as it was before the slip from where the walls put the camera,
and go on only when the picture finds it there and the walls fall silent; else it tells no pose. Where nothing slips the pose is better than any room (B: 1.3 mm across the wall, against 2 by its own room and 13 by the other day's), and must be left alone.

## It sees what is there

The made-up room, 29 boxes and cylinders, 299 040 rays from 300 places: none missed, 0.0001 mm off at the median, 0.08 at most.

The room that is built live from the tracker's own way will not do as its judge, finished or not: where the tracker was off, it is off with it. On B what its walls say goes with the pose's error by a correlation of -0.2, by the room along the reference's
cameras 0.4; on A 0.91 by its own such room and 0.84 by the other day's.

## What it costs

Walk B through the host itself, a room of 450 000 triangles, the PC otherwise quiet:

| | median | 95 of 100 |
|---|---|---|
| the tracker's frame without the twin | 10.6 ms | 34.4 |
| with it, watching | 11.9 ms | 39.6 |
| the points, some 900, asked twice: what is hidden before it is looked for, and once more from where the camera was found | 0.96 ms | 2.7 |
| the laser's line, 160 rays | 0.09 ms | 0.17 |

The poses are the same to the last bit with the twin watching and without it: all 7644 lines of the host's log on B, and on A 3834 frames of the tracker alone. A room is read and its tree built in 0.4 to 1.2 s, once.

## The points

A point was looked for and not found in 43 % (B) and 54 % (A) of all cases. By how far it is behind the first surface, B with the room that walk had built:

| behind, mm | -20 to 20 | 20 to 60 | 60 to 100 | 100 to 150 | 150 to 300 | 300 to 500 | over 500 |
|---|---|---|---|---|---|---|---|
| found, % | 72 | 51 | 47 | 32 | 13 | 5 | 1 |

Up to 100 mm behind a surface points are found like all those on edges and corners are: seen along a wall, a centimetre of the map or of the room is a hand's breadth of the
ray. So hidden is what is more than 120 mm and 6 % of the way behind.

| | hidden, of those looked for | of these not found | of all others | of all not found it explains |
|---|---|---|---|---|
| B, its own room | 3.8 % | 92 % | 41 % | 8 % |
| B, the other day's | 3.6 % | 80 % | 42 % | 7 % |
| A, its own room | 6.7 % | 78 % | 52 % | 10 % |
| A, the other day's | 6.9 % | 74 % | 52 % | 9 % |

It is worst on A, where after the slip points and room lie 80 mm apart. A third to a half of the points looked for are before the first surface the twin knows, by as much: thin things, cables, edges, which a room of 15 mm cubes does not have.

**Not looking for them (`--twin-helps`) brings nothing**, with the other day's room:

| | looked for | agreed | lost | off, median / 90 % |
|---|---|---|---|---|
| A, 130 s | 844 | 408 | 165 frames | 10.2 / 102.6 mm |
| the same, helped | 838 | 411 | 152 | 10.1 / 94.4 |
| B, 164 s | 745 | 552 | 151 | 2.8 / 9.2 |
| the same, helped | 740 | 551 | 151 | 3.0 / 9.3 |

The time is the same within what other work on the PC does to it. A point is looked for only from within 28 deg of a side it was seen from, and from there nothing stood before it. The other nine
tenths of what is not found is not hidden; what it is was not looked into.

## Later, only written down

- **Whole pictures, for a slow loop.** The rays answer what the tracker asks. A depth and a number for every pixel (which thing is
  what, what of the room is not seen yet, a mask of a known thing) is a picture, and that is the graphics card's work. The host runs in
  WSL, which has no Vulkan for an NVIDIA card, so it would be a process of FAF's on Windows: it is sent a pose and the lens over a port of
  this PC a few times a second and sends back two planes, distance and number, some frames late. FAF has neither output yet, and its
  cameras have an eye and a target, no roll and no lens; the lens can be taken off the points asked for instead.
- **Physics as a check of the things found.** A box that was fitted stands on something, or it is wrong. Put as bodies on the walls and the
  floor into FAF's solver and let go for a second, a box that falls, tips or is pushed out of a wall says that its size, its place or what
  bears it is not right. It says that something is wrong, not what.

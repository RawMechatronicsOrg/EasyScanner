# Scan Tool

Point the phone at a room and it gets built: you walk along the walls, and a coloured cloud of the room, true to size, grows
on the PC's screen a second or so behind your hand. The name is a nod to the Tool Gun of Garry's Mod; there is no other connection
to it.

It is the third way to scan with EasyScanner, and **the one for those who like to set things up themselves**:

| | What for | What it takes |
|---|---|---|
| The app alone | A thing on the board | A phone, a laser, a printed board |
| The PC's guided scan ([research/lines](../research/lines/README.md)) | A thing on the board, finer and in the dark | The same, a PC, the flash controller ([strobe/](../strobe/README.md)) |
| **Scan Tool** | A room, to a centimetre or two | All of that, a graphics card or several, and a depth model you install |

Nothing to lay out, or outdoors at night? It goes [without a board](#without-a-board) too, for reference and not for measuring.

The program ships neither the model nor anything that runs on your graphics cards. This page is the instruction.

> **The room flashes 30 times a second for minutes. Do not use it near anyone who may have photosensitive epilepsy**, and warn
> whoever is there. The laser goes round the room at the height of eyes: know its class, do not look into it, mind mirrors.

## What you need

- What the PC's guided scan needs, working: the phone with the app, the line laser, the flash controller, a printed ChArUco board
  (for a walk without one too: the camera and the laser are calibrated on it, once), and `easyscanner-host` built in WSL ([android/README.md](../android/README.md#the-host-on-a-pc)). Scan a small thing with
  `research/lines/strobed.py` first. If that does not work, this will not.
- An NVIDIA card in this PC with 8 GB, free: 1.3 for the model, the rest for the room. One RTX 2060 SUPER does it all by itself. More cards, here or
  in other machines on the network, take the model off it and need 1.5 GB each. RTX 2060 SUPER and RTX 5060 Ti have been tried.
- Python 3.10 or newer with PyTorch for your CUDA, and `numpy`, `scipy`, `opencv-python`, `pyyaml`. Every command below is for
  this Python.
- A processor that is not busy with something else. The tracker needs its 30 frames a second: on a PC at full load it got six
  to fifteen, and lost its way.

## Set it up

**1. The model.** [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), METRIC-LARGE; its code and these weights are
Apache 2.0 (that of others among its models is not: read their licence before you take one). Into any folder, here `D:\models\da3`:

```
git clone --depth 1 https://github.com/ByteDance-Seed/Depth-Anything-3 D:/models/da3/code
python -m pip install --no-deps --target D:/models/da3/deps einops addict omegaconf==2.3.0 antlr4-python3-runtime==4.9.3
curl.exe -L --create-dirs -o D:/models/da3/DA3METRIC-LARGE/config.json https://huggingface.co/depth-anything/DA3METRIC-LARGE/resolve/main/config.json
curl.exe -L -o D:/models/da3/DA3METRIC-LARGE/model.safetensors https://huggingface.co/depth-anything/DA3METRIC-LARGE/resolve/main/model.safetensors
```

1.34 GB. (`curl.exe` is `curl` anywhere but in PowerShell.) Nothing else of its requirements is needed, and your PyTorch stays as
it is. DA3-BASE, 540 MB, from the same place works too, and did until December 2026: [which of the two](#which-model).

**2. The cards.** Copy [`farm.example.json`](farm.example.json) to a `farm.json` of your own and leave in it what you have. Each
entry is one card: a name, and the command that starts its worker. `python` is the Python that runs the Scan Tool, `{here}` this
folder, `--model` the folder of the model in the one before it; without it it is `DA3-BASE`. Cards with one model and cards with the other may work side by side. A card that has nothing else to do
may be given `--side 672`: [a larger picture](#which-model).

For a card in another machine, put `worker.py`, `net.py`, `wire.py` and the model's folder there, the latter as `home`:

```
ssh USER@HOST mkdir -p easyscanner-depth
scp scantool/worker.py scantool/net.py scantool/wire.py USER@HOST:easyscanner-depth/
scp -r D:/models/da3 USER@HOST:easyscanner-depth/home
```

Copy the three files again when they have changed here. It needs PyTorch, numpy, OpenCV and PyYAML there, or a container that has them, and a login by key (`ssh -o BatchMode=yes
USER@HOST true` must pass without a question). No port is opened and nothing runs between walks: the pictures go through ssh, and
the worker ends with it (where the network broke off, once that machine notices). The `ServerAlive` options tell a machine that went off the network from one that thinks. `--most-gb`
keeps a worker from taking more of a card that others use too; while that card is full, its work goes to the rest. `--device
cuda:1` is the second card.

**3. See that they work.** The guide does it on its set-up screen (below), with the same Python from a console:

```
python scantool/scantool.py check --farm farm.json
```

It wakes every card, gives each the work of a walk and says how fast it is, or why it does not work:

```
This PC: RTX 2060 SUPER, 90 ms for three pictures, 33 a second
together 33 pictures a second; the guide asks for no more than two thirds of it, 22
```

One card is enough. The rest of its time is for the room. As the film has 30 pictures a second, 22 come to every other one, 15. With several cards all share the work.

## Walk

```
python research/lines/strobed.py --phone http://PHONE:8080 --strobe http://BOARD --config engine.json --farm farm.json --gpy PYTHON --host /home/YOU/EasyScanner/android/core/target/release/easyscanner-host --out D:/scans/now --open
```

This is the guide of all three ways to scan, http://127.0.0.1:8770: pick "Scan tool" on its start screen. (`scantool/scantool.py` with
the same options begins with it picked.) `--gpy` is the Python with PyTorch, `--host` where `cargo` left the host in WSL. Keep `--out`
outside this repository: it is a film of your home. Without `--farm` the list of the cards is looked for beside `--out`.

The start screen says what is there and what is not; "Set up" beside the graphics cards leads to this instruction in short and to the
check. The first time, "Calibrate and scan" sets the focus, the flash, the camera and the laser's plane on the board; a room has
calibrations of its own, in `room/` of the guide's folder, for its focus is another. (Better ones come [from a walk](#calibrate-for-a-room).) Then

1. it wakes the cards;
2. you move the phone over the board for some fifteen seconds: the board gives the room its size, and the tracker learns what stands
   around. After that the board may leave the picture. Leave it where it lies: when it is seen again, what the map has drifted
   since is taken out, and who is lost is found there. One that was carried away is not believed any more.
   It may hang on a wall too: the phone feels which way is down, and the room is put upright and reaches from that wall 6 m into the room and 4.5 m to either side.
   From a board that lies it reaches 4 m to each side and 2.4 m up. What is further out is left out, and that is said (`build.py --low --high`, or [`--steady`](#a-larger-room)).
   A board that leans on a stand in the middle of a room counts as one on a wall: what lies over 60 cm behind it is left out;
3. you walk, slowly and sideways, half a metre to two and a half from the walls, and come back to places from another side. The room
   grows on the screen. When it says that you are lost, go back to where you have been. Away from the screen, switch the voice on;
4. a hand over the camera for two seconds ends it; else it ends after four minutes. Then the room is straightened: all of it is put
   together once more, by every place you came back to and all that the laser saw. That takes about half a minute.

The folder it names, `room-…` in `--out`, has `room.ply`: points 5 mm apart in their own colours, in metres, z up from the board; and
`room.json`: how it went. The room is in the start screen's list from then on. The film is kept as every capture is, so the same
walk can be built again, with other settings or without the phone:

```
python scantool/scantool.py try CAPTURE --calibrations DIR --farm farm.json --gpy PYTHON --host … --out D:/scans/now
```

`DIR` holds the `live_intrinsics.json`, `laser_plane.json` and `boardless.json` of that walk.

**The room on the phone's own screen.** While you walk, the phone's hosted screen has a button, "Show what is scanned over the picture". Where [`viewer/`](../viewer/README.md) is built the real room on the screen turns into its 3D model as
you walk; without it, or by another button there, what the room does not have yet lies under an orange wash. So you see where to go without looking at the PC ([docs/HOSTED.md](../docs/HOSTED.md#the-room-over-the-picture)). Without that button the same page shows the room as a small map, green what was seen well, grey what was
seen little, an amber arrow where you are. `onphone.py` thins the room for both, whether the phone shows it or not: some 0.4 ms of one processor for each piece that has changed, and 70 ms once a second for the map of a large room. Nobody has walked with it yet.

**The room in a window of its own.** Where [`viewer/`](../viewer/README.md) is built the page has a button, "Window": the room as it grows, drawn as a surface by the author's game engine, with the phone in it, the laser's line,
size, surface and delay in numbers, and a colour for what was seen little and is worth another visit. `--window` opens it by itself. Other programs may read what it reads, at the same time: [docs/LIVE_FEED.md](../docs/LIVE_FEED.md).

Dark and shiny things, glass and mirrors come out badly or not at all. Turn monitors off: they outshine the flash.

## Calibrate for a room

"Calibrate and scan" goes by the board alone. That hardly reaches the corners of the picture, and it is near. A room fills the corners, and is a metre away: in the two walks
measured below the laser was 2 to 3 % out at the left end of its line, and what lay in the last fifth of the picture before its corners was 3 to 40 px from where the lens had it.
`calibrate.py` does it anew from a film of the room itself: where everything stands, by what the pictures have in common; with it the lens, all nine numbers; the metre from the board
among it; then the laser's plane, by where the line lay on the board and on other flat things, near and far.

**The film.** Do "Calibrate and scan" once, as ever; it is what this begins with. Then take a walk of two and a half to four minutes for it, with the board, where shelves, boxes, books or posters stand:

| | What to do | How long |
|---|---|---|
| 1 | The board lies flat. Hold the phone 30 to 50 cm above it and bring the board, or whatever lies around it, into each of the four corners of the picture, tilted a little each time | 30 s |
| 2 | Go back until the board is a metre away, and turn round it, tilting the phone | 20 s |
| 3 | Slowly sideways along the shelves, the line on flat things with a pattern on them: some half a metre away, most of them a metre to a metre and a half. Turn the phone so that also the ends of the line lie on such things | 60 s and more |
| 4 | Come back to the board every half minute, for some seconds | |

No blank walls: before one nobody can tell where the camera was, and what comes after it is of no use until something known is in view again. Nothing may be moved, and **the laser must sit
firmly**: if it moves by as much as a tenth of a degree afterwards, all this is in vain.

Under the finished room there is a button, **"Calibrate by this walk"**. By hand:

```
python scantool/calibrate.py CAPTURE --calibrations D:/scans/calibrations/room --out D:/scans/calibrations/room
```

`CAPTURE` is the walk's folder, the one with `walk.json` in it. It needs OpenCV 4.8 or newer and SciPy, and no card. On six cores a film of five minutes takes five, one of two and a half three. The rooms after it have the new files; the room of that walk
itself can be built again with them by `scantool.py try`. What lay in `--out` before is kept there in `before-DATE`.

**It says how good it is**, by what had no say in it: every other ten seconds of the film alone, against the rest; the line on flat things, which must be straight. `calibration.json` has these numbers. And where the
film does not tell enough it says what is missing, and writes nothing:

```
Not good enough, and nothing was changed. What is missing:
- Too little came into the upper right corner of the picture as it is filmed (8 pictures, 10 are needed): bring the board there, near, or anything with a pattern.
- The line lay on something flat with a pattern in 7 pictures only, 10 are needed, that was further away than 1 m: lead it over things a metre to a metre and a half away.
```

How much is enough was set by judgement after these two films had been seen, and no third has tried it. The two halves of a film may have the lens 3 px apart at the rim: it was 1.5 at first, and that refused the first walk's, which has 2.2. An end of the line that stays bent on flat things by more than 1.5 px
is said, but is no reason to refuse.

**What came of it**, on the two workshop walks, two days apart, the laser a centimetre elsewhere on the phone. The first was calibrated by its first 126 s (72 of them over the desk), the second by its first 150 s, each by
itself: nothing of the one had a say in the other's. "Before" is the lens and the plane those walks were built with. The line's left end was measured with calibrations by the whole of each film. The ranges are judged by what came later in the same walk, the walls and the rooms by the whole of it.

| | | Before | `calibrate.py` |
|---|---|---|---|
| The lens at four fifths of the way to the picture's corners, against the calibration by the other walk | both | 2 to 9 px | 1.0 to 1.6 px |
| The line's left end on flat walls, off straight | first walk | 3.8 px | 0.8 px |
| | second | 1.7 px | 0.3 px |
| The line's right end | first walk | 0.1 px | 0.1 px |
| | second | 2.1 px | **1.9 px**: hardly mended, by 11 pictures; the program says so |
| Ranges at the outer parts of the line against the depth that later pictures alone give, median | first | 0.77 % | 0.56 %, change -0.20 [-0.30, -0.06] |
| | second | 0.62 % | 0.45 %, change -0.17 [-0.23, -0.02] |
| Facing walls, how much further apart the first walk has them than the second: 2.23, 3.58, 3.77, 3.57, 3.46 m | both | +10, +28, +36, +39, +35 mm | +4, +7, +20, +19, +10 mm |

Rooms built with either (`--steady`, two parts of each kind held back; the laser held back is put right by the same numbers as the room, so it cannot tell which numbers are true, only which fit together):

| Held back | | First walk | Second walk |
|---|---|---|---|
| Whole cells of 40 cm | from the surface, median, mm | 11.3 → 10.2, -1.1 [-1.8, -0.5] | 10.6 → 10.2, -0.4 [-1.6, +0.2] |
| | 90 %, mm | 41 → 39, -2 [-7, +1] | 40 → 39, -1 [-12, +2] |
| | first surface along the light over 30 mm off, or none, % | 26.3 → 23.5, -2.8 [-4.5, -0.9] | 23.3 → 21.3, -2.0 [-5.6, +0.2] |
| Whole visits of 20 s | from the surface, median, mm | 14.8 → 11.4, -3.4 [-4.7, -1.6] | 8.2 → 7.9, -0.3 [-0.7, -0.1] |
| | 90 %, mm | 72 → 67, -5 [-14, +2] | 39 → 35, -4 [-7, +6] |
| | first surface along the light over 30 mm off, or none, % | 35.5 → 27.3, -8.2 [-13.5, -2.7] | 13.0 → 11.5, -1.5 [-3.0, -0.4] |

There is one witness that knows neither the laser nor the net: the places that the pictures alone have. By it neither room is nearer, median 8.9 to 9.8 mm before and after, and **of the second walk with whole visits held back the worst tenth
is further off, 119 → 126 mm [+3, +7]**: places of which the room has no surface at all. Both rooms have about 1 % fewer points. Why is not known. The net's depths were those of the old lens, moved to the pixels of the new one; what the net would say to pictures
with the new lens taken out was not tried, nor was the tracker run with it.

**What it cannot see**

- **A print of the wrong size.** Of one that is a per cent smaller than the settings say every room comes out a per cent too large, and nothing this program looks at can tell. Measure the print with a ruler, over as many squares as there are: eight of 45 mm are 360 mm.
  It happens: the board of all the walks in this file measured 2.7 % less than it was drawn, which was found out only after them. So every length here is 2.7 % too long; shares, and what is held against what, stay. The phone's accelerometer had said 2 % on both walks. It is
  good to a per cent or so, and is not asked yet.
- **A laser that moves after the film.** The walk of 2026-12-27 looks as if it had: before the walk there is no more than half of the lean that its walls ask for, and no calibration by the film before the walk takes that away.
  A move in the middle of the film is noticed when it is 4 px of the picture, a centimetre and a half at a metre; one of 2 px just so.
- The outermost tenth of the picture, in the very corners: hardly anything is ever seen there, and two films had it 4 to 5 px apart.

## Without a board

"Without a board", under "Scan tool" on the start screen, is for where nothing can be laid out. In a walk the board gives the zero, the way up
and the millimetres, and it is where drift is taken out and who is lost is found. Without it the accelerometer tells the way
up, the laser the size, and what you have filmed already does the rest.

**What comes out is for reference, not for measuring.** On the two walks tried a room was up to half a per cent too small, a
centimetre in two metres, once it was put together; on the way a single stretch may be two or three per cent off, once it was six. The larger the place, and the fewer places you came back to, the less
exact it is; the more care you take, the better. For a thing on a table keep the board.

The board is still needed once, at home: "Calibrate and scan". After that leave the focus and the laser on the phone exactly as they
are. The laser's plane is the only ruler of such a walk, and nothing in it can tell that the ruler is wrong. So calibrate it [by a walk with the board](#calibrate-for-a-room) before.

1. **Begin** at something with a pattern on it, a metre or a metre and a half away, the laser's line on it. Hold the phone there until the
   brightness is found, then move it slowly sideways by a hand's width. Turning is not enough: from one spot nobody can tell how far
   off the things beside the line are. The screen says what is lacking, and when the walk has begun.
2. **Lost?** Hold still a moment, then go slowly sideways again. A new stretch begins by itself within one to five seconds, at a bad place ten, with a size of its
   own. Where it belongs is not known before it shows something you have filmed already, and until then it is not in the room:
   the screen says so. Go past such a thing. What loses the way is a quick turn, or a blank wall close before the lens.
3. **End** where you began. That takes out what has drifted.

A stretch that never met the others is left out of the room, and the result says how much that is. The room's zero is where the camera was
at first, its x where that looked. A film goes through it too: `scantool.py try CAPTURE --no-board …`, and the guide begins with
it picked by `--no-board`.

### Outdoors

Nobody has done this yet; what follows is what the numbers of the rig say.

**Only at night, or in deep dusk.** Each frame is exposed for 33 ms and the flash lights 2 of them: by day the sun has the other 31, the
picture is white, blurred by your hand, and the line is not to be seen. The guide measures how much the flash outshines the rest and does
not begin where that is too little. A street lamp above you is too much as well.

**Only near and still things**: a wall, a boulder, a statue, a car, a tree's trunk, from half a metre to two and a half. The flash
reaches no farther, so behind them the picture is black. Leaves, grass and people move, and what moves is not there twice. Wet, dark and
shiny things give the laser's line badly. The room flashes 30 times a second, there too: mind who is about, and no line at the height
of eyes.

Your graphics cards may stay at home. A walk is filmed there and built later, with programs that exist:

1. At home, once: calibrate for a room with the guide. Its folder `room/` in the calibrations is what counts from now on.
2. Out there: a laptop with `easyscanner-host`, the phone and the flash controller in one Wi-Fi (the laptop's own hotspot will do), and 12 V
   for the LEDs. This films a walk with the flashes in step, and needs no graphics card:

   ```
   python research/lines/room.py --from walk --phone http://PHONE:8080 --strobe http://BOARD --config engine.json --calibrations D:/scans/calibrations/room --out D:/scans/night
   ```

   It counts down eight seconds and films until you put a hand over the camera. It cannot tell whether you are lost, for nothing
   follows you: go slowly, sideways, and come back to places often.
3. At home: `CAPTURE` is the folder with `walk.json` in it that `room.py` named at its end.

   ```
   python scantool/scantool.py try CAPTURE --no-board --calibrations D:/scans/calibrations/room --farm farm.json --gpy PYTHON --host … --out D:/scans/now
   ```

`easyscanner-host record` will not do: it films on the phone, and knows nothing of the flashes. The walk of 2026-12-27 below was filmed by `room.py` and
is built by the second command.

## The things in the room

Afterwards the Scan Tool can say what stands in the room: each thing once, with a name and how sure that is, its bounds, what it stands on or hangs on, how
likely such a thing is to be moved, and the planes of the room with their outlines. It is off until you give it the models, and the room is the same with it and
without. Start the guide with `--names D:/models/names`; then a finished room has a button, "Name the things", and after that a switch, "Colour by thing", with
the names to pick one from. By hand:

```
python scantool/label.py ROOM --nets D:/models/names
```

`ROOM` is the folder of a room that was built with `--names` or `--seen`, by the guide or by `build.py --seen`: `seen.npz` in it, some 0.3 GB for four minutes, has the pictures this
looks at. It can be done again, later or with other nets. Without `--nets` there are the planes only, within seconds. What comes of it are
[`things.json` and `things.bin`](../research/room/THINGS.md).

**What it takes.** `transformers` 5 (`python -m pip install transformers`; your PyTorch stays as it is) and four models, 7.1 GB, each in a folder of its own. Their
licences allow any use, and none asks for a sign-in. With `--names-live` SigLIP 2 is not needed, and it is 2.6 GB.

| Folder | Model | What for | Licence | Size |
|---|---|---|---|---|
| `eomt-l` | [tue-mps/ade20k_panoptic_eomt_large_640](https://huggingface.co/tue-mps/ade20k_panoptic_eomt_large_640) | what every pixel may be: tables, shelves, walls | MIT | 1.27 GB |
| `llmdet-b` | [iSEE-Laboratory/llmdet_base](https://huggingface.co/iSEE-Laboratory/llmdet_base) | boxes about things it is asked for by name | Apache 2.0 | 0.94 GB |
| `sam-base` | [facebook/sam-vit-base](https://huggingface.co/facebook/sam-vit-base) | the outline of what is in a box | Apache 2.0 | 0.37 GB |
| `siglip` | [google/siglip2-so400m-patch16-384](https://huggingface.co/google/siglip2-so400m-patch16-384) | a second opinion on the name | Apache 2.0 | 4.54 GB |

Of each `config.json` and `model.safetensors`; of `llmdet-b` also `tokenizer_config.json`, `vocab.txt` and `special_tokens_map.json`; of `siglip` also `tokenizer.json`,
`tokenizer_config.json` and `special_tokens_map.json`. The first of them:

```
curl.exe -L --create-dirs -o D:/models/names/eomt-l/config.json https://huggingface.co/tue-mps/ade20k_panoptic_eomt_large_640/resolve/main/config.json
```

**How long.** On an RTX 2060 SUPER, for the 600 to 650 pictures of a walk of four minutes: 30 to 38 minutes with all four, 5 with `--names-live`; 2.9 and 2.0 GB of the
card. An RTX 5060 Ti has not been timed.

**What to expect.** Two walks through one workshop of 4 x 3 m, full of things, held against labels made by hand at some 300 places in thirty of their pictures. The
rules for joining were set on the first walk only; what each model weighs was found on ten other pictures of both.

| | First walk | Second walk |
|---|---|---|
| Right name | 66 % | 67 % |
| or the other name that is right too (cardboard with notes on it is a panel and paper) | 71 % | 74 % |
| With `--names-live` | 58, 63 % | 61, 69 % |
| One thing, seen in two pictures, is one | 65 % | 85 % |
| Two things within 30 cm of each other are two | 88 % | 91 % |
| More than half of a thing is under one number | 57 % | 62 % |

If everything were called a box, 13 to 15 % would be right; the commonest name of its size and height gives 26 to 30 %. Another labeller, who did not know the
names given, looked at 40 entries of each walk: 72 and 61 % right, but only 22 and 17 of the 40 were one whole thing.

- **The numbers are pieces, not things.** Twelve tables in the file were two in the room: a large thing comes in several pieces. Do not count by them.
- **It knows 34 names** (`names.py`), chosen for a workshop; what is none of them is `other`. Another room will want others. They are words in that file, but how well
  new ones do is not known, and no other room was tried.
- **`certainty` holds from 0.7 on**: 76 to 93 in 100 of those names were right. Below that it promises too much: of what it calls 0.6 sure 36 to 49 in 100. It speaks of the name,
  not of whether the piece is a whole thing.
- **Things it was tuned on do better.** Where the same thing stood in one of the ten tuning pictures 72 to 76 % were right, else 53 to 62 %.
- **Bad at what is flat on a wall**: a pin board, a poster, a screen close to the wall are in part taken for the wall. Two alike that touch, such as two monitors, can
  become one; a crowded bench comes in pieces. What has less than 7 x 7 cm of surface is left out.
- **Planes** over 1 m2 lay 6 to 8 mm from where the other walk had them, 13 at most; small ones up to some cm. A wall can come as two planes. Which way one looks is known to a degree or two (`sure_deg`).
- **Boxes and tubes** are fitted only where the name says so, and refused where they do not fit, with the reason in `refused`. In these walks most were: a side nobody saw,
  or a neighbour's points among theirs. On made-up rooms a box's sizes were 9 mm off at the median, 32 at 90 %; in the two walks 9 of 15 stood on the right thing with about its size. Since then a box of which
  only one size is known is refused, and `sure_mm` grows where something hides an end. Still: do not measure by them, and a size whose `sure_mm` is `null` is a guess.
- **In a room that was built with [`--steady`](#a-room-that-is-put-right-all-the-time)** the names are as good (second walk, `--names-live`: 61 and 68 %), one thing is one in 92 %; but none of its boxes
  was let through, for more of their hidden sides was seen to be empty.
- **`moves`** says how likely such things are to be moved, not what becomes of yours. That small things are carried about within days comes from these two walks,
  two days apart: 20 of 36 stood elsewhere, of 17 large ones none. The other figures are from other people's tables.

## A room that is put right all the time

```
python scantool/build.py … --steady end
python scantool/build.py … --steady
```

Three switches of `build.py`, all off by default. Without them everything is as it was, but for three small things: a `--rate` over 20 and up to 27 means 15 a second and no longer 30; once more pictures were kept in full than `--pictures`
allows, others of them are let go; and what is kept for the names (`seen.npz`) is laid out anew, which older versions cannot read. The guide takes the same ones and hands them on: `scantool.py … --steady end`.

- **`--firm`** is for the solve of the way. Where nothing is known again for a while the way keeps to the tracker's motion instead of being bent by a few wrong matches, and
  the walk no longer hangs on a map of the tracker that was lost after a picture or two. Solved every 15 s with what there was till then, 90 % of the cameras of the first walk
  were 21 mm off the reference on the mean, 71 at worst, without it 39 and 153; of the second, where the tracker hardly drifts, 5 either way. Finished rooms are no nearer to the laser by it.
- **`--steady end`**: while you walk nothing is different. When the walk is over the room is put together once more, as ever, but each pixel of a depth, each point of the laser
  and each of its lines counts by how sure it is. It takes `--firm` with it.
  The laser's line is taken from every frame of the film, also from those that the net is not asked for.
- **`--steady`**: the same room from the first picture on. Without it the room is put together anew, all of it, when the way has moved by 2 cm: 12 to 27 s each time, on a card
  that must hold two of them. With it every picture and every line of the laser that lies otherwise than is known by now is taken out, exactly as it went in, and put in again as
  it should lie, the worst first, up to 12 depths a second. A new picture is in the room at once, and the loop rests while the live path is more than 0.6 s behind. After the
  walk it goes on for 30 s, longer after a walk of over four minutes; what is left then lies a few millimetres off. There are cubes only where there is a surface: [a room may be much larger](#a-larger-room) for it. Every frame gives its
  laser line, and the net is asked for every third frame at most, whatever `--rate` says: it is the lines that make a room better, not more pictures ([below](#which-model)). To have them every frame
  is taken from the host, 8 ms of one of this PC's processors each.

Where a picture belongs follows from the way and the laser alone, never from the room. So the loop has nothing to confirm itself by: when nothing new is learnt it comes to rest,
and a place that was taken for another and given up again leaves nothing behind.

The room you see is not given up for one that is not there yet. Before all of it is changed it is copied into the computer's memory, and comes back where nothing better came of
that. Where the card is full in the middle of a change, the room is laid again as it was, in some 10 s.

**How good the room is.** Both workshop walks, both rooms put together along the same finished way, with laser lines held back that neither had. 95 % ranges by drawing whole
cells or 10 s of the walk anew; they are rather too narrow, for both walks are of one workshop. Asked before the specks are taken out, which adds 0.4 to 3 mm to its 90 %.

| Held back | | Without | `--steady` | Difference |
|---|---|---|---|---|
| All lines in whole cells of 40 cm, a tenth of the room | from the surface, median, mm | 12.1 | 11.4 | -0.7 [-1.9, -0.0] |
| | 90 %, mm | 62 | 43 | -19 [-42, -9] |
| | first surface along the light over 30 mm off, or none, % | 30.4 | 27.7 | -2.7 [-5.3, -0.9] |
| | **a surface 3 to 30 cm before the point, where there is nothing, %** | 3.2 | 4.4 | **+1.2 [+0.5, +2.0]** |
| All lines of whole visits of 20 s | from the surface, median, mm | 12.8 | 10.0 | -2.8 [-5.1, -1.0] |
| | 90 %, mm | 73 | 47 | -26 [-51, -9] |
| | first surface along the light over 30 mm off, or none, % | 33.6 | 26.0 | -7.5 [-11.3, -4.2] |
| | a surface before the point, % | 6.3 | 6.5 | +0.2 [-0.3, +0.5] |

By every tenth picture, as in "What it came to", it is 25.9 against 16.4 mm at 90 %. That flatters `--steady`: seven in ten of the points near the camera lie within 4 mm of a line
that was used, and its lines are loud.

**The finished room is eased**, once, before the specks are taken out. A point of the laser counts up to five times as much as a pixel, and so the laser's lines stood out of the walls as ridges of 1 to 3 mm: the walls were
rougher than without the switch, though truer. So each cube near the surface is told what those within two cubes of it say of the plane through it, as far as they agree with it to 10 mm. In places of
10 cm that are flat in one of the rooms (the median of how thick the surface is there; both walks):

| | Without | `--steady` as it was | eased |
|---|---|---|---|
| First walk, second walk, mm | 1.1, 1.5 | 1.8, 2.1 | 1.1, 1.3 |

It costs something: the first surface along the light is over 30 mm off, or missing, at 0.3 to 0.6 % more of the points held back (with whole cells of the second walk at 0.1 % fewer), 0.1 to 0.7 % where they lie on edges and thin or bent things, and the surface has 6 to 8 % fewer
points. **Thin things pay most**: in a made-up scene with noise like the net's, boards of 10 and 18 mm standing free had no surface near them at 11 to 12 and 6 to 8 % of their places in place of 9 to 10 and 3 to 4; bars of 12 and 20 mm
were gone before that already. It takes 2 to 3 s and 0.4 GB of the card. The tables above were made without it. Making the lines less loud instead cost more and helped less. While you walk the ridges are there.

**The pace**, at the camera's speed; the first two through this PC and three cards of others, one run each on 2026-12-30:

| | Without | `--steady` |
|---|---|---|
| From the film to the room, median / 90 % / most, s | 0.46 / 2.3 / 6.0 | 0.44 / 0.54 / 1.6 |
| Pictures a second, median / least of 10 s pieces | 27.1 / 9.4 | 26.9 / 20.9 |
| The way mended while walking | 3 times | 9 times |
| From the walk's end to the finished room, s | 22 | 30 |
| Most of this PC's card without the net, GB | 3.3 | 3.3 |

Part of the shorter delay is not the loop's: with `--steady` the solve of the way waits in a queue of its own on the card and rests between its rounds. What was mended in the code
after that run was only played on a card of the lab, with the depths of a recorded walk and a net at work beside.

**What speaks against it**

- **More false sheets away from the laser.** Where no line passed within 4 cm there is a surface in the air before 6 % of the points instead of 4. They are seen as often and as
  surely as true ones: no least weight tells them apart without losing more of the room than it clears.
  Specks in the air, heaps of fewer than 50 points, are taken out of the finished room; it had 12 thousand points in heaps of fewer than 100, now 6, about as many as without the switch. While you
  walk they are there. Of the points held back 0.05 to 0.2 % have no surface any more for it.
- **A thing that is carried away during the walk stays.** The other grid forgets it by and by; this one forgets nothing. A made-up box of 25 cm was put into six places and taken away: of its
  1660 points 216 to 1244 were left, without the switch 0, 0, 0, 18, 48 and 312. Do not use it where things are moved while you walk.
- **It keeps a third of the pictures**, not all of them: what was seen for a moment only may be missing.
- **What waits to be put a little better grows with the walk**; the time of a solve grew with it too, and does so [much less now](#a-larger-room). A walk of 8.6 minutes was 1.4 s behind at 90 %; longer ones were not tried.
- **It needs memory**: of the card 0.1 to 0.3 GB for a room like the workshop beside the net and the pictures for the colours, and of the computer 4 to 5 GB after four minutes, nearly all of it the pictures and depths that are kept to be put right.
- **A way can still come out wrong.** In a play of the second walk one jumped by 0.3 m, just after the camera had passed a blank wall, and was put right by the next solve some 40 s
  later; 219 solves of that walk, most of them ending at that place, did not show it again. A piece of 40 s of the first walk that never comes back to a place gives such a way each
  time: a few matches found by chance between pictures 8 s apart bend all that lies between, by 0.3 m at the end. So since then a part of a new way that is further from the
  tracker's motion than six times its doubt stays with the tracker, unless two places known again say otherwise; that piece is then 5 cm off, as the tracker has it. Of faults put
  into real ways this stops four in five of 1 degree and 30 mm and nearly all of 2 degrees and more. The six was chosen on both walks, and no third has confirmed it. Of
  66 ways solved from pieces of both it held back 2 pictures of one, and no way was worse for it.
- **After the way was lost and found at the board** the solve could carry off all that came after, with `--steady` and without, and with or without `--firm`: it knew nothing of the board, and hung the new map
  on the short piece of the way that lay between, where the tracker was up to 0.39 m off. Now it knows how the board has the two maps to each other, and each map is believed or
  not for itself. With `--firm` that was the fault in one of six recorded plays: the last two minutes, which the tracker had to 5 to 9 mm, came out 30 to 54 mm and 1.5 deg off, and now 4 to 11 mm
  and 0.2 deg; the other five are as good as before. Without `--firm` it was in three: up to 131, 101 and 69 mm off and 3 to 5 deg, now up to 11, 17 and 11 mm and 0.4 deg at most. (Solved
  again from the recorded pictures, at the times of a live walk; not a live walk itself.)
- **So the board must lie still also while you are lost.** If a hand moves it then, the pictures know better where the new map shows what was seen before, and only there: moved on paper by 30
  and 80 mm in one play, the rest of the way was with `--firm` 19 mm off at worst (13 with the board in its place), without it up to 42, and for a while 99; in another, moved by 80 mm, it was as
  good as ever. Where nothing old is seen again the room goes with the board.
- With no board it was tried on made-up walks only.

### A larger room

Without `--steady` the room is a box of 8 x 8 x 3.6 m about the board, all of it on the card, air and all. With it nothing has to be said beforehand: it may reach 20 m to every side of the
board (or of where you began), 5 m up and 4 m down, a house with a floor above and one below, and what takes memory is the surface that was seen. The workshop, 4 x 3 m,
walked for four minutes takes 0.15 to 0.3 GB of the card, where the box took 1.0; two such rooms 12 m apart, two films joined into one walk of nine minutes, 0.46.

- **What lies further out** is left out, and it is said: once in the log, and in `room` of `room.json` and of `/state`, where `outside` counts the pictures of which more than a tenth lies out there.
  `--low X Y Z --high X Y Z`, metres from the board with z down, make the box another; each piece of 12 cm in it takes 4 bytes of the card, whether there is anything or not.
- **When the card is full** the room that is there stays and goes on being put right; new surface is left out, `full` counts the pictures that lack some, and they come in once there is space again. 0.5 GB of
  the card are left to the others while the room grows.
- **How it stays exact.** A piece of 12 cm gets its cubes when the first picture or line has its surface in it, and gives them back after the last. The light that went through before that must not be forgotten, or
  sheets that are not there stay: it is kept in cells of 3 cm wherever a picture only looks through. Which of the two a picture does hangs on that picture alone. So a room still is the same to the last bit in whatever order
  things came, and nothing is told again when a piece begins.
- **The room is not the same as with cubes everywhere, but as good.** The tables above were made with those. Both walks along the same way, whole cells of 40 cm and whole visits held back: the first surface over 30 mm
  off, or none, 27.7 and 27.7 % of the points (+0.05 [-0.05, +0.19]) and 23.2 and 23.3 % (+0.07 [+0.02, +0.14]); a surface before the point +0.02 and +0.01 %; no surface at all -0.11 and -0.06 %; 90 % from the surface
  +0.3 and -0.1 mm. The difference is the light's: 3 cm are coarser than a cube. No surface was lost because its piece had no cubes.
- **The guide ends a walk after four minutes** all the same. A longer one was only played, once: those two films as one, a net at work on the same RTX 2060 SUPER. The room fits the laser's held-back points as
  the two alone do (7.5 and 15.5 mm, median and 90 %), and there was memory enough. What gave out first was the pace: on that card, with the net and the room beside it, a solve of the way took 3.5 s after a minute and 54 at the end, a new picture was in the room after 0.9 s
  at the median, 4.9 at 90 % and 9.6 at most, 1310 of 4229 pictures were left up to 4 mm astray, and the room was there 94 s after the walk's end. More than nine minutes were not tried.
- **A solve of the way takes a fifth of the time since then.** Half of those 54 s is rest, for the live path goes first; of the solve itself most went into millions of products of tiny matrices, for which PyTorch's
  `@` takes eight times as long on a card as the same products written out, and into a factor in double precision, at which these cards are slow. The solves of that walk done again one by one, on an RTX 5060 Ti with nothing beside
  them and no rest, before and now: 1.2 and 0.3 s after a minute (42 pictures with features), 3.0 and 0.75 after three (183), 10.6 and 2.1 at the end (474). The first walk made four times as long on paper, some sixteen minutes,
  by going its way again and again (1064 pictures): 52 and 7 s. From the same beginning the way is the same to 0.3 mm in nine pictures of ten; over that walk's solves, each begun from the one before, to 4 mm, and no further from the
  cameras that were solved apart. A slip of 7 cm and 3 degrees that was put in comes out as before. The walk of nine minutes was not played with it yet.

## Which model

**DA3METRIC-LARGE**, for everybody: `--model DA3METRIC-LARGE` in `farm.json`. It looks at each picture by itself, at 392 x 294, where DA3-BASE wants three kept pictures and all poses beside three new ones, at 504 x 378.
So it costs a third, needs less of the card, and with one card for the model and the room that is the difference between a room that keeps up and one that does not.

The two walks of the workshop, everything on **one RTX 2060 SUPER** (8 GB), the films played at the camera's pace through the builder and the model, one play each on 2026-12-30:

| First walk; second walk | BASE | METRIC-LARGE |
|---|---|---|
| Pictures a second, by two thirds of what the check finds | 7 | 15, with `--steady` 10 |
| **With `--steady`**: from the film to the room, median / 90 %, s | 0.53 / 0.70; 0.52 / 0.68 | 0.25 / 0.36; 0.24 / 0.40 |
| The card is at work, % of the time | 80; 79 | 49; 46 |
| Mends of the walk lost for want of memory, and pictures left out | 8, 27; 3, 25 | none |
| While you walk: held-back points of the laser over 5 cm from the room, % | 20; 10 | 9; 8 |
| **Without**: from the film to the room, s | 0.47 / 0.70; 0.53 / 0.69 | 0.22 / 0.32; 0.24 / 0.39 |
| How often the walk is mended while you walk | never: a second room does not fit | 4 times; once |
| Most of the card's 7.6 GB in use, 0.45 of them by others | 7.6: full | 7.3; 7.1 |

BASE fits beside the room too if it is held to 2.4 GB (`--most-gb 2.4`) and `build.py` to 150 full pictures (`--pictures 150`). Then no mend is lost, a picture is 0.6 / 1.0 and 0.5 / 0.7 s on its way, and 13 and 10 % of the points are over 5 cm off. Asked for more than
the guide does it falls behind: with 10 pictures a second and `--steady` 1.3 / 2.7 and 0.9 / 2.3 s, with 15 and without 14 s, and one job in five or so is thrown away.

The finished rooms are equal within chance; it is the room on the way there that is not. Nobody has tried it with a live phone yet, nor on an RTX 5060 Ti.

**The finished room is as good, and with a larger picture better.** `--side 672` in a worker's command makes a picture of 672 x 504 for the model of the one it is sent. Nothing else changes, but it takes 80 to 95 ms on an
RTX 2060 SUPER instead of 31: for a card that has nothing else to do. The one card of the table above fell behind with it, 0.7 s at the median and 2.1 at 90 %.
`--side 504` lies between: 48 ms, that card kept up (0.33 / 0.45 s), and what it gains is hardly beyond chance.

Rooms put together with `--steady` along the same finished way from the same pictures, with laser lines held back that none of them had, less that of BASE, 95 % ranges; in bold what chance does not explain:

| Held back | | METRIC-LARGE | with `--side 672` |
|---|---|---|---|
| First surface along the light over 30 mm off, or none, % | First walk, cells of 40 cm | -3.1 [-6.4, +0.4] | **-4.6 [-8.5, -1.2]** |
| | visits of 20 s | +0.3 [-1.4, +2.6] | -0.8 [-2.2, +0.9] |
| | Second walk, cells | **-5.7 [-11.4, -0.9]** | **-7.2 [-13.7, -2.2]** |
| | visits | -0.2 [-1.8, +1.7] | -0.6 [-2.3, +1.2] |
| From the surface, 90 %, mm | First walk, cells | -4.8 [-16.5, +3.3] | -7.2 [-19.8, +1.1] |
| | visits | +4.2 [-4.1, +13.1] | -0.9 [-8.4, +7.6] |
| | Second walk, cells | **-9.5 [-50.6, -0.2]** | **-15.8 [-52.5, -2.6]** |
| | visits | -0.6 [-2.9, +6.2] | -0.2 [-3.0, +5.3] |
| A surface 3 to 30 cm before the point, where there is nothing, % | First walk, cells | -0.7 [-2.4, +0.7] | -0.4 [-1.9, +1.1] |
| | visits | -0.7 [-2.1, +0.3] | -0.7 [-2.4, +0.7] |
| | Second walk, cells | -1.6 [-5.1, +1.4] | -1.4 [-4.8, +1.4] |
| | visits | +1.1 [-0.6, +3.8] | +1.1 [-0.4, +2.8] |

Without `--steady` it is much the same. Walls, floor and table tops are no rougher by it: with `--steady` the same within chance, without it flatter, 0.8 to 0.9 mm from the nearest tenth of the points to the farthest instead of 1.0 to 1.1.

- **Where no laser comes near, no model is to be trusted.** With a whole visit held back and no line within 8 cm, METRIC-LARGE was 41 mm off at the median on the first walk, BASE 33 (with `--side 672` 37). It sees one picture at a time, so it takes what is
  shown on a lit screen for things: of the points of two monitors a quarter had a sheet before them, with BASE one in sixteen. With the laser over them the difference was gone. Turn monitors off all the same.
- **It gives metres by itself, but they are not used.** They are 7 to 11 % off at the median, and the error changes by 5 to 8 % within a second. So a picture that the laser tells too little of is left out, as before: 3 in 100.
- **It does not say how sure it is.** BASE does; leaving out what BASE is least sure of made no room better, so nothing stands in for it.
- **More pictures do not help, more lines do.** With whole visits held back, 30 pictures a second instead of 10 made the room denser by a sixth and a little worse: +4.2 mm [+2.4, +10.3] and +1.1 mm [+0.3, +2.8] at 90 % on the two walks. The laser's lines of 15
  frames a second instead of 30 cost +4.7 mm [+0.9, +15.7] and +0.8 mm [+0.2, +2.7]. (In cells that every line was kept out of it was no help to have more of them beside; on one walk fewer were a hair better.) Hence with `--steady` every line and a third of the pictures.

## How it works

| | | Where |
|---|---|---|
| `easyscanner-host --boardless … --room` | The film, the engine, the tracker that finds the camera's place without the board, the laser's line | this PC |
| `live.py` | Takes each frame, its pose and its line from the host; `walk.py` does the same for a recorded walk whose way was found before | this PC |
| `farm.py`, `wire.py` | Three new frames make a job, for BASE with three kept before them; each goes to the card that has been idle longest. What a machine that goes away had in hand goes to the others | this PC |
| `worker.py`, `net.py` | Depth of these frames by the net; BASE is told where each was taken from | every card |
| `lines.py` | The laser puts the depth right: the lines of the last six seconds, brought into the new picture, say all over it how far off it is | this PC |
| `fuse.py` | All of it averaged in a grid of cubes of 15 mm; the surface is where it passes between two | this PC's card |
| `skin.py` | Points 5 mm apart on that surface, each coloured from the full picture that shows it best | this PC's card |
| `places.py` | Knows a place again, however long ago it was seen, and solves the cameras and the points they share together: the way is mended all along | this PC, its card |
| `settle.py` | Puts the room together anew along the mended way, each depth put right by all the laser's lines of the walk | this PC's card |
| `onphone.py` | The room thinned for the phone's own screen, and where the way lies in it by now | this PC |
| `build.py` | Runs all of it, and tells the guide's page, the [window](../viewer/README.md) and [whoever else asks](../docs/LIVE_FEED.md) of the room as it grows | this PC |
| `steady.py`, `swap.py` | With `--steady`: which pictures and lines lie wrong, and how far; a few of them put right at a time, beside the live path | this PC, its card |
| `sums.py`, `worth.py` | With `--steady`: the grid as sums in whole numbers, so that what was put in can be taken out to the last bit, and only where there is a surface; how much a pixel, a point of the laser and a line count | this PC's card |
| `ties.py` | With `--firm`: which of a new way is to be believed; with `--steady` also how it is laid where the room stands | this PC |
| `label.py` | What stands in a finished room | this PC's card |
| `names.py`, `things.py` | A picture's pieces and what each may be called, by four models; the pieces of all pictures joined to things | this PC's card, this PC |
| `planes.py`, `bodies.py` | Floor, walls and planes with their outlines; a box or a tube where one fits | this PC's card |
| `calibrate.py` | The lens and the laser's plane by a film of a room | this PC, no card |
| `scantool.py` | The mode in the guide, `check` and `try` | |

With no board `easyscanner-host … --no-board` begins the way where the camera is. After a loss it goes on in a new part with a map and a size of
its own, and tells its number with each frame; `places.py` finds what a part has in common with the others, and only then is it put into the
room.

The laser makes it. Of 110 frames of a walk, off the laser's own points that had no say, all over the picture:

| The net's depth | Median of the frames | 90 % of the frames |
|---|---|---|
| its size by the line in the same frame | 4.0 % of the distance | 36.6 % |
| its size by the lines of two seconds | 3.1 % | 6.4 % |
| size, shift, tilt and a slight bend by the lines of six seconds | 1.5 % | 3.9 % |

## What it came to

The walk of 2026-12-27 (4 minutes, 28 m, a workshop of 4 x 3 m), its film played at the camera's pace through the host and the
guided walk on 2026-12-29; one RTX 5060 Ti in this PC and three RTX 2060 SUPER in two others, `--rate 30`:

| | |
|---|---|
| Frames a second that the host followed and the room saw | 29 of 30 |
| Frames with a pose, from where the map alone told it | 99.1 % |
| Pictures in the room, too poor, too late | 5678, 229, 0 |
| From a frame's coming to its being in the room | 0.39 s at the median |
| Points | 2.8 million, 5 mm apart |
| The laser's points of every tenth picture, which was not used, from the surface | 13 mm at the median, 51 at 90 %; 2 % had none within 0.3 m |
| The map's pose from the board's, when the board came into sight again after two minutes | 4 to 7 cm, 3 deg |

The trained splat of the same walk is 10 and 19 mm off the laser, after about an hour. The last line is the tracker's drift: it
is taken out there, but not of what was built before. Without the board in its place that walk was lost for good after two minutes.

So a wall seen twice stood there twice. There were two causes: at a blank wall the tracker slipped by 7 cm and 3 deg within some
seconds, unawares; and where the laser had not passed in the last six seconds the net's depth can be 10 cm off. Hence `places.py`
and `settle.py`. The same walk with them, played through the host and the guided walk as before; the first row from the same film
with the tracker's way written down beforehand:

| | As it came | Mended |
|---|---|---|
| The camera from where the splat's own solve has it, median and 90 % | 51, 85 mm | 4, 26 mm |
| Surface that stands there twice, 3 to 13 cm apart | 16 % | 5 % |
| The laser's points that were not used, from the surface, median and 90 % | 13, 54 mm | 10, 35 mm |
| From a frame's coming to its being in the room | 0.39 s | 0.41 s |

During the walk the room was put together anew three times, each in 12 to 27 s beside all else, and at its end within half a minute.
The straightened room is not taken if the laser's held-back points say that it is plainly the worse one. For all
this about 0.3 MB of memory go to each frame that is kept, 0.8 GB for four minutes. While it goes on the walk is mended only
where some 2 GB are free on this PC's card, for the second room and the solving; else all of it waits for the end.

The same walk on 2026-12-30, without a switch and with [`--steady`](#a-room-that-is-put-right-all-the-time), which also says how far these numbers can be trusted:

| | Without | `--steady` |
|---|---|---|
| The laser's points that were not used, from the surface, when the walk ends, median and 90 % | 10, 32 mm | 8, 19 mm |
| The same in the finished room | 9, 26 mm | 8, 16 mm |
| From a frame's coming to its being in the room, median and 90 % | 0.46, 2.3 s | 0.44, 0.54 s |


All of this was with BASE. What a card does with it, 504 x 378: RTX 5060 Ti 30 ms a picture with the card to itself, RTX 2060 SUPER 47 ms, and each new picture takes two; about 4 GB. With METRIC-LARGE,
392 x 294: RTX 2060 SUPER 31 ms, and one for each; 1.3 GB.

Tried and left out: stereo between the frames with the tracker's poses, to sharpen the net's depth. It made it worse, 29 mm
off instead of 15: the poses of frames a second apart are not good to a pixel.

### A live walk, held against two shelves

2 January 2027, a phone in the hand: 4:00, 36 m, a workshop of 3.5 x 2.6 m, `--firm`, the board on a wall, the camera and the laser calibrated on the board
just before; one RTX 5060 Ti in this PC and three RTX 2060 SUPER in two others.

| | |
|---|---|
| From a frame's coming to its being in the room | about 0.5 s, and up to 6 s while the room was put together anew beside it |
| The way | held for three minutes, then lost for 47 s with no board in sight; found again a second after the board was seen |
| After the walk | 29 s |
| Points | 1.7 million |
| The laser's points that were not used, from the surface, median and 90 % | 8, 30 mm |

The last two rows are of the room built again from the film of that walk. Live the opposite wall was cut off: the builder took the board for lying and reached 2.4 m from it.
Since then the phone's sensors tell which way is down.

**How true it is** was measured in the cloud, in the pictures with their poses and by the laser's points, against two KALLAX shelves (by IKEA 1465 mm long and high, holes 350 mm apart)
and the board by a ruler; in the second column with the lens and the laser calibrated by the walk itself (`calibrate.py --anyway`: it had refused, for two corners
of the picture and one end of the line were seen too seldom). Both columns were measured alike, in one go; measured for itself before that, the same room gave
1452 ± 4, 1459 ± 10 and 43.56, which are the numbers on the project's page. That calibration is of the same walk it is judged by, so this is no proof that it does as well on another.

| | Calibrated on the board | By the walk | True |
|---|---|---|---|
| Long shelf, length | 1452 ± 3 mm | 1457 ± 2 | 1465 |
| It is longer at the top than at its foot by | 4.4 mm | 0.2 | 0 |
| Tall shelf, height | 1458 ± 10 | 1456 ± 6 | 1465 |
| Holes, across and up | 348.9, 348.2 | 349.3, 348.0 | 350 |
| The board's squares | 43.54 | 43.69 | 43.8 |
| The laser puts a wall too near by, for each metre further off | 15 mm | none found | |

So the room is some 0.6 % too small, and much of that is the laser's plane: on the board, from near, it comes out short further off, by 0.5 % at a metre in the middle of the line and
1.8 % at its left end. [Calibrate by a walk](#calibrate-for-a-room) before you measure anything. Where the other 0.4 % go is not known.

### Without a board

The same two rooms with the board painted out of the film from the first picture to the last, and nothing of it told to anybody: the walk of
2026-12-27, and one filmed live on 2026-12-29 (221 s). The tracker alone, against the way that everything known gives together, the board included:

| | 2026-12-27, 246 s | 2026-12-29, 221 s |
|---|---|---|
| The first pose | after 0.6 s | after 4.7 s |
| Frames with a pose | 91 % | 97 % |
| Times the way was lost for over half a second, the longest | 6, 14 s at a blank wall | none |
| Stretches with a map of their own | 4 | 1 |
| Each stretch: how far the camera is off, median | 1 to 5 mm | 3 mm |
| … and its size | -0.6 to +1.8 % | +0.3 % |

With the board that first walk was lost for good after two minutes when the board was not in its place. The room then, by the same film at
15 pictures a second, the net's depths the same in both, put together on an RTX 2060 SUPER. With no board these are the ways that the tracker told
before its last change, in five stretches and one:

| Median and 90 % | 2026-12-27, board | none | 2026-12-29, board | none |
|---|---|---|---|---|
| The camera from where it was, the walk mended | 5, 20 mm | 3, 17 mm | 2, 5 mm | 3, 6 mm |
| The room's size | | -0.2 % | | -0.5 % |
| The laser's points that were not used, from the surface | 9, 28 mm | 9, 24 mm | 8, 26 mm | 9, 25 mm |
| Surface that stands there twice | 4.5 % | 4.5 % | 5.9 % | 6.4 % |
| Up, off the board's | | 0.3 deg | | 0.3 deg |

So a room comes out as well as with a board but for its size, and that is as good as the laser's calibration and no better. Do not read more
into it: the ways with a board are those of an older tracker, the rules by which stretches are joined were tuned on the first walk, and both are the
same workshop, full of things to go by.

All stretches were joined during the walk, 1.3 to 2.1 s after enough of a common place was in sight.

That was each piece by itself. The whole path as a phone would drive it, the host, the tracker, the guide and the room, the films played at the camera's
pace, the depth from one RTX 2060 SUPER in another machine, 7 pictures a second:

| | 2026-12-27 | the same once more | 2026-12-29 |
|---|---|---|---|
| Frames that the host could follow | 80 to 96 % | 80 to 97 % | 55 to 96 % |
| Stretches with a map of their own | 7 | 5 | 3 |
| … and the size of those that tell one | -0.3 to +2.1 % | -0.2 to +0.4 % | -1.0 to +2.4 % |
| Points | 1.21 million | 1.24 million | 1.51 million |
| **Left out of the room, for nothing in it was seen twice** | **42 s** | **34 s** | none |
| The laser's points that were not used, from the surface, median and 90 % | 10, 34 mm | 9, 27 mm | 9, 37 mm |
| Surface that stands there twice | 4.9 % | 5.1 % | 6.0 % |
| From a frame's coming to its being in the room | 0.5 s | 0.5 s | 0.5 s |

The walk of 2026-12-29 came out whole all four times. That of 2026-12-27 goes close by a blank wall, where the way is lost for some ten seconds, and what comes
after may be a stretch that shows nothing the others do: in nine runs with this tracker and those before it between 1 and 115 seconds were left out. What is left
out is said, and is not put in askew. A film cannot do what the guide asks of who is lost, to go past something filmed already; a person can.

**It wants a PC with nothing else to do, more than with a board.** While other programs took the processor the host followed one frame in
three of the first film for a minute: the way broke into eleven stretches, and 112 seconds of it were left out.

A map's size hangs on how it begins, so none tells poses before the laser and the camera's shift agree on it. Of 26 walks begun at places all over
the two films 23 went far enough to tell their size: half were within 0.7 %, all but one within 2, and that one 4 % too large. The 12 that could be told of 14
begun at the hardest places of the first were within 1 %. Before that was asked for one in 29 came out 24 % too large. The price is time: half told
the first pose within 2 seconds, one in ten took over 5.
**It is no proof of the size**: on a table film with the board masked, where the camera hardly had anything but the rim of the picture to go by,
one map of four was 8 % too large, and both agreed. That is why the walk is to begin at something with a pattern on it.

## Not there yet

- **A walk without a board with a live phone**, and any walk outdoors. With a board two were walked live, on 2026-12-29 and on
  [2027-01-02](#a-live-walk-held-against-two-shelves); without one all that comes after the phone has run on films.
- `--steady` is off by default until it has been walked live: so far it had only films. What speaks against it stands [above](#a-room-that-is-put-right-all-the-time).
- About a twentieth of the surface still stands there twice. Where a slip lies between two of the pictures that are compared, the few
  frames between them are moved by a guess; and where no line of the laser ever came the net alone tells the depth.
- The splat, begun from this room and trained while the walk goes on.

`python -m pytest scantool`; the room's own test needs torch with CUDA.

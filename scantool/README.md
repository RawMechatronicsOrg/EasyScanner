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

The program ships neither the model nor anything that runs on your graphics cards. This page is the instruction.

> **The room flashes 30 times a second for minutes. Do not use it near anyone who may have photosensitive epilepsy**, and warn
> whoever is there. The laser goes round the room at the height of eyes: know its class, do not look into it, mind mirrors.

## What you need

- What the PC's guided scan needs, working: the phone with the app, the line laser, the flash controller, a printed ChArUco board,
  and `easyscanner-host` built in WSL ([android/README.md](../android/README.md#the-host-on-a-pc)). Scan a small thing with
  `research/lines/strobed.py` first. If that does not work, this will not.
- An NVIDIA card in this PC with 8 GB free: about 4 for the model, the rest for the room. More cards, here or in other machines on
  the network, make it denser and need some 4 GB each. RTX 2060 SUPER and RTX 5060 Ti have been tried.
- Python 3.10 or newer with PyTorch for your CUDA, and `numpy`, `scipy`, `opencv-python`, `pyyaml`. Every command below is for
  this Python.
- A processor that is not busy with something else. The tracker needs its 30 frames a second: on a PC at full load it got six
  to fifteen, and lost its way.

## Set it up

**1. The model.** [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), BASE; its code and these weights are
Apache 2.0 (the larger ones are not: read their licence before you take one). Into any folder, here `D:\models\da3`:

```
git clone --depth 1 https://github.com/ByteDance-Seed/Depth-Anything-3 D:/models/da3/code
python -m pip install --no-deps --target D:/models/da3/deps einops addict omegaconf==2.3.0 antlr4-python3-runtime==4.9.3
curl.exe -L --create-dirs -o D:/models/da3/DA3-BASE/config.json https://huggingface.co/depth-anything/DA3-BASE/resolve/main/config.json
curl.exe -L -o D:/models/da3/DA3-BASE/model.safetensors https://huggingface.co/depth-anything/DA3-BASE/resolve/main/model.safetensors
```

540 MB. (`curl.exe` is `curl` anywhere but in PowerShell.) Nothing else of its requirements is needed, and your PyTorch stays as
it is.

**2. The cards.** Copy [`farm.example.json`](farm.example.json) to a `farm.json` of your own and leave in it what you have. Each
entry is one card: a name, and the command that starts its worker. `python` is the Python that runs the Scan Tool, `{here}` this
folder.

For a card in another machine, put `worker.py`, `net.py`, `wire.py` and the model's folder there, the latter as `home`:

```
ssh USER@HOST mkdir -p easyscanner-depth
scp scantool/worker.py scantool/net.py scantool/wire.py USER@HOST:easyscanner-depth/
scp -r D:/models/da3 USER@HOST:easyscanner-depth/home
```

It needs PyTorch, numpy, OpenCV and PyYAML there, or a container that has them, and a login by key (`ssh -o BatchMode=yes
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
This PC: RTX 5060 Ti, 208 ms for three pictures, 14 a second
Second PC, card 0: RTX 2060 SUPER, 299 ms for three pictures, 10 a second
together 24 pictures a second; the guide asks for no more than two thirds of it, 16
```

One card is enough to begin with: fewer pictures a second make the room thinner where you walk fast. With several, all share the
work.

## Walk

```
python research/lines/strobed.py --phone http://PHONE:8080 --strobe http://BOARD --config engine.json --farm farm.json --gpy PYTHON --host /home/YOU/EasyScanner/android/core/target/release/easyscanner-host --out D:/scans/now --open
```

This is the guide of all three ways to scan, http://127.0.0.1:8770: pick "Scan tool" on its start screen. (`scantool/scantool.py` with
the same options begins with it picked.) `--gpy` is the Python with PyTorch, `--host` where `cargo` left the host in WSL. Keep `--out`
outside this repository: it is a film of your home. Without `--farm` the list of the cards is looked for beside `--out`.

The start screen says what is there and what is not; "Set up" beside the graphics cards leads to this instruction in short and to the
check. The first time, "Calibrate and scan" sets the focus, the flash, the camera and the laser's plane on the board; a room has
calibrations of its own, in `room/` of the guide's folder, for its focus is another. Then

1. it wakes the cards;
2. you move the phone over the board for some fifteen seconds: the board gives the room its size, and the tracker learns what stands
   around. After that the board may leave the picture. Leave it where it lies: when it is seen again, what the map has drifted
   since is taken out, and who is lost is found there. One that was carried away is not believed any more;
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

Dark and shiny things, glass and mirrors come out badly or not at all. Turn monitors off: they outshine the flash.

## How it works

| | | Where |
|---|---|---|
| `easyscanner-host --boardless … --room` | The film, the engine, the tracker that finds the camera's place without the board, the laser's line | this PC |
| `live.py` | Takes each frame, its pose and its line from the host; `walk.py` does the same for a recorded walk whose way was found before | this PC |
| `farm.py`, `wire.py` | Three new frames and three kept before them make a job; each goes to the card that has been idle longest. What a machine that goes away had in hand goes to the others | this PC |
| `worker.py`, `net.py` | Depth of these frames by the net, told where each was taken from | every card |
| `lines.py` | The laser puts the depth right: the lines of the last six seconds, brought into the new picture, say all over it how far off it is | this PC |
| `fuse.py` | All of it averaged in a grid of cubes of 15 mm; the surface is where it passes between two | this PC's card |
| `skin.py` | Points 5 mm apart on that surface, each coloured from the full picture that shows it best | this PC's card |
| `places.py` | Knows a place again, however long ago it was seen, and solves the cameras and the points they share together: the way is mended all along | this PC, its card |
| `settle.py` | Puts the room together anew along the mended way, each depth put right by all the laser's lines of the walk | this PC's card |
| `build.py` | Runs all of it, and tells the guide's page of the room as it grows | this PC |
| `scantool.py` | The mode in the guide, `check` and `try` | |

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


What a card does, BASE, 504 x 378: RTX 5060 Ti 30 ms a picture with the card to itself, RTX 2060 SUPER 47 ms, about 4 GB.

Tried and left out: stereo between the frames with the tracker's poses, to sharpen the net's depth. It made it worse, 29 mm
off instead of 15: the poses of frames a second apart are not good to a pixel.

## Not there yet

- **A walk with a live phone.** All that comes after the phone has run from end to end, the guided walk with it, on a film played at
  its own pace. Nobody has walked by it yet.
- About a twentieth of the surface still stands there twice. Where a slip lies between two of the pictures that are compared, the few
  frames between them are moved by a guess; and where no line of the laser ever came the net alone tells the depth.
- The splat, begun from this room and trained while the walk goes on.

`python -m pytest scantool`; the room's own test needs torch with CUDA.

# A room built up while it is walked through

The phone is carried through a room, a flash in every frame and the laser's line across it, and the room grows on the PC's
screen meanwhile: a coloured cloud in real millimetres, half a second behind the hand. Several graphics cards work on it at
once, on several machines.

```
gpy online.py CAPTURE --way WAY.npz --walk WALK.json --farm FARM.json --out FOLDER --rate 30 --stay
```

then http://127.0.0.1:8772. **For now it is given a recorded walk**, at the pace it was filmed at: `CAPTURE` is what
[`../lines/room.py`](../lines/README.md) films, `WAY` what [`../boardless/walk.py`](../boardless/README.md) leaves, `WALK` the
walk.json with the lens of that way. It takes from them only what a live run has at that moment. `gpy` is
`D:\tools\gpu-kit\gpy.cmd`, Python with torch.

## How it works

| | | Where |
|---|---|---|
| `walk.py` | Each frame without the lens, upright; the tracker's pose; the laser's line | this PC |
| `farm.py`, `wire.py` | Three new frames and three kept before them make a job; each goes to the card that will be through with it first. A machine that goes away loses nothing: its jobs go to the others | this PC |
| `worker.py`, `net.py` | Depth of these frames by Depth Anything 3 (BASE, Apache 2.0), told where each was taken from | every card |
| `lines.py` | The laser puts the depth right: the lines of the last six seconds, brought into the new picture, say all over it how far off it is | this PC |
| `fuse.py` | All of it averaged in a grid of small cubes; the surface is where it passes between two | this PC's card |
| `online.html` | The room, the way, and what each card does | |

The laser makes it. Of 110 frames of a walk, off the laser's own points that had no say, all over the picture:

| The net's depth | Median of the frames | 90 % of the frames |
|---|---|---|
| its size by the line in the same frame | 4.0 % of the distance | 36.6 % |
| its size by the lines of two seconds | 3.1 % | 6.4 % |
| size, shift, tilt and a slight bend by the lines of six seconds | 1.5 % | 3.9 % |

## What it came to

The walk of 2026-12-27 (4 minutes, 28 m, a workshop of 4 x 3 m) on 2026-12-29, all 30 frames a second, cubes of 15 mm:

| | |
|---|---|
| Frames, seconds of film / it took | 7578, 258 / 258 |
| From a frame's coming to its being in the room | 0.45 s at the median; 2 to 3 s at times |
| The laser's points of every tenth frame, which was not used, from the surface | 14 mm at the median, 51 at 90 %; 1.3 % had none within 0.3 m |
| The same on 20 to 60 s of it alone, cubes of 20 mm | 11 and 35 mm |

The trained splat of the same walk is 10 and 19 mm off the laser, after about an hour. What the tracker drifts, some centimetres in
four minutes, stands in the room as a wall that is there twice.

What a card does, BASE, 504 x 378: RTX 5060 Ti 30 ms a picture, RTX 2060 SUPER 47 ms, about 4 GB. One 5060 Ti alone would
do some 15 new frames a second; the four cards here had 30 with room to spare.

Tried and left out: stereo between the frames with the tracker's poses, to sharpen the net's depth. It made it worse, 29 mm
off instead of 15: the poses of frames a second apart are not good to a pixel.

## The machines

`FARM.json` names a command for each card. It is started here, and jobs go through its standard input and output, so another
machine needs no port open and no program running before: ssh brings the worker up, and it ends with the line.

```json
{"workers": [
  {"name": "this PC", "command": ["python", "{here}/worker.py", "D:/tools/models/da3"]},
  {"name": "another, card 0", "command": ["ssh", "-o", "BatchMode=yes", "USER@HOST",
    "docker run -i --rm --network none --cpus 3 --memory 8g --gpus device=0 -v $HOME/easyscanner-depth:/w:ro -w /w --entrypoint python IMAGE worker.py /w/home --most-gb 4"]}
]}
```

`IMAGE` is any with torch, numpy and OpenCV. `~/easyscanner-depth` there holds `worker.py`, `net.py`, `wire.py` and `home/`: `code/`
is the repository of [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), `deps/` has einops, addict, omegaconf and
antlr4 (`pip install --no-deps --target`), `DA3-BASE/` the model's config.json and model.safetensors. `--most-gb` keeps a worker
from taking more of a card that others use too; where the card is full its job goes to another.

## Not there yet

- A live phone. The line and the pose have to come from the host's results instead of the files.
- The way back: a place known again after minutes should pull the drift out, and the room be put together anew by it.
- The splat, begun from this room and trained while the walk goes on.

`python -m pytest research/online`; the room's own test needs torch with CUDA.

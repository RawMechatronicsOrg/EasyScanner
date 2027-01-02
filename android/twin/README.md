# The room's twin

A room that is known, asked in every frame what the camera should see: which of the points the tracker looks for something
hides, and how far off the surface is that the laser's line falls on. It runs inside the host's main loop
(`easyscanner-host ... --boardless --room`), on the processor, and by default it only watches: the poses are to the last bit
what they are without it, and `boardless.jsonl` says how what it expects agrees with what is seen. How right it is and what it
is good for: [`../../research/twin`](../../research/twin/README.md).

The rays are those of `faf-sight`, a small crate of [FAF](https://github.com/RawMechatronicsOrg/FAF-thegamengine), the author's game engine (Rust, MIT or Apache-2.0): planes, boxes,
cylinders and meshes under a tree of boxes, on one thread.

## Build and run

This is a workspace of its own: nothing in `../core` names FAF, for cargo wants to load a dependency that is optional too, and
the app, the host and the checks on GitHub are built without it. Cargo fetches FAF by itself, at the commit that `Cargo.toml`
names; what the host needs is in [`../README.md`](../README.md), "The host on a PC":

```
cd android/twin
cargo build --release
target/release/easyscanner-twin replay <capture> --boardless <boardless.json> --room --twin <room.ply or things.json> [--twin-helps]
```

`easyscanner-twin` is `easyscanner-host`, option for option, with something behind `--twin`; it is built from the same `main.rs`.

- `--twin <file>`: watch.
- `--twin-helps`: also, what the room hides is not looked for, and is none of the points that were missed.
- Without `--twin`: nothing is asked.

The twin is in the board's frame. So the board lies where it lay when the room was built, and with `--no-board` there is none. A room whose board hung on a wall is turned
against the board (`hangs` in its `room.json`), and is refused.
Where the board was put elsewhere the twin is wrong as a whole; `twin_line` below shows it at once, and nothing else does.

`twin-ask <file> < rays > answers` asks the same room for a program of another kind: six little-endian f64 a ray (the eye, where
it looks; the board's frame, mm), five back (how far, NaN for nothing; the normal; the number).

**When the twin is to do more than watch**, the workspace of its own can go: `faf-sight` becomes an optional dependency of `core/host` by its address,
the three files of `src/` a module there behind that feature, and `OPEN_TWIN` in `boardless.rs`, `src/main.rs` and this folder are
deleted.

## The file

**`room.ply`**, as the Scan Tool leaves it, with the `room.json` beside it that has its grid. Its points become a mesh again:
each lies where the surface crosses an edge of the grid, so what is next to what is known. Taken together to cells of 20 mm; all of it has the number 65535.

**`things.json`**: planes, boxes and cylinders with numbers, metres, in the frame of `room.ply` (z up, from the board: the
tracker's own with y and z the other way). Written by the research on rooms (`research/room/THINGS.md` there has all of the format);
by hand it is as good. What is read of it, all else is left alone:

```
{"room": "room.ply",                     the points beside it, or null: there are only the shapes
 "things": [
  {"id": 12,                             the number; 65535 is nobody's
   "shape": null                         its points are taken. Or one of
     {"kind": "plane", "centre": [x, y, z], "normal": [x, y, z], "outline": [[x, y, z], ...], "holes": [[[x, y, z], ...], ...]}
                                         no outline: endless
     {"kind": "box", "centre": [], "size": [a, b, c], "turn": [qx, qy, qz, qw], "faces": {"+x": 0.9, ...}}
     {"kind": "cylinder", "centre": [], "axis": [], "radius": r, "height": h, "seen": 0.6}
     each with "error_mm": {"median": 3.1, "p90": 8.0} or null
  }]}
```

`things.bin` beside it has a little-endian u16 for each point of `room.ply`: whose it is. The points of a thing whose shape is taken are left out of the mesh.

A shape is taken where laser points that had no say in it lie within 15 mm (half of them) and 45 mm (nine tenths). A plane is taken
also where there were none; a box or a cylinder is not, nor one that was mostly supposed: `faces` adding up to less than half of the
three that are seen from any one place, `seen` under a quarter. What is not taken as a shape is there as its points.

A camera inside of a box or a cylinder looks through it.

## What is written down

In `boardless.jsonl`, for each frame whose pose is by the map:

- `twin`: `looked` for, `not_found`; `hidden` by a surface of the twin (more than 120 mm and 6 % of the way before the point), `hidden_found`
  all the same; `before` the first surface the twin knows, by as much; `left_out`: of all known points in the picture those it hides, which
  `--twin-helps` does not look for, and which without it would have been left out; `ms`.
- `twin_line`, where the laser is lit: how many `points` of the line were asked for and how many had a surface (`seen`); `walls`, up to three, the
  one with the most points first: the number `of` it, its `normal` in the map, how many `mm` behind the twin's surface the laser has it, across
  it, at the median, the `spread_mm` of half of them, `points`, `far_mm`, its range; `along`: in twelve pieces of the picture along the line, how much nearer the laser has it, 1/m; `ms`.

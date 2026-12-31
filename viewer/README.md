# The scan in a window

While a room is walked through it grows in a window beside the guide's page: the cloud as a surface, the phone in it with what it sees, the laser's line as it
falls, the way walked, and what is known of it all in numbers. It is drawn by [FAF](https://github.com/RawMechatronicsOrg/FAF-thegamengine), the author's game engine
(Rust, MIT or Apache-2.0), by its crate `faf-cloud`, on this PC's graphics card.

It only reads. What it reads is open to every program of this PC: [docs/LIVE_FEED.md](../docs/LIVE_FEED.md). The scan needs none of it: where the window is not built,
does not come up or falls over, it goes on as ever.

## Build

A workspace of its own, so that nothing else in this repository asks for the engine; cargo fetches that by itself, at the commit `Cargo.toml` names. A stable Rust
(1.88 or newer) and on Windows the MSVC build tools:

```
cd viewer
cargo build --release
```

Some seven minutes the first time. The program is `target/release/easyscanner-viewer.exe`; the guide looks for it there, or in `CARGO_TARGET_DIR`, or where `--viewer` says.

## Use

- **From the guide.** Once it is built the page has a button, "Window", at the top beside the loudspeaker. `--window` opens it by itself when a walk or a scan begins. It stays then with
  the finished room until you close it; with `--window scan` it closes when the room is ready. One that you closed stays closed until you press the button. It opens where
  it stood last, and leaves the keys to whatever had them.
- **By itself.** `easyscanner-viewer` follows the scan that the guide on this PC is at; `easyscanner-viewer ROOM` opens a finished room, `ROOM` being its folder. `--help` has the rest.

| | |
|---|---|
| `1` With the phone | From where it is, with its lens: the amber rim is its picture |
| `2` Behind it | Over the shoulder. This is what it begins with |
| `3` Free | Drag to turn it, the right button to move it, the wheel to come nearer; `W` `A` `S` `D` on foot, `Q` `E` down and up. **A double click** turns to a place and goes there. `Home`: all of the room. Whoever drags in another view is in this one from there |
| `4` From above | A plan, without the ceiling |
| `5` Picture, `6` Height, `7` Newest, `8` By card, `9` Seen little | What the colours say. Newest: what changed in the last half a minute is warm. By card: which graphics card worked it out. **Seen little: what is amber is worth another visit**, [below](#what-the-numbers-mean); not with `--steady`, which does not tell it |
| `C` No ceiling | The upper 28 % of the height are left out. Walls that turn their back are never drawn, so a room is open from outside anyway |
| `M` Measure | Click two places: how far they are apart. `Esc` ends it |
| `N` Numbers | All of them, at the side |

While the room is walked the window is dim, as the page is: the flash has to outshine it. `--light` and `--dark` say otherwise.

**What is amiss is said across the top**, to be read from two metres away, with a rim round the window: lost, no picture from the phone, the graphics card is full, the
scan does not answer. In that last case what was built stays, and the window goes on by itself once somebody answers.

**It does not flash.** What is on the screen stays there while the feed breaks off and comes back, and at least two seconds before a feed that names another room or another grid may take all of it away; how often one piece may change is held back by the renderer ([faf-cloud](https://github.com/RawMechatronicsOrg/FAF-thegamengine/blob/main/docs/cloud.md)): a picture that comes and goes is a danger for people with photosensitive
epilepsy, and the room flashes enough.

A **scan of a thing** on the board is shown too, by the host's preview: points that are the lighter the surer they are, the phone, length, width and height in mm. Nothing of the
laser's line, and no surface: the preview tells neither.

## On the phone's screen

`easyscanner-viewer --phone http://127.0.0.1:8192` opens no window. It draws the room from where the phone is, for the phone's own screen, where the real room turns into its model
as one walks ([docs/HOSTED.md](../docs/HOSTED.md#the-room-over-the-picture)). The guide starts it with every walk through a room and ends it with that; it is a process of its own, whether the window is open or not. Until somebody asks for the model on the
phone it does nothing but ask twice a second whether anybody does, and leaves the graphics card alone.

It wants an [FFmpeg](https://ffmpeg.org) with `h264_nvenc`, and an NVIDIA card: `--ffmpeg` here and at the guide says which; else it is the one on the `PATH`. FFmpeg is called as a program and nothing of it is built in.

For each pose that goes to the phone it draws one picture, some 1.25 million pixels in the shape of the phone's screen, an eighth more on every side, from where the phone will be when the picture is seen: as much later as the phone says pictures come, at the speed it goes now.
Holes up to 24 px are closed, specks left out, the edge is made soft, and what is newly there comes in over half a second. How much is covered and how far it all is go along in the same frame, below the picture. Then the card encodes it, H.264, 6 Mbit/s at
most, a key picture every second, and the host passes it on ([docs/REMOTE.md](../docs/REMOTE.md#what-it-sees---view), [docs/STREAM.md](../docs/STREAM.md#picture-77)). What goes past what the Wi-Fi carries is left out.

Every ten seconds it says to its standard error how long that takes (the guide keeps it in `phone.log`); what it takes of the card and what it does to the phone is in [docs/LATENCY.md](../docs/LATENCY.md#experiment-10-the-engines-model-on-the-phones-screen-2026-12-31).
Nobody has walked with it yet: it was tried with recorded walks.

## What the numbers mean

| Number | How it is worked out | How right it is |
|---|---|---|
| Length × width × height | Of what was scanned so far, along the walls. Which way these stand is told by all points whose surface is upright. Of the points the half per cent that lies furthest out on either side is left out: a few are always seen through a door | A made-up room of 4 x 3 x 2.5 m, turned to the grid by up to 80 degrees: within 12 mm. Of a real one it is as right as the board's print, and it is no more than what was seen: a wall that nobody walked along is not in it |
| Surface, m² | The scan leaves one point in each column of 5 x 5 mm that the surface crosses, along the axis it faces most. So each point stands for 25 mm² over the largest part of its normal | Within 1 % on the made-up room, however it stands. A wall that stands twice counts twice |
| Points | Those that are there | Exact |
| Walk, walked | The builder's: seconds since the first pose, and metres, the hand's tremble left out | |
| Seen little | The share of the surface in pieces of 24 cm that were seen less than by six pictures from a metre away | With the laser's lines of whole visits held back on the two workshop walks, of its points in such pieces 35 to 87 % lay over 30 mm from the surface, of those in well seen ones 6 to 9 % |
| Into the room, pictures/s | How many more `used` counts than 8 s ago | |
| From the camera to the room | `behind_ms`: from a frame's coming to this PC to its being in the grid, the median of the last sixty | The way from the phone to the PC is not in it |
| From the camera to here | How old the newest picture was in the points that came last, when they were here | As above; and not the picture that is drawn of them, a sixtieth of a second later |
| The phone's place, sure to | The tracker's own word, 1 sigma, where things stand | It does not notice when it slips at a blank wall |
| The builder on its card, free on that card | What it uses; what it could still take | |
| This window | Its pictures a second, and how long each keeps the card busy with the cloud; what the cloud takes of the card's memory, and the points of the PC's | Not what the lines and the words take |

A number that nobody tells is a dash.

## What it costs the scan

Nothing that could be measured. The live walk of 2026-12-29 was played twice through the host, the builder and the guide on the PC it was made for (Ryzen 7 9700X, RTX 5060 Ti; the net on three RTX 2060 SUPER in two others), at the
camera's pace, the page asking as ever: once with the window open for the first two minutes and shut for the rest, once the other way round. So each stretch of the same film was seen with it and without, 24 pieces of 10 s:

| | Open | Shut | Difference, 95 % |
|---|---|---|---|
| Pictures a second into the room, median of the pieces, first and second part | 12.9, 12.3 | 12.9, 12.3 | -0.01 [-0.71, +0.57] |
| From a frame's coming to its being in the room, median, ms | 453, 484 | 469, 453 | -14 [-54, +16] |
| The same, 95 % of the pictures within, ms | 625, 610 | 1484, 625 | -190 [-510, +14] |

One more run with it shut differed from these by more than that: -1.06 pictures a second. The twelve seconds in which it opened in the middle of the walk, and took all of the room at once, were as the others. The finished rooms were alike: 9.2 and 9.3 mm from
the laser's points that had no say, at the median.

The window took a fifth of one processor, some 3 % of the card at 30 pictures a second, and 0.2 to 0.3 GB of the card's memory. It runs below the scan in the queue for the processor. With one card of 8 GB for everything it was not tried.

## How it works

| | |
|---|---|
| `http.rs`, `feed.rs` | Asks, and reads what comes: nothing breaks on what it does not know |
| `follow.rs` | Threads that keep up with the scan: the state three times a second, what is new of the cloud, the newest frame up to thirty times a second. Another room, or the same begun anew, begins anew here too |
| `room.rs` | The points once more, in the PC's memory: size, surface, and what a click falls on |
| `words.rs` | The numbers, and what is said |
| `rig.rs` | The four views, and the way between them |
| `window.rs`, `inside.rs`, `panel.rs`, `layers.rs` | The window; the lines in the room; the words over it; what other programs add |
| `eye.rs`, `film.rs`, `h264.rs` | `--phone`: where the phone is and the camera that stands there; a picture, its cover and its depth laid out in one frame, and the encoder; what a decoder has to be told so that it does not wait |
| `stills.rs` | Pictures and films of it without a window, for whoever works on it |

`tape.py` writes the feed of a scan down and plays it, `read_feed.py` is the smallest reader there is: both are for [other programs](../docs/LIVE_FEED.md) too. Without a scan:

```
python tape.py make made.tape
python tape.py play made.tape
target/release/easyscanner-viewer --room http://127.0.0.1:8872/room
```

`cargo test --release`; `python -m pytest .` for the two in Python, which want numpy. The guide's switch is `research/lines/window.py`, its tests `test_window.py` there.

**Licences.** This program: Apache-2.0, as the repository. What it names: FAF, [Bevy](https://bevy.org) 0.19, `serde`, `bytemuck`: MIT or Apache-2.0. What those bring is the same, or BSD, Zlib, ISC, CC0, and for
the setting of words Unicode's own data (Unicode-3.0). The fonts are the app's, [Geist](https://github.com/vercel/geist-font) (OFL 1.1).

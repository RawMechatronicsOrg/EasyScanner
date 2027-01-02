# The scan on the phone's own screen

How the part of a room that is scanned already can be shown on the phone, laid over what its camera sees, while one walks: the ways to do it, measured on a recorded walk and on a
phone, and one that is recommended. What is here is a study and its tools; **it has been built since**: way c, which was recommended, and over it a model that an engine draws on the PC, the map as the fallback of both: [below](#built).

| File | |
|---|---|
| `walked.py` | A recorded walk and its room as the others ask for them: pictures, moments, poses live and mended, the lens, the gyroscope |
| `draw.py`, `looks.py` | The room drawn on the card from a frame's pose with the lens's own bend; three looks of it: net, tint, veil |
| `times.py` | Where a frame's time goes today, from what captures wrote down of themselves |
| `fit.py` | How many px the room is off when it is laid over the picture |
| `late.py` | How far a layer is off that was drawn for an earlier moment, and what the gyroscope gains |
| `serve.py`, `page.html` | The way back, tried: the PC draws, the card encodes, a page decodes, shows and tells when. `promise.py`: one line in the film's header, worth 100 to 200 ms |
| `glass.py` | When a picture was on a phone's glass, by what Android notes |
| `points.html` | How many points a phone draws by itself |
| `show.py` | Pictures and films of the looks. They show somebody's room: not for this repository |
| `trial.py` | A room and a way through it for a real phone to draw, made up or from a recorded walk, sent by `easyscanner-probe … --trial`; and marks by which one sees whether it lies right |
| `test_ar.py` | What can be told without a walk, a phone or a card |

## In short

- **Recommended: the phone draws the cloud itself** (way c), thinned to a point every 2 cm, over its own camera's picture, from the PC's last pose moved on by its gyroscope. It lies best of those that do
  not hold the picture back (2 px off at the median, 9 at 95 %, beside the 3 and 9 that the room itself is off), costs Wi-Fi some 2 Mbit/s, survives its stutters, and asks nothing of the PC's card.
- **The room sits well enough.** As it is live, not mended, by the live pose: 3.3 px off at the median, 9.4 at 95 %, of a picture 1440 wide.
- **A film sent back is late, and nothing mends that**: some 145 ms until the pose is known, 15 to draw, and 104 to 119 more until it is on a phone's glass. Together more than a quarter of a second.
- **Some 33 of today's 145 ms are given away on the PC**: by the host's own note its decoder hands a picture out only when the next one has come. To mend that helps every scan, with no change to the phone.
- **The first step needs no change to the app**: by its code it draws a small turning cloud already, when the host sends one. In a room the host sends none.

px here are the film's, 1440 across the long side; one degree is 19 of them. Numbers in pairs are median / 95 %.

## Where the time goes today

ms after the flash, which is the moment a picture shows. It comes 31 ms after the exposure begins. `times.py` on five captures of the Galaxy A23 (1440x1080, HEVC, 20 to 30 Mbit/s): the times on the phone from two walks of
4 to 5 minutes and three short streams, those on the PC from the three streams in which both clocks agree to 0.12 ms or better (in WSL they often do not).

| until | median | 95 % | |
|---|---|---|---|
| the last row is read | 31 | | the exposure's end and a readout of 29.65 ms |
| the camera's result | 58 | 69 | the image processor |
| encoded | 92 | 104 | 34 ms of the phone's encoder |
| handed to Wi-Fi | 93 | 105 | |
| arrived | 85 to 99 | | medians of the three; the clocks do not tell this one step from the last |
| decoded | +46 | +58 to 63 | **33 of it is one picture's interval**: `ffmpeg` writes a picture out when the next has come (`decode.rs` says so itself) |
| the pose is known, the result sent | 137 to 152 | 149 to 168 | the engine takes 6 ms, without a board some 11 |

A check that asks no clock of the PC's, how new the newest of the gyroscope's samples was when the engine began: 124 to 136 ms, and those samples are some 10 to 25 ms old themselves. From a pose to its depth being
in the room it takes another half a second (`../room`); a room that is half a second behind is no trouble, a pose is.

The phone's own picture is not new either: the camera gives it after 58 ms, and a screen needs its time. **So a layer has to be moved by some 70 to 130 ms, not by all of its age**: from the moment of its pose to the moment of the picture it is laid on.

## Does it sit right?

`fit.py`: the room drawn from each of 176 frames' poses and laid over the frame; squares of 64 px of it looked for in the frame, up to 28 px about.

| the room | the pose | off, px | squares found |
|---|---|---|---|
| **as it was at that moment, nothing mended** | **live** | **3.3 / 9.4** | 7459 |
| finished | mended | 3.1 / 7.4 | 7876 |
| finished | live | 4.7 / 27 | 6448 |
| finished | mended, turned by 0.3 degrees to see that the measure tells it | 5.0 / 11.5 | 7799 |

- The first row is what a person would see. Room and pose err together: a walk that has drifted has a room that has drifted with it. The third is what must not be done: a mended room under an unmended pose. **When the room is mended the pose has to be handed on mended too**,
  and what is seen jumps by as much: 49 mm at most on this walk. It should glide there within half a second.
- The colours of the room come from the same pictures, so the finished rows are somewhat flattered; the first has only pictures from before.
- By edges, each to the nearest of the picture that runs the same way, the first row has a median of 2.8 px and 55 % within 3. That measure is weak: a room laid 60 px aside still has 31 % within 3, and its 95 % is the edge of the search. Lean on the squares.
- **The lens's bend must be drawn.** Without it: 7.5 px / 22 off, 64 in the corner.

## How late may it be?

`late.py`, on the same walk of 5 minutes: some 250 pairs of frames for each delay, 400 points of the room in each. The phone turned with 8 deg/s at the median, 38 at 95 %, and went 5 cm/s / 20.

| ms late | left where it was | turned by the gyroscope | turned, and moved on as the camera went |
|---|---|---|---|
| 67 | 8.7 / 32 | 3.0 / 15 | 1.3 / 5.8 |
| 100 | 13 / 45 | 4.4 / 21 | 2.0 / 9.0 |
| 133 | 16 / 55 | 5.7 / 27 | 2.8 / 12 |
| 200 | 23 / 77 | 8.0 / 38 | 4.6 / 20 |
| 300 | 32 / 104 | 11 / 52 | 7.5 / 31 |
| 133, the quarter of the walk that turns most | 37 / 132 | 11 / 51 | 4.9 / 23 |

- **The gyroscope takes away two thirds.** What is left is that things near move otherwise than things far when the hand goes sideways: a finished picture cannot follow that, points can. That is the reason for way c.
- The last column takes the camera's speed over the 100 ms before the pose. With the live poses it is as good as with the mended ones.
- The gyroscope's axes and delay are fitted to this walk (0.04 degrees). A phone has them from its calibration, whose own error was 0.46 degrees in one file of that day, over a quarter of a second and more: worth making better first.

## The way back, tried

`serve.py` gives a recorded walk's pictures in at the camera's pace, lays the room over each, encodes it on the card and sends it to a page, which decodes it with WebCodecs. Each picture carries its number in squares, and the page reads it back from what it has drawn: of 983
read on the phone none was wrong. Times are from a picture's coming in on the PC.

On this PC, in Chrome without a window, 960x720, H.264: drawn after 27 ms / 31, of which 15 are the drawing and 1.5 the encoding.

On a Galaxy A12, a weak phone, in its Chrome, over Wi-Fi at 2.4 GHz through `adb reverse` (which costs something itself). Here the pictures were drawn before the run, for the card had other work; 15 ms are to be added for that. 20 s a run.

| what | Wi-Fi | sending | decoding | drawn on the page | **on the glass** |
|---|---|---|---|---|---|
| whole picture, 960x720 | 5 Mbit/s | 24 / 69 | 15 / 45 | 57 / 99 | **104 / 165** |
| the same again, 20 minutes later | 5 | 33 / 75 | 15 / 47 | 67 / 106 | 119 / 172 |
| the same with 10 Mbit/s going up | 5 | 32 / 91 | 15 / 41 | 65 / 126 | 114 / 189 |
| the same with 20 going up | 5 | 27 / 103 | 10 / 28 | 53 / 139 | 88 / 176 |
| whole picture, 640x480 | 2.1 | 19 / 65 | 12 / 17 | 48 / 90 | 96 / 152 |
| whole picture, HEVC | 5 | 31 / 65 | **45 / 86** | 90 / 126 | 139 / 201 |
| only how much the layer covers, 960x720 | 1.4 | 14 / 57 | 13 / 20 | 45 / 88 | 91 / 137 |

- **The promise.** The card's encoder does not write into the film's header that no picture comes out of turn. A decoder that misses it waits until its store is full: 202 ms in Chrome on the PC, 97 on the phone. `promise.py` writes it in; then
  decoding takes 0.5 ms and 15. An app that decodes such a film would meet the same.
- **More to do made the phone quicker**, not slower (the row with 20 Mbit/s up): it keeps its clock down when it has little to do. The tail over Wi-Fi grew. 30 Mbit/s up, as the A23's film has in a room, was not tried on this phone's Wi-Fi.
- **From the page to the glass a browser takes three beats of the screen**, 46 ms. It does not tell Android which picture is which: `glass.py` finds the lag after which most drawings have a picture on the glass within one beat (75 %, at other lags 43). The rest waited longer. An app that
  decodes onto its own surface saves some of that; how much was not measured.
- **FAF can take the drawing over**: `faf-cloud` draws the same room from the same poses some 1 px from where `draw.py` does, of 960, with this phone's bend and no worse at the rim than in the middle, without gaps, the depth 1 to 2 mm apart at the median, in 4.8 ms / 6.0 from asked to there on a quiet card (four pictures compared, 190 timed). The runs above are with `draw.py`.
- With two renders of another program on the card the drawing fell behind by seconds, until `serve.py` was taught to leave out what is late. **Whatever is drawn on the PC for the phone competes with the net that builds the room.**

**How many points can the phone draw?** `points.html`, a made-up room seen from its middle, 720x960, the same A12:

| points | 100 000 | 200 000 | 400 000 | 800 000 | 1 600 000 |
|---|---|---|---|---|---|
| ms until it is drawn | 15 / 16 | 22 / 24 | 36 / 37 | 63 / 66 | 116 / 118 |
| pictures a second on the screen | 60 | 60 | 60, some 30 | 30, some 20 | 12 |

A room has 1.7 to 2.8 million points 5 mm apart, 143 000 to 242 000 when one in 2 cm is kept: that is enough to say what is scanned.

**What it costs the phone.** The processor's share on the A12, of one of its eight cores: a page that does nothing 51 to 60 %, 200 000 points 30 times a second 118 to 148 %, the whole film shown 237 to 240 %, the layer over the page's own pictures 304 %, but there the page decodes two films,
the second in place of a camera. Most of it is the browser's own work; an app does with less. **What it costs the battery was not found out**: the current that Android tells was 226, 303 and 406 mA for the same page of points, 180 to 404 at rest, 354 and 404 for the film. That tells nothing apart.

## The ways compared

| | a: the PC sends the whole picture | b: the PC sends the layer | **c: the phone draws the cloud** | d: a map in a corner, or a second screen |
|---|---|---|---|---|
| what the person sees of the camera | 270 ms old and more: 2 degrees behind the hand at the usual speed, 10 at 95 % | the phone's own picture | the phone's own picture | the phone's own picture |
| the layer off the picture, beside the room's own 3.3 / 9.4 px | 0 | 4.4 / 21 to 5.7 / 27 (100 to 133 ms behind, as it was on the A12) | 2.0 / 9.0 to 2.8 / 12 | nothing to be off |
| Wi-Fi down | 5 Mbit/s | 1.4 | some 2 (worked out, not sent), and 3 MB for the whole room after a loss | 0.5 |
| Wi-Fi stutters | the person sees nothing move | the layer lags, turned | the layer stays, and drifts: 7.5 / 31 px after 300 ms | the map waits |
| the phone's work | decoding | decoding, one layer laid over | up to 240 000 points | little |
| the PC's card | drawing and encoding 30 times a second | the same | none | none |
| to build | a decoder in the app, a film in the protocol | that, and the turning | points over the picture in the app, a cloud and a pose in the protocol | **in the app already**; the host has to send it |

Wi-Fi up is 20 to 30 Mbit/s in all of them. The live feed that the guide's page takes would be 23 to 25 Mbit/s in a usual room, as each piece is sent some 30 times; one point of 12 at the same pace is 2.
Way a is what a screen that hangs on the wall may have; in the hand it is a picture that swims after one's hand, in a dark room, on a phone that is used to find the way.

## What looks right

`looks.py`, tried with the room as it was at each moment (`show.py`):

- **Veil**: what is scanned stays as it is, what is missing lies under a dim veil. One sees at once where to go, and what one looks at is untouched. In a dark room the veil is hard to tell from a dark corner.
- **Tint**: an even wash over what is scanned, a little stronger along its border. The calmest, and it can be seen in the dark; it changes the colours of what is done.
- **Net**: lines 10 cm apart on the surfaces, and a breath of tint. It looks best from 1 m on, and it shows that the PC has understood the shape; near by it is in the way, and it shows each px that it is off: a net wants way c.

The veil or the tint forgives 10 px, for they have no fine lines. New parts come in over 0.8 s. In the film of the tint the mean brightness never changes by more than 1.2 of 255 from one picture to the next.

**The flashes are no trouble in a room walk**: there the LEDs flash in every frame and the pictures are equally bright (neighbours differ by 0.2 % / 1.0, 3.4 at most, of 413). With a short and a long flash in turn, or with two phones, the phone's own picture would blink at 15 a second.
Then it must show only the bright ones: it knows them by their brightness, or the PC tells it. That blinking must not reach a screen that somebody holds before their eyes.

## Recommended, in steps

1. **A map in the corner, nothing new in the app.** The hosted screen turns the cloud of a `CLOUD` message in a small view (`StreamResults.kt`, `CloudView.kt`), and in a room none is sent. The builder thins the room to a point every 16 cm (at most 3650 in the five rooms at hand, the message takes 4000), the host hands it on once a second.
   To change: a way for the host to be given dots (`view.rs` only gives), a few lines in `scantool/build.py`. It tells whether anybody looks at the phone at all while they walk.
2. **The decoder on the PC gives a picture out when it is done.** 33 ms for everything that hangs on a pose. In `core/host/src/decode.rs`; the equality of live and replay is tested there and has to hold.
3. **Way c in the app**, first with the tint or the veil:
   - `HostedCamera2.kt`, `HostedPreview.kt`: the 640x480 picture goes to the screen as it comes, 30 a second. Today it is a .jpg, ten times a second.
   - A new view over it, OpenGL, with `CloudView.kt`'s way of drawing points (it takes 1.5 million of a saved scan); the lens's bend in the vertex shader, as in `page.html`; depth written first, then the cover, so that nothing shines through a wall.
   - `ImuRing.kt` has the gyroscope's samples, with a reader of its own for each who asks. To add: the turn from the pose's moment to the picture's.
   - `StreamProtocol.kt`, `StreamSession.kt`, `core/stream`, `docs/STREAM.md`: two optional messages. A pose: the frame's `ts_ns`, the turn and the place, how fast it goes. Pieces of the thinned cloud: a number, and the dots that replace it. A phone that does not list them gets none.
   - `HostedActivity.kt` and its layout: the picture as large as the screen.
   - The gyroscope's axes and delay: `imu_calib.json`, sent to the phone only where `/stream/open` asks for `calibration`.
   - **No new permission. No decoder**: the app has none today, only the encoder, and this way it needs none.
4. **Then what the first tries ask for**: the net; the room's own colours; gliding when the room is mended; a hint where to turn when what is missing is not in the picture.

Way b is worth another look only if the picture is to be more than points: FAF's own rendering, light and all, on the phone. Then with depth beside the cover, so that near and far move as they should.

**Heat.** The A23 streams at `moderate` to `severe` already (`../../docs/LATENCY.md`; the scans of one evening went from none to severe, the battery from 31.7 to 35.9 °C), and its encoder has not slowed down for it so far. What the drawing adds there is not known. So: 30 pictures a second and no more, points only for what is in view, and with `thermal` at severe
the layer goes over to the map of step 1 by itself: the scan comes first.

## What only a live try can tell

- Whether anybody looks at the phone while they walk, with the LEDs beside it, and which look they like.
- Heat: camera, encoder, Wi-Fi and drawing together on the A23, over five minutes. The A12 had no camera on and no encoder.
- How old the camera's own picture is on the glass in an app. Here it is worked out: 58 ms, and the screen.
- Whether the A23's camera gives the 640x480 picture 30 times a second beside the film and the full-size stills without the film suffering. Its copying ten times a second once did (`LATENCY.md`, experiment 1).
- What the jumps of the pose look like: at the start on the board, after a loss, when the room is mended.
- Wi-Fi with 30 Mbit/s going up and the cloud coming down, at the far end of the room.
- Another room. All of this was measured on one walk through one workshop; only the counts of points come from five.

## Built

On 2026-12-31, in the app and the host: the map (step 1), and way c with the veil and the tint (step 3). The veil is gone again: on a phone's screen nobody could tell it from a dark room. What is missing lies under an orange wash with a bright rim in its place. [`docs/HOSTED.md`](../../docs/HOSTED.md#the-room-over-the-picture) says what one sees, [`docs/STREAM.md`](../../docs/STREAM.md#pose-75) what goes
over the wire, [`docs/LATENCY.md`](../../docs/LATENCY.md#experiment-9-the-room-over-the-picture-2026-12-31) what it costs. **Nobody has walked with it**: the two phones it was tried on lay on a desk.

- **The model**: an engine on the PC draws the room from where the phone is, and the phone shows that in the place of the real one. It is the whole way back of this study, way b, with what way c taught: each picture says from where it was drawn and how
  far all in it is, so the phone lays it where it looks now, though it is 250 ms old. [`viewer/`](../../viewer/README.md#on-the-phones-screen) draws it. On the recorded walk it lay 7 px of 1440 beside the camera's picture at the median and did not lag
  ([LATENCY.md](../../docs/LATENCY.md#experiment-10-the-engines-model-on-the-phones-screen-2026-12-31)).
- **Does it lie right?** On the Galaxy M31 and the A12, lying still: discs put 2 m before the lens, 6 cm about the strongest corners of a frame of the phone's film (`trial.py marks`), then a picture of its screen. The discs' middles were 0.8 to 1.9 px from the corners at the median of
  four or five on the M31, in three goes, 1.7 of seven on the A12, 4 at the most, px of the film. So the camera's small picture and the film show the same, and the lens, the turning and the scaling are right, with the phone's own guess of its lens. What a disc covers is 7 px wider all round than
  it was put, 5 of them the dots' own size.
- **How far off while one moves?** The phone's own code (`RoomAhead`) given the recorded walk of 5 minutes, its live poses 133 ms late, against the live pose of the picture itself: 3.3 px at the median, 16 at 95 %; 100 ms late 2.5 and 12, 167 ms late 4.0 and 21. That is with the
  way known all along; with every hole and loss of that walk in it 4.1 and 32. Of that, taking the jumps out costs 0.1 and 1.5. Without a gyroscope, as on the A12: 11 and 45. The gyroscope's axes and delay were fitted to that walk; with the usual ones in their place, as before a
  calibration, 3.5 and 16. On the two phones a pose was moved on by 100 ms / 133 (M31) and 99 / 165 (A12).
- **Speeds over one frame, not three.** 14.2 px at 95 % with the speed since the frame before, 15.7 over two frames, 16.8 over three (133 ms late).
- **The room on its way**: 0.75 Mbit/s at the mean over that walk, a third of what was worked out above, for a piece whose dots hardly moved is not sent again.
- A dot of 2 cm drawn into a picture of 256x192, made soft and laid over the large one, is enough for both looks. The net would want more, and is not built.
- Which side of a thing was seen the dots know: from behind it hides what lies behind it and counts as missing.

## Trying it

```
gpy times.py CAPTURE...
gpy fit.py CAPTURE --way WAY.npz --tape FOLDER --live
gpy late.py CAPTURE --way WAY.npz --mended FOLDER/mended.npz --room FOLDER
gpy serve.py CAPTURE --way WAY.npz --tape FOLDER --from 100 --seconds 20        then http://127.0.0.1:8795/
gpy serve.py ... --way-back layer --bits 1500000                                only the layer, turned to the page's own picture
python trial.py tape TAPE walk.trial --from 38 ; easyscanner-probe hosted http://PHONE:8080 --lock --seconds 300 --trial walk.trial ; phone.py layer missing        a real phone draws it
gpy show.py CAPTURE --way WAY.npz --tape FOLDER --from 62 --seconds 14 --out FOLDER_THAT_IS_NOT_HERE
python -m pytest -q test_ar.py
```

`gpy` is a Python with torch for the card; `serve.py` also wants `av` and `aiohttp`, `glass.py` wants `websocket-client`, `show.py` a writer for the card's encoder (`gpukit`). WAY and FOLDER come from [`../room/record.py`](../room/README.md). For a phone: `adb reverse tcp:8795 tcp:8795`, and the same address in its browser. The server
listens on 127.0.0.1 and answers no other name, so nothing of the room goes onto the network by itself.

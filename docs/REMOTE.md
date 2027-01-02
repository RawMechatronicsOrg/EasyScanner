# The phone from the PC

Everything a person can do on the app's screens, done from a PC the phone is
attached to with adb: the app started, the hosted mode switched, the settings
changed, the guided scan's buttons pressed and its read-out read, the scans
listed, fetched and deleted. With it the PC is the development station: the
phone films, the engine runs on the PC (`easyscanner-host live`,
[STREAM.md](STREAM.md)), and nobody walks to the phone.

What stays a person's: the board and the light, moving the phone or the object,
switching the laser, a lock screen with a PIN, and allowing the PC's adb key
once.

`python android/tools/phone.py <command>`; Python 3.10, no packages. `--help`
lists every command.

| Command | Does |
|---|---|
| `phones` | The phones attached: number, serial, what each does |
| `status` | The screens, the hosted mode and its `/status`, the cameras, the scan |
| `up`, `down` | Wakes the phone, brings the app to the front, switches the hosted mode on and locks the camera; switches it off. `up --camera ID` picks the camera while the mode is off |
| `number N` | The phone's number, large on its screen |
| `lock [--exposure-ms N \| --iso N]`, `unlock`, `profile key=value …` | The hosted camera's exposure, ISO, focus, torch ([HOSTED.md](HOSTED.md#profile)) |
| `preview FILE.jpg`, `screen FILE.png` | What the hosted camera sees; what the phone shows |
| `layer model`, `layer missing`, `layer tint`, `layer off` | [What is scanned of a room, over the hosted screen's picture](HOSTED.md#the-room-over-the-picture), while a PC streams |
| `settings [key …]`, `set key=value …`, `board A2` | Every setting with what it takes; changes; the printed board |
| `open scan`, `scan state`, `scan press ACTION`, `scan wait STEP` | The phone's own guided scan, below |
| `scans list`, `scans pull NAME`, `scans delete NAME --yes` | The scans kept on the phone |
| `live [--build] [-- options]` | Streams the phone into the engine on this PC |
| `engine status`, `engine SCAN_START`, `engine end` | Drives that run |
| `config` | The engine's configuration of the phone's settings, JSON |
| `app install APK`, `app restart`, `app stop`, `grant` | The app itself; `grant` allows a new install the camera and notifications |

A command that would lose something asks for `--yes`: `scans delete`; the
buttons `discard`, `recalibrate`, `clear`, `forget_k` and `forget_plane`; and
`app install`, `restart` and `stop` while a scan, an unexported cloud, a
recording or a stream is open.

## Several phones

Each phone can have a number, 1 to 99 (`-p SERIAL number 2`, or on the phone
Settings → Hosted mode → Connection). It stands large on the hosted mode's
screen and over the scan screen's picture, so the phone in the hand and the
phone in a program are the same one. `-p 2` addresses it, `-p SERIAL` too, and
`-p all` runs a command on every phone at once; with one phone attached `-p`
may be left out. Two phones with one number are refused, not guessed between.

The number goes with the data: `device.phone_number` in the hosted mode's
`/status`, in a stream's `HELLO` and in `capture.json`.

Each phone's `live` run is a program of its own with a control port of its own,
8190 plus the number, so several run side by side (`live` and `engine` refuse
while two attached phones share a number, or have none):

```
python android/tools/phone.py -p all up
python android/tools/phone.py -p 1 live -- --max-long-side 960 --script none
python android/tools/phone.py -p 2 live -- --max-long-side 960 --script none
python android/tools/phone.py -p 1 live -- --strobe http://192.168.0.50 --iso 400   # LEDs and laser in step: strobe/README.md
python android/tools/phone.py -p 2 engine SCAN_START
```

Their frames are not synchronised by this: each phone exposes on its own clock,
and each run maps its phone's clock onto its own reference.

## The phone's own scan

`scan state` is what the scan screen says: its step (`board`, `focus`,
`camera`, `laser`, `setup`, `scan`, `done`; in expert mode `view`, `camera`,
`laser`, `scan`), its read-out, and the actions it has now, those not possible
yet in brackets. `scan press ACTION` does what a tap on that button does, and
answers with the state after it. An action's name is its button's string
without `act_`: `board_ok`, `focus_lock`, `check`, `start`, `pause`, `finish`,
`photo_now`, `new_scan`, …; the two that switch, whose label says how they
stand, are `laser` and `photos`. Beyond the panel's buttons there are `setup` and
`recalibrate` of the scan's bar and, in expert mode, `mode_view` … `mode_scan`.

Two differ from a tap. `start_scanning` leaves the scan's setup with the
settings as they are (`set volume_height_mm=120 laser_color=green` before it),
where the form knows only its presets; and `discard` and `recalibrate` do not
ask on the phone's screen, as the PC asked already. The buttons that open a
dialog are replaced: `board` for Change board, `scans pull` for Share PLY.

`scan state --json` adds the engine's status lines and every number of the
newest frame's result by name (`n_corners`, `reproj_rms`, `cloud_points`, …;
`FrameResult.H`).

## A live run

`live` switches the hosted mode on if it is off, locks the camera if it is not,
writes the phone's settings as the engine's configuration and starts
`easyscanner-host live` in WSL with `--control` and `--no-stdin`; what follows
`--` goes to it as it is ([android/README.md](../android/README.md#the-host-on-a-pc)).
It ends with `engine end`, `--seconds`, or the phone.

It also passes `--adjust live`: while the scan runs its frames are fitted to
each other on the PC, and the fitted cloud is written beside the engine's
([Fitting a scan's frames to each other](../android/README.md#fitting-a-scans-frames-to-each-other)).
`live -- --adjust off` leaves it out. With `live -- --boardless <file>` the scan
goes on where the board is out of sight
([Scanning on without the board](../android/README.md#scanning-on-without-the-board)).

`--control <port>` of `easyscanner-host live` listens on 127.0.0.1. A
connection sends one line and gets one line of JSON, `{"ok": …}` or
`{"error": "<text>"}`:

| Line | Answer |
|---|---|
| `status` | `capture_id`, `capture_dir`, `engine_dir`, `connected`, `over`; `last_second` (the counters of the stream's `HOST_STATUS` and the line `second` of `stream.jsonl`, whose latencies are `{"median", "p95"}`); `messages`, the engine's status lines; `numbers`, the newest result's by name; `adjust`, how the fit of the frames goes; `boardless`, with `--boardless`: where the last pose came from (`board`, `map` or `lost`), of how many points, how large the map is, whether the board must still be shown (`needs_board`), and `why` where nothing can be followed; more on [a walk with no board](#a-walk-with-no-board) |
| `end` | Ends the stream; the capture is finished |
| An engine command, `SCAN_START`, `EXPORT_PLY <file>`, … | The engine's own answer, once it has run |

Any program of this PC may connect: the port has no password. It answers one
line a connection, and refuses a line that is an HTTP request's, so a web page
in a browser runs nothing.

### Two phones: `pair`

`easyscanner-host pair` ([TWO_PHONES.md](TWO_PHONES.md)) has the same two ports. `status` answers `pair_id`, `capture_dir`;
`eyes.a` and `eyes.b`, each as `live`'s; `joint`, what both give together (`by` and `last`, whose poses; `apart_mm`, `apart_deg`; `points`; `adjust`, the fit; `problem`, why nothing is scanned, or `null`; `watch`, a warning that the phones or the laser moved, or `null`, and `mount`, its numbers); `strobe` (`state`, `problem`, `by`, `overlap_ms`);
`gone`, a list of `{"eye", "why"}`. An engine command goes to both and answers `{"ok": {"a": "…", "b": "…", "joint": "…"}}`,
without a phone whose stream is over; where one refuses, `{"error": "phone b: refused: …"}`. `GET /frame?eye=b` is b's
picture, `GET /cloud` the joint's.

### What it sees: `--view`

`--view <port>` of `easyscanner-host live` and `replay` gives programs of this
PC what the engine sees, on 127.0.0.1. A request whose `Host`
is another name gets `403`, so a web page cannot read the camera; and so does a
`POST` with an `Origin`, which every browser puts to one of a web page.

| Request | Answer |
|---|---|
| `GET /frame?after=<ts_ns>` | The newest frame later than that, at half its size; with `&full=1` as it is. A line of JSON (`ts_ns`, `w`, `h`, `full_range`: 0 to 255 or 16 to 235, `header`, `floats`), then so many `floats` (little-endian `f32`: the result's header and its layers, `core/engine/src/frame_out.rs`, in the full frame's pixels), then the picture in YUV 4:2:0, plane after plane |
| `GET /cloud?have=<n>` | `live` only: the cloud's preview, when it is not number `n`: a line of JSON (`cloud`, `dots`), then x, y, z in mm and the level of each dot, `f32` |

The other way, `live` only, a program gives what the phone shows on its own screen; the [Scan Tool](../scantool/README.md) does. All of these answer
`{"draws": …, "room", "pieces", "dots", "waiting"}`: whether the phone lays the room over its picture just now, and what the host has of it. A body that is
none gets `400` and changes nothing.

| Request | |
|---|---|
| `POST /cloud` | A map: x, y, z (mm, z up) and level (0 to 3) of at most 4000 dots, `f32`. It goes to the phone as a [`CLOUD`](STREAM.md#cloud-68), once, and from then on in place of the engine's own preview |
| `POST /room` | Pieces of the room: the payload of a [`ROOM`](STREAM.md#room-76). The host keeps the newest of each and sends them while the phone draws them |
| `POST /mend` | Where the tracker's way lies in that room just now: `{"room": n, "mended": n, "part": k, "by": […], "lens": {…}}`. `by`: three rows of four, what takes a point of the room (m, z up) to where the tracker has it (m), `null` where nobody knows yet where this part of the walk lies. `part`: as `/frame` has it, `null` with a board. `mended`: rises when the way was mended. `lens`: `width`, `height`, `fx`, `fy`, `cx`, `cy`, `dist` (five). With it each frame's pose goes to the phone as a [`POSE`](STREAM.md#pose-75) |

And a program that draws this room as the phone would see it gives a film of it: [the window's](../viewer/README.md#on-the-phones-screen), with `--phone`.

| Request | |
|---|---|
| `GET /eye?after=<ts_ns>` | Where the phone is: `{"film", "key", "ahead_ms", "view", "pose"}`. `film`: whether the phone shows such a film just now; nothing need be drawn else. `pose`: the newest [`POSE`](STREAM.md#pose-75) that went to it, `null` before there is one: `ts_ns`, `known`, `room`, `mended`, `turn`, `place`, `going`, `turning`, `lens` as in `/mend`. `ahead_ms`: so much later than that pose's frame a picture is seen, as the phone tells it, `null` while nobody knows. `view`: what its screen shows, `[left, top, right, bottom]` as parts of its camera's picture; a screen of another shape shows more than that picture, below 0 and above 1; `null` while it does not say. It answers as soon as there is a pose of another frame than `after`, or after a quarter of a second |
| `POST /picture` | One picture of the film, the payload of a [`PICTURE`](STREAM.md#picture-77): `{"film", "sent", "key"}`. It goes to the phone at once or, `sent` false, not at all: too many are on their way, or one before it is missing there. `key`: the next has to be a key picture |

`204` when there is nothing newer. Nothing is kept until somebody has asked
once. The guides on the PC and the [Scan Tool](../scantool/README.md) live on it.

With `--room` and a board the line of JSON of `/frame` has one more key, `down`: which way is down in the board's frame, `[x, y, z]`, a unit vector, for the board may hang on a wall.
It is there once the sensors tell.

### A walk with no board

With `--boardless <file> --room --no-board` ([android/README.md](../android/README.md#scanning-on-without-the-board))
the way is told in the frame of the first map: its zero is where the camera was when that began, its z points down.
After a loss the walk goes on in a new part, with a frame and a size by the laser of its own. The line of JSON of `/frame` then has three more keys:

| Key | Means |
|---|---|
| `part` | The number of the part the frame's pose is in: 0 is the first map, a later part has a higher one, also where all was begun anew, for the camera's clock went back or another laser plane was calibrated. Numbers may be left out |
| `down` | Which way is down in that part's frame, `[x, y, z]`, a unit vector; `null` where the sensors do not tell |
| `laid` | Every part whose place on the first map is known so far, `[{"part": k, "r": [[…], […], […]], "t": […]}]`: `x_map = r x_part + t`, mm. The whole list each time, so a reader who misses frames misses none. Poses are told in the first map's frame from then on. Today's tracker lays none: it stays empty |

In the result every told pose has `DETECTED` 1 and `POSE_FROM_MARKERS` 1, in whatever part; `DISTANCE` is how deep the
middle of the laser's line lies. Of the layers there is only the laser's line as it was found (`LASER_RAW`, 9), in a lit
frame without a pose too. A board that is in sight all the same is told of nowhere, but while it is calibrated on
(`PLANE_START`, `CALIB_START`): until that is over nothing is followed, and the result is the engine's own.

`boardless` in `status` has, beside the rest:

| Key | Means |
|---|---|
| `no_board` | `true`; `needs_board` is `false` |
| `ready` | The laser's plane is known and the sensors tell: the walk can begin. Else `why` says what is missing |
| `pose` | `map`: in the first map; `apart`: in a later part; `lost` |
| `part` | As above |
| `growing` | What the map in hand has and what it needs before it tells poses, `null` once it does: `points`, `points_needed`; `depths` told by the laser, `depths_needed`; how far the camera went aside, `aside_mm`, and about how far it must, `aside_needed_mm` (`null` until it is known how far off the scene is); in how many kept pictures in a row its size was right by the laser, `fits`, `fits_needed` |
| `line` | How many points of the laser's line the last lit frame had, without the green specks that are none of it |

## Over adb, not over the network

The hosted mode's HTTP has no password, which is why it runs only while someone
switched it on. Switching it on, and all the rest above, therefore did not
become another open port. The app answers adb through a content provider,
`content://com.rawmechatronics.easyscanner.remote`, which the manifest gives to
holders of `android.permission.DUMP` alone, and which checks that permission
again on every call. adb's shell holds it; an app from a store cannot. Who may
use adb, the phone's owner decides by allowing a PC's key.

```
adb shell content call --uri content://com.rawmechatronics.easyscanner.remote --method set --arg 'b64:<base64 of {"iso": 800}>'
```

answers `Result: Bundle[{b64=<base64 of {"ok": …} or {"error": …}>}]`. The
methods: `state`, `settings`, `set`, `board` (`paper`), `engine_config`,
`hosted` (`on`, `camera`), `layer` (`look`), `open` (`screen`), `act` (`action`), `scans`,
`delete_scan` (`name`). A setting is checked against the settings screens' own
XML: its type, its range, its choices; `set` stores all of what it is given or
nothing.

Android lets an app take the camera for a service only while the app is on the
screen, so `hosted` refuses when it is not; `phone.py` starts the app first.

Over Wi-Fi without a cable: `adb tcpip 5555` once over USB, then
`adb connect <phone>`. It lasts until the phone restarts.

## Code

Phone: `RemoteControl.kt` (the provider), `SettingRules.kt` (what a setting
takes), `MainActivity` (`remoteState`, `remoteAct`), `HostedActivity` (the
number). PC: `android/tools/phone.py`, `core/host/src/control.rs`. Tests:
`SettingRuleTest`, `FrameResultTest`, `control.rs`'s own. Run on a Galaxy A23
on 2026-12-25: the app from stopped to a locked camera in 14 s, a scan session
opened, photographed and discarded without a board in view, a live run with
engine commands. Not yet run with a board, nor with two phones.

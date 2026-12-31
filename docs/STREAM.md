# The live stream: `easyscanner.stream.v1`

A phone streams what its camera and its motion sensors give, as they give it,
to a PC on the same network that runs EasyScanner's engine, the program
`easyscanner-host`. The host reconstructs live and sends each frame's result
back, and the phone draws it over its picture. One TCP connection per phone
carries both directions. The host writes everything it receives as a capture
([CAPTURE.md](CAPTURE.md), mode `stream`), so a streamed run replays like a
recorded one.

The phone does only what only it can do: hold the camera on a profile, encode
the frames in hardware, read its sensors, take stills, show the picture. The
engine (`core/android/src/engine.rs`) is the same code on both machines: the
floats of a frame's result are the ones the phone's own engine would have
drawn.

**Status.** The protocol is implemented as a library on each side. On the
host, the Rust crate `easyscanner-stream` (`core/stream`): every message, the
framing and its limits, the `HELLO`s, the clock exchange and its fit, the
host's send queue, a connection's reading and writing threads, and an echo
host without an engine (the example `stream-echo`). On the phone,
`app/StreamProtocol.kt`, `app/StreamQueue.kt`, `app/StreamSession.kt`,
`app/HostedStream.kt` and `app/StreamClient.kt`, tested on the JVM. Both read
the same golden messages (`android/app/src/test/resources/stream/`, written
from this document alone by `android/tools/stream_fixtures.py`), and the
app's tests run the crate's echo host against the Kotlin side both ways
(`StreamCrossTest`).

The phone's hosted side is done: the routes `/stream/open` and
`/stream/close` with `capabilities.stream` and `status.stream`
(`app/HostedStreaming.kt`), the pairing of encoder outputs with capture
results on either timebase (`app/StreamPairing.kt`), the encoder's stream
mode (`FilmEncoder`), and the camera's stream side (`HostedCamera2`): fed
only while a host is connected, `KEY_FRAME` and the drop rule asking the
encoder for a sync frame, the IMU at the asked rate, stills taken with the
next frame on `STILL_REQUEST`, the app's keys in `STATUS`, `CALIBRATION`
kept when asked. It is tested on the JVM over HTTP and the loopback
interface with a fake camera and encoder, also against the echo host
(`HostedStreamTest`, `StreamPairingTest`, `StreamCrossTest`).

The phone draws what the host's engine makes. Hosted, the hosted screen
draws each `RESULT` over its preview, turns the `CLOUD` in a small view of
its own, and shows `MESSAGES` and `HOST_STATUS` in its lines
(`app/StreamResults.kt`, `StreamScreen`; `result_latency_ms` is measured to
the draw). Phone-led, the app's own scan screen runs with its engine on a PC
(Settings → Advanced → Engine): `app/RemoteEngine.kt` drives the host's
engine with `CONFIG` and `COMMAND` as `FrameProcessor` drives the phone's,
and the screen runs from `RESULT`, `MESSAGES`, `COMMAND_ANSWER`,
`STILL_REQUEST` and `CALIBRATION` as from its own engine; `app/PhoneLed.kt`
films the scan camera for it and connects (`RemoteEngineTest`,
`StreamResultsTest`, `StreamCrossTest` against the echo host).

The host's side is done: `easyscanner-host live` (hosted) and `serve`
(phone-led), `core/host/src/live.rs`, with the capture writer
(`stream_capture.rs`, `mp4.rs`), the live decoder (`decode.rs`) and the
engine thread. Tested on Linux against a phone made in Rust that streams the
engine's synthetic camera as libx264 access units over TCP, both ways, a
dropped connection each way (`host/tests/live_e2e.rs`): the poses sent back
0.40 mm rms from the truth, and the replay of the capture the host wrote is
the live run, frame for frame. Run against the app's Kotlin side too, both
ways (`LiveHostE2eTest`: `RemoteEngine` and `StreamClient` leading `serve`,
the hosted node's `HostedApi` and `HostedStreamer` led by `live`; the JVM on
Windows, the host in WSL, `android/tools/live-e2e.ps1`), with the same
synthetic film played in place of the camera and the encoder: the poses sent
back 0.40 mm rms from the truth, and the replay is the live run; CI runs it
on Linux (`.github/workflows/live-e2e.yml`). The camera and encoder side
(`HostedCamera2`, `FilmEncoder`, `PhoneLed`) and the screens run on a phone
only: first run there on 2026-12-21, a Galaxy A23 5G (Android 14) with the
host in WSL on the same LAN, both ways. Hosted over Wi-Fi, 601 frames of HEVC
1440x1080 at 30 a second sent, received and decoded, none dropped, no key
frame asked, every frame's exposure, duration and rolling-shutter skew from
its capture result; phone-led over USB (`adb reverse`), 2072 frames, all
decoded. Each time the replay of the capture was the live run. No board was
in view, so no pose, plane or scan has been checked on a phone yet
(`android/README.md`, Status).

Paths: `app/` is `android/app/src/main/java/com/rawmechatronics/easyscanner/`,
`core/` is `android/core/`. Code is cited by file and function, not by line.

## Who writes, who reads

| Message | Phone (Kotlin) | Host (Rust, `easyscanner-host`) | Engine (Rust) |
|---|---|---|---|
| `HELLO` | Sends its own, reads the host's | Sends its own, reads the phone's | |
| `FRAME`, `CODEC_CONFIG` | Sends: the encoder's output paired with each frame's capture result | Reads: the capture's film and sidecars; decodes for the engine | Processes the decoded frames |
| `IMU` | Sends: the sensors' samples | Reads: the capture's IMU files; hands them to the engine | Takes them before each frame |
| `CLOCK_PING`, `CLOCK_DONE` / `CLOCK_PONG` | Sends pings and finished exchanges; reads pongs | Answers each ping; writes each exchange to the capture | |
| `STATUS` / `HOST_STATUS` | Sends / reads | Reads / sends | |
| `STILL_REQUEST` / `STILL` | Reads, takes the still / sends it | Asks when the engine wants a photo / writes it, hands it to the engine | Asks for photos (`PHOTO_DUE`), takes them (`PHOTO_ADD`) |
| `CONFIG`, `COMMAND` / `COMMAND_ANSWER` | Sends from its screen / reads | Applies them to its engine / answers | Configured, runs commands, logs both |
| `RESULT` | Reads, draws | Sends | Makes the floats |
| `CLOUD` | Reads, draws | Sends | Makes the dots |
| `POSE`, `ROOM` | Reads, lays the room over its picture | Sends, while the phone draws it | The pose; the room is given to the host by who builds it ([REMOTE.md](REMOTE.md#what-it-sees---view)) |
| `PICTURE` | Reads, shows the engine's picture of the room | Sends, while the phone shows it | Passes on what a program of the PC draws ([REMOTE.md](REMOTE.md#what-it-sees---view)) |
| `MESSAGES` | Reads, shows | Sends | Makes the text |
| `CALIBRATION` | Reads, keeps the file | Sends | Saves the file |
| `KEY_FRAME` | Reads, asks the encoder | Sends | |
| `END` | Both | Both | |

## Two ways to connect

After the connection is up, both ways are the same protocol. They differ in
who opens the connection, who sends `HELLO` first, and where the stream's
settings come from.

1. **Hosted: the host connects to the phone.** The PC is the brain. The phone
   is in hosted mode ([HOSTED.md](HOSTED.md)); the host locks its camera over
   HTTP, opens the stream with `POST /stream/open`, and connects to the port
   the answer names. The host sends `HELLO` first. The host runs its engine
   with its own configuration; the phone sends no `CONFIG` and no `COMMAND`.
2. **Phone-led: the phone connects to the host.** The phone's own scan screen
   runs, with its engine on a PC instead of on the phone. The user gives the
   app the host's address (`<ip>:<port>`, port 8090 unless the host says
   another); the phone connects only to a host on the local network (the rule
   of a clock URL, [HOSTED.md](HOSTED.md#the-reference)). The phone sends
   `HELLO` first. The phone's screen drives the engine with `CONFIG` and
   `COMMAND`, as it drives its own (`FrameProcessor.configure`, `command`).

### Hosted: `capabilities.stream`

The hosted protocol stays version 1: these routes and keys are added to it,
as [HOSTED.md](HOSTED.md#transport) allows, and nothing in it changes.
`GET /capabilities` gains:

```json
"stream": {"version": 1, "schema": "easyscanner.stream.v1",
           "routes": ["POST /stream/open", "POST /stream/close"], "port": 8081,
           "video_timebase": "sensor", "imu": {"kinds": [1, 2, 3, 4], "max_hz": 500}, "clock": true},
"stream_refusal": null
```

`stream` is `null` on a phone that cannot stream, and `stream_refusal` says
why (no hardware encoder takes the sensor's aspect, no manual sensor). A phone
whose camera has `record_refusal` (Android 12, `realtime`) can still stream:
`video_timebase` is then `monotonic` ([below](#android-12-the-encoders-clock)).
`port`: Settings → Hosted mode → Connection → *Stream port*
(`node_stream_port`), default 8081; never the hosted port (the next one if it
is). `GET /status` gains `"stream": {"stream_id", "connected"}`, or `null`.
`clock`: `/stream/open` takes a `clock`; absent on an app from before it.

### Hosted: `POST /stream/open`

Opens the stream on a locked camera, as `/record/open` opens a recording.
Body, every key optional:

```json
{"fps": 30, "bitrate": null, "bitrate_mode": "vbr", "max_long_side": 1920, "key_frame_s": 1,
 "imu_hz": 200, "low_latency": true, "exposure_ns": null, "iso": null, "results": true,
 "calibration": false, "clock": null}
```

| Key | Meaning |
|---|---|
| `fps`, `bitrate`, `bitrate_mode`, `exposure_ns`, `iso`, `imu_hz` | Ranges and refusals as for [`/record/open`](HOSTED.md#post-recordopen). Defaults: `fps` 30, `bitrate` by the size the film gets: 20 000 000 at 1440x1080 and 30 fps, as many bits a pixel below it (8 888 888 at 960x720) down to 1 000 000, never more above it; `bitrate_mode` `vbr`, `exposure_ns` and `iso` the locked profile's, `imu_hz` 200 where the phone has a gyroscope or an accelerometer, else 0 |
| `max_long_side` | 160–4096, default 1920: the film is the largest size of the sensor's aspect the encoder takes at `fps`, no longer than this |
| `key_frame_s` | Whole seconds, 1–60, default 1 |
| `low_latency` | Default `true`: ask for `KEY_LOW_LATENCY` where the encoder has `FEATURE_LowLatency`, and on a Qualcomm encoder (`c2.qti.*`) for its own low-latency mode (`vendor.qti-ext-enc-low-latency.enable`) |
| `results` | Default `true`: the phone draws what the host makes; with `false` its `HELLO` does not accept `RESULT`, `CLOUD`, `POSE`, `ROOM` and `PICTURE` |
| `calibration` | Default `false`: the phone keeps the calibrations the host's engine saves (its `HELLO` accepts [`CALIBRATION`](#calibration-72)) only when asked. A host that configures its engine with settings of its own may solve what the phone's own engine would not |
| `clock` | The URL of another clock on the local network, answering as [HOSTED.md](HOSTED.md#the-reference)'s reference does: a [strobe](../strobe/README.md)'s. The phone exchanges times with it for as long as the stream is open, at the pace of [a recording's](HOSTED.md#the-exchanges), and sends the exchanges in its [`STATUS`](#status-7). The host's own clock exchange goes on beside it. Default `null`: none |
| `codec` | `hevc` or `avc`: that codec only. Default `null`: HEVC where an encoder takes the film, else AVC |
| `encoder_keys` | For experiments ([LATENCY.md](LATENCY.md)): `MediaFormat` keys the encoder is given after the stream's own, each an integer, or `null` to take one away, e.g. `{"latency": 1, "operating-rate": null}`. What the encoder took, and the vendor keys it offers, go to the phone's log (`adb logcat -s FilmEncoder`). Default none |

The phone sets up the encoder next to the stills on the locked profile,
starts the sensors, and listens on `port` for one host. The camera feeds the
encoder only while a host is connected. Answer `200`:

```json
{"stream_id": "5f1c2a9e0b7d", "port": 8081, "state": "listening",
 "video": {"encoder": "c2.exynos.hevc.encoder", "prepend_header_requested": true, "low_latency": false},
 "clocks": {"timestamp_source": "realtime", "video_timebase": "sensor", "boot_minus_mono_ns": 1234567890123},
 "camera": {"...": "the camera block, below"}, "imu": {"...": "the IMU header, below"}}
```

`stream_id`: 12 lower-case hex digits. `video`, `clocks`, `camera`, `imu`: as
in the phone's [`HELLO`](#hello-1-and-64).

| Status | Why |
|---|---|
| `400` | A bad body or value; `clock` not an [acceptable URL](HOSTED.md#the-reference) |
| `404` | The phone cannot stream (`stream` is `null`) |
| `502` | The `clock` did not answer |
| `409` | A stream is open already (its id in the text); a recording is open; a scan of the app's own is open; no locked profile; the exposure is only frozen ([`exposure_mode`](HOSTED.md#profile)) and `exposure_ns` or `iso` was sent; the locked exposure is longer than a frame and no `exposure_ns` was sent; `imu_hz` above 0 without a gyroscope or an accelerometer |
| `503` | The camera is not ready, or busy with another operation; no encoder takes the sensor's aspect at `fps` within `max_long_side`; the camera refuses video next to full-size stills; an exposure that is only frozen could not be metered anew, or does not fit a frame at `fps`; the stream port cannot be opened |

While a stream is open, `POST /lock`, `/profile`, `/unlock`, `/shots` and
`/record/open` are `409` (`a stream is open`); stills go through
[`STILL_REQUEST`](#still_request-69-and-still-8). A stream with no host
connected for 60 s is closed as `/stream/close` closes it.

### Hosted: `POST /stream/close`

Body `{"stream_id"}`, which may be left out. The phone stops taking frames,
sends what is queued, then `END`, shuts its side of the connection down and,
once the host has closed its side or 2 s have passed, closes it. The encoder
and the sensors stop, and the camera is the stills' alone again. `200` with
the last `STATUS`'s counters, read at the close, `"state": "closed"` and
`reason`, how it ended (`close`, `the host ended the stream: …`, `no host for
60.0 s`, `the node was stopped`); a stream that closed already is answered
as it ended. With no stream at all, `{"stream_id": null, "state": "closed"}`.
The phone's `END` for `/stream/close` has the reason `close`.

## The connection

- TCP, little-endian, `TCP_NODELAY` on both sides. The phone's socket send
  buffer is 256 KiB, so its queue, not the kernel, holds what waits.
- The side that opened the connection sends `HELLO` first, within 2 s; the
  other answers with its own `HELLO` at once. Nothing else goes before both.
  A `HELLO` that is missing, late, of another `stream_id` (hosted) or of an
  unknown `schema` ends the connection; a side that refuses says why in its
  own `HELLO` (`refused`) and closes. A `HELLO` is at most 64 KiB: the phone
  reads no more of a connection's first message, and the 2 s are for the
  whole of it, however slowly its bytes come. Hosted, at most 4 connections
  wait for their `HELLO` at once (the host's, its next one after a drop, and
  two to spare); one more is closed as it comes. A connection still waiting
  for its `HELLO` when the stream ends is closed with it.
- **One connection per stream.** A second connection for a stream that has
  one is refused, unless the first has been silent for 2 s: then the new one
  takes its place (a connection left half-open by a Wi-Fi drop does not lock
  the stream). A host takes several phones at once, one stream each.
- **Silence.** A connection that brings nothing for 5 s is lost. Neither side
  is ever silent that long while it works: the phone pings ten times a second
  and the host answers every ping.
- **Reconnecting.** The stream outlives a connection. Hosted: the host
  connects again with the same `stream_id`. Phone-led: the phone connects
  again with the same `stream_id`, once a second. The frames in between are
  lost, and the video starts again at the next key frame. The IMU samples of
  the gap are lost too: nothing is kept for a host that is not connected.
- **Giving up.** Both sides give a lost connection 60 s. Then the phone closes
  the stream (hosted: as `/stream/close` would, without `END`; phone-led: it
  stops and says so on its screen), and the host ends the stream's capture
  with `run.json` `stream.end` `lost`.
- **Ending.** A side that ends the stream on purpose sends `END` last and
  closes its side; the other reads to the end. A connection that ends without
  `END` was lost.

### Framing

Every message, both ways:

| Bytes | |
|---|---|
| 0–3 | `u32` `length`: the bytes after these four (the type and the payload) |
| 4 | `u8` `type` |
| 5 … | The payload, `length − 1` bytes |

A `length` of 0 ends the connection, and so does one over 16 MiB, except for
a `STILL`, which may be up to 256 MiB (the JPEG of a sensor of 50 to 200
megapixels at quality 95 can pass 16 MiB). A message of a type the reader
does not know is skipped by its length. JSON payloads are UTF-8, one
object, no byte-order mark. Binary fields are packed with no padding.

## Messages

Phone to host:

| Type | Name | Payload |
|---|---|---|
| 1 | `HELLO` | JSON |
| 2 | `FRAME` | `i64 pts_us`, `u32 flags`, `u32 r`, the frame's record (JSON, `r` bytes), the access unit |
| 3 | `CODEC_CONFIG` | The encoder's codec configuration |
| 4 | `IMU` | Records of 24 bytes |
| 5 | `CLOCK_PING` | `u32 seq`, `i64 t1_ns` |
| 6 | `CLOCK_DONE` | `u32 seq`, `i64 t1_ns`, `i64 t2_us`, `i64 t3_us`, `i64 t4_ns`, `u32 boot` |
| 7 | `STATUS` | JSON |
| 8 | `STILL` | `u32 j`, JSON (`j` bytes), the JPEG |
| 9 | `CONFIG` | JSON |
| 10 | `COMMAND` | JSON |
| 11 | `END` | JSON |

Host to phone:

| Type | Name | Payload |
|---|---|---|
| 64 | `HELLO` | JSON |
| 65 | `CLOCK_PONG` | `u32 seq`, `i64 t1_ns`, `i64 t2_us`, `i64 t3_us`, `u32 boot` |
| 66 | `KEY_FRAME` | Empty |
| 67 | `RESULT` | `i64 ts_ns`, `u32 header_len`, `f32` × n |
| 68 | `CLOUD` | `i64 ts_ns`, `u32 n`, records of 16 bytes |
| 69 | `STILL_REQUEST` | JSON |
| 70 | `COMMAND_ANSWER` | JSON |
| 71 | `MESSAGES` | JSON |
| 72 | `CALIBRATION` | JSON |
| 73 | `HOST_STATUS` | JSON |
| 74 | `END` | JSON |
| 75 | `POSE` | 140 bytes |
| 76 | `ROOM` | `u32 room`, `f32 side`, `f32 apart`, `u32 k`, `k` pieces |
| 77 | `PICTURE` | A head of 80 bytes, then one picture of an H.264 film |

Types 1–63 go from phone to host, 64–127 from host to phone. Reserved, not
specified: 12 (`DEPTH`, a depth frame) and 13 (`RAW_FRAME`, an unencoded
frame). 128–255 are for experiments and never in a release.

Types 1–7, 11, 64–66 and 74 are required of every phone and every host, each
for its direction. The others are optional: a side sends an optional type
only when the other's `HELLO` lists it in `accepts`.

### `HELLO` (1 and 64)

The phone's:

```json
{"schema": "easyscanner.stream.v1", "role": "phone", "stream_id": "5f1c2a9e0b7d",
 "app": "easyscanner", "app_version": "0.7.0+installed.20261221T1200Z",
 "accepts": [64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76],
 "device": {"platform": "android", "manufacturer": "samsung", "model": "SM-A236B", "sdk": 34},
 "video": {"encoder": "c2.exynos.hevc.encoder", "prepend_header_requested": true, "low_latency": false},
 "clocks": {"timestamp_source": "realtime", "video_timebase": "sensor", "boot_minus_mono_ns": 1234567890123},
 "camera": {"camera_id": "0", "timestamp_source": "realtime", "video_pts": "sensor_timestamp_us", "...": "..."},
 "imu": {"schema": "easyscanner.imu.v1", "clock": "boottime", "requested_hz": 200,
         "camera_timestamp_source": "realtime", "boot_minus_mono_ns": 1234567890123, "sensors": []},
 "engine_camera": {"id": "0", "guess": {"fx": 3125.0, "fy": 3125.0, "cx": 2040.0, "cy": 1530.0,
                   "dist": [0.0, 0.0, 0.0, 0.0, 0.0], "width": 4080, "height": 3060},
                   "focus_diopters": 2.22, "timestamp_source": "realtime"},
 "calibration": {"live_intrinsics.json": {"...": "..."}, "imu_calib.json": {"...": "..."}}}
```

| Key | Meaning |
|---|---|
| `schema` | `easyscanner.stream.v1` |
| `role` | `phone` |
| `stream_id` | Hosted: the id `/stream/open` gave. Phone-led: one the phone makes for the stream, 12 lower-case hex digits, kept across its reconnections |
| `app`, `app_version` | `easyscanner`, and its version as `/status` has it |
| `accepts` | The types the phone reads |
| `device` | As a capture's ([CAPTURE.md](CAPTURE.md#capturejson)) |
| `video` | What the camera block does not say: the encoder's name; `prepend_header_requested` (the encoder was given `KEY_PREPEND_HEADER_TO_SYNC_FRAMES`; whether it obeys is `STATUS`'s `prepend_header_seen`); `low_latency` (`KEY_LOW_LATENCY` was given, or the encoder took its vendor's low-latency mode) |
| `clocks` | `timestamp_source`; `video_timebase` (`sensor` or `monotonic`: the clock of `FRAME`'s `pts_us`); `boot_minus_mono_ns`, read when the stream opened |
| `camera` | The [camera block](HOSTED.md#camera-block) with the capture's additions ([CAPTURE.md](CAPTURE.md#capturejson)): codec, film size, frame rate, bitrate, key frame interval, exposure, focus, the app's calibration, the phone's geometry. `chunk_s` is `null`: the host cuts the chunks. `video_pts` agrees with `video_timebase` |
| `imu` | The `easyscanner.imu.v1` header the IMU files would have, without `chunk` and `dropped`; `null` without `imu_hz` |
| `engine_camera` | The `camera` section of the engine configuration the phone would give its own engine for this camera (`AppSettings.nativeConfig`): `id`, `guess` (the camera's own estimate of K as `CameraController.guess` makes it, at the active array; absent when it has none), `focus_diopters` (absent while autofocus runs), `timestamp_source`. A host gives its engine these as they are, so its K before calibration is the phone's |
| `calibration` | The phone's calibration files, by name, as JSON objects: `live_intrinsics.json`, `laser_plane.json`, `imu_calib.json`; a file the phone does not have is left out. Read for each connection: a host that started again gets the calibrations its engine saved before |

The host's:

```json
{"schema": "easyscanner.stream.v1", "role": "host", "stream_id": "5f1c2a9e0b7d",
 "app": "easyscanner-host", "app_version": "0.1.0",
 "accepts": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
 "engine": {"name": "easyscanner-core", "version": "0.1.0", "frame_out_header": 78},
 "clock": {"boot": 3735928559}, "capture_id": "20261221-130500-5f1c2a"}
```

| Key | Meaning |
|---|---|
| `role` | `host` |
| `stream_id` | Hosted: the id it connects for. Phone-led: the phone's, echoed |
| `accepts` | The types the host reads. A host that runs no engine leaves out 9 and 10 |
| `engine` | The engine it runs: `name`, `version`, `frame_out_header` (its result header's length); `null` when it runs none |
| `clock` | `boot`: a `u32` naming the host's reference clock, new each time the host program starts |
| `capture_id` | The capture it writes the stream into |
| `refused` | Only in a refusal: why; the host closes after it |

A phone that refuses (another `stream_id`, an unknown `schema`) answers a
`HELLO` with `role`, `schema` and `refused`, and closes.

### `FRAME` (2)

One encoded frame and its capture result.

| Offset | Field | |
|---|---|---|
| 0 | `i64 pts_us` | The encoder's presentation time, as it gave it, on `video_timebase` |
| 8 | `u32 flags` | Bit 0: a key frame. Other bits are 0; a reader ignores bits it does not know |
| 12 | `u32 r` | The record's length |
| 16 | `r` bytes | The frame's record: one object with the keys of a [sidecar record](HOSTED.md#video_nnnnjson), `ts_ns` first |
| 16 + r | the rest | The access unit, as the encoder gave it: Annex B, start codes included |

The phone pairs each encoder output with its frame's capture result before it
sends it: they reach the app on two threads, in either order. It pairs by
time, within a quarter of a frame interval: `pts_us · 1000` against `ts_ns`
on `sensor`, `pts_us · 1000 + boot_minus_mono_ns` against `ts_ns` on
`monotonic`. An output whose result has not come within 100 ms goes with a
record of `ts_ns` alone (from `pts_us`, corrected) and `null` for the rest,
as a sidecar lists such a frame. `ts_ns` is the frame's time; `pts_us` is
there to check the pairing.

FRAMEs go in the encoder's order, which is the order of exposure (no
B-frames). After a connection begins, and after the queue dropped frames, the
first FRAME is a key frame. `frame_number` rises by one from frame to frame of
the camera; a gap is a frame the phone did not send.

After the sidecar's keys the Android phone adds its own times, on the camera
clock (the clock of `ts_ns`, so they compare with it directly), to say where
a frame's delay goes on the phone:

| Key | When |
|---|---|
| `result_ns` | The frame's capture result reached the stream (the camera's thread called it); `null` when the output went without one |
| `encoded_ns` | The encoder's output reached the stream (`onOutputBufferAvailable` on the encoder's thread) |
| `queued_ns` | The two were paired and the `FRAME` queued: the later of the two, or the 100 ms wait's end |
| `sent_ns` | The writer took the `FRAME` for the socket, stamped just before it writes it, as a ping's `t1_ns`. It is the record's last key, and its value may have blanks before it (the room is left when the record is made); `null` if it never went |

From the end of the readout (`ts_ns + exposure_ns + skew_ns`) they cut the
phone's part into the image processor and the camera's result
(`result_ns`), the encoder (`encoded_ns`), the wait for the other half
(`queued_ns`) and the queue (`sent_ns`); the host's arrival time through the
clock fit gives the rest. A sidecar the host writes keeps them, as it keeps
the record as it came. A reader that does not know them ignores them.

### `CODEC_CONFIG` (3)

The encoder's codec-specific data (`BUFFER_FLAG_CODEC_CONFIG`): the
parameter sets, Annex B (VPS, SPS, PPS for HEVC; SPS, PPS for AVC). Sent at
the start of every connection before the first `FRAME`, and again whenever
the encoder gives a new one. A key frame that does not begin with the
parameter sets is decoded with the latest `CODEC_CONFIG` in front of it.

### `IMU` (4)

`n` records of 24 bytes, `n` = payload / 24 (a payload that is not a
multiple of 24 ends the connection): `i64 t_ns`, `u32 kind`, `f32 x`,
`f32 y`, `f32 z`, the records of [`easyscanner.imu.v1`](HOSTED.md#imu-files-easyscannerimuv1),
same kinds, units, axes and clock. The phone drains its sensors about every
20 ms and sends what came. Across the stream each kind is in time order; the
kinds come interleaved in batches.

### Clock: `CLOCK_PING` (5), `CLOCK_PONG` (65), `CLOCK_DONE` (6)

The exchange of [HOSTED.md](HOSTED.md#the-exchanges), run inside the
stream: the host is the reference.

- `CLOCK_PING`: `u32 seq` (from 0, one more each ping, wrapping),
  `i64 t1_ns`. The phone's writer stamps `t1_ns`, on the camera clock, just
  before it writes the ping to the socket. A ping goes ahead of everything
  waiting in the queue.
- `CLOCK_PONG`, 32 bytes: `u32 seq` and `i64 t1_ns` echoed; `i64 t2_us`, the
  reference clock once the whole ping was read; `i64 t3_us`, the reference
  clock just before the pong is written; `u32 boot`, as in the host's
  `HELLO`. The host answers from its reading thread at once, ahead of
  anything waiting to go to the phone.
- `CLOCK_DONE`, 40 bytes: `u32 seq`, `i64 t1_ns`, `i64 t2_us`, `i64 t3_us`,
  `i64 t4_ns` (the camera clock once the whole pong was read), `u32 boot`.
  The phone sends one for every pong that matches a ping of its own; a ping
  without a pong within 1 s is forgotten.

After both `HELLO`s, 20 pings 25 ms apart, then one every 100 ms until the
end. The host writes each `CLOCK_DONE` as an `x` line of `clock_NNNN.jsonl`
([HOSTED.md](HOSTED.md#clock_nnnnjsonl)), and fits offset and drift by the
lower envelope there: a ping that waited behind video in the phone's socket
has a long round trip and does not count, and a second in which every ping
waited is left out of the line ([CAPTURE.md](CAPTURE.md#clocks)). It is the
one fit of the host: `run.json`'s `clock` and the replay of the capture
report the same.

### `STATUS` (7)

JSON, about once a second. Times in ms are numbers and may have a fraction.
Counters run from the stream's open, across connections.

| Key | Meaning |
|---|---|
| `frames_encoded` | Frames the encoder gave while a host was connected |
| `frames_sent` | `FRAME`s written to the socket |
| `frames_dropped` | Frames dropped from the queue, or lost with a connection |
| `key_frames_asked` | Key frames asked of the encoder: for drops, and for the host's `KEY_FRAME` |
| `queue_ms` | Video waiting in the queue, by its frames' times |
| `bytes_sent` | Bytes written to the socket |
| `imu_dropped` | Samples lost to a full buffer since the open |
| `prepend_header_seen` | A key frame's own buffer began with the parameter sets |
| `boot_minus_mono_ns` | Read now, the tightest of three reads bracketed between two of the monotonic clock ([CAPTURE.md](CAPTURE.md#clocks)), so a preemption is not taken for a sleep. It does not move while the phone is awake |
| `stills_sent` | `STILL`s written, failed ones included |
| `results` | `RESULT`s received in the last second |
| `result_latency_ms` | Median over the last second, from a drawn `RESULT`'s `ts_ns` to when it was drawn, on the camera clock; `null` without results |
| `encoder_failure` | Why the video broke off; `null` |
| `video_color` | A hosted phone only, once its encoder has given its output format: the camera block's [`video_color`](CAPTURE.md#camerajson), which the phone's first `HELLO` could not have (the encoder is fed only after a host connects). Absent before; a later `HELLO` of the same stream (a reconnection) has it in `camera` |
| `device` | As `/status` has it: `battery_pct`, `charging`, `battery_temp_c`, `thermal` |
| `layer` | What the phone lays over its picture of the room that `ROOM` brings; `null` while it lays nothing. The host sends `POSE` and `ROOM` only while it is an object, and `PICTURE` only while its `film` is one. [Its keys](#layer) |
| `clock` | Only of a stream opened with a `clock`: `exchanges`, those made since the last `STATUS` (at most 100), each as a line of [`clock_NNNN.jsonl`](HOSTED.md#clock_nnnnjsonl); `failed`, how many failed since the open; `last_error`, why the last one did, `null` once one works again |

### `STILL_REQUEST` (69) and `STILL` (8)

The host asks for a full-resolution still; the phone takes it in one request
with the next frame that goes to the encoder, so the still and a `FRAME` have
the same `ts_ns`, as the app's own photo keyframes do.

`STILL_REQUEST`: `{"id": "p0007", "meta": {}}`. `id`: a letter or digit, then
up to 79 of `A-Z a-z 0-9 _ -`, chosen by the host. `meta`: any JSON value,
for the host; the phone does not send it back. At most 4 requests wait; one
more is answered at once with a `STILL` whose `error` is `busy`.

`STILL`: `u32 j`, then a JSON object of `j` bytes, then the JPEG (the rest;
none with an `error`). The object is a [`stills.jsonl` line](CAPTURE.md#stills-stillsjsonl-still_nnnnjpg)
without `n` and `file`, plus `error`: `id`, `ts_ns`, `w`, `h`, `bytes`,
`sha256`, `exposure_ns`, `iso`, `focus_diopters`, `physical_id`, `paired`,
`same_request` (`true`), `error` (`null`, or why the still failed; `ts_ns` is
then `null` when the exposure never happened). The JPEG is the camera's own:
sensor-native, no orientation tag, quality 95.

The phone queues a `STILL` after the `FRAME` of its exposure, and never drops
it. A 3–5 MB JPEG holds the link for a few hundred ms on a busy Wi-Fi; video
queued behind it may be dropped down to the next key frame. A still the camera
says nothing more about fails after 10 s plus twice its exposure. The phone
takes stills only when asked.

### `CONFIG` (9), `COMMAND` (10), `COMMAND_ANSWER` (70)

Phone-led only: the phone's screen drives the host's engine as it drives its
own.

- `CONFIG`: the engine's configuration, the JSON object
  `AppSettings.nativeConfig` makes. Sent after the `HELLO`s and whenever the
  phone's settings change. The host's engine applies it as given, in order
  with the frames.
- `COMMAND`: `{"seq": 12, "code": 8, "arg": null}`. `seq` rises by one from
  0; `code` an engine command (`engine::cmd`, `Cmd` in `app/NativeLib.kt`);
  `arg` its argument string, or `null`. The host runs it on its engine in
  order with the frames.
- `COMMAND_ANSWER`: `{"seq": 12, "code": 8, "answer": "scanning"}`: the
  engine's answer, or `refused: <why>`.

The host refuses `LOG_OPEN` and `LOG_CLOSE` (its log is its own), and
`PHOTO_ADD` and `PHOTO_FAILED` (it makes them itself from `STILL`). No path
from the phone is used as it is: the host runs each stream's engine on a
directory of its own, and every path in an argument becomes one inside it.
`PHOTOS_START`'s `dir` is a new directory there (the scan session is written
on the host); `EXPORT_PLY`'s file is a file there, of the same name;
`FORGET_INTRINSICS` and `FORGET_PLANE` delete the files there, and the host
then sends a `CALIBRATION` with `content` `null`.

### `END` (11 and 74)

`{"reason": ""}`: the sender ends the stream on purpose, and sends nothing
after it. The phone's: `/stream/close`, or the user stopped. The host's: it is
done; the phone then closes the stream as `/stream/close` would (hosted), or
stops streaming (phone-led).

### `KEY_FRAME` (66)

Empty. The host cannot decode the video: its decoder failed, or no key frame
came within 2 s of the `HELLO`s. The phone asks its encoder for a sync frame.
The host asks at most once a second.

### `RESULT` (67)

One processed frame's result, as the engine made it.

| Offset | Field | |
|---|---|---|
| 0 | `i64 ts_ns` | The frame's `ts_ns`, camera clock |
| 8 | `u32 header_len` | How many header floats follow: the host engine's `frame_out::h::LEN` (78 in app 0.6.0) |
| 12 | `f32` × n | The engine's per-frame `float[]`, unchanged: `header_len` header floats, then the layers. n = (payload − 12) / 4, at least `header_len` |

This is what `nativeProcess` writes into the phone's `float[]`
(`core/android/src/frame_out.rs`): a header read by slot index, then layers
`[kind, stride, count, data × stride·count]`, in pixels of the frame the host
processed (`FRAME_W` × `FRAME_H` in the header), sensor-native. The phone
scales them to its picture by `FRAME_W` and turns them as it turns its own.
Slots past `header_len` that the phone knows are not given (NaN); slots past
its own header it ignores; a layer of an unknown kind it skips by its
`stride · count`.

The header's one-shot events (`EVENTS`) are the host's business: it sends
`STILL_REQUEST`, `MESSAGES` and `CALIBRATION` for them. The phone may show
them; it acts on none.

A result reaches the phone 100–200 ms after its exposure: the phone draws the
newest it has over its live picture, and knows how old it is by `ts_ns`. It
draws none that needs more than 512 Ki floats (2 MiB).

### `CLOUD` (68)

The engine's live preview of the cloud: up to 4000 dots, one per voxel, in
the board frame ([SCAN_SESSION.md](SCAN_SESSION.md#units-and-frames)).

| Offset | Field | |
|---|---|---|
| 0 | `i64 ts_ns` | The frame at which the engine sampled it |
| 8 | `u32 n` | Dots |
| 12 | n × 16 bytes | `f32 x`, `f32 y`, `f32 z` (mm), `u8 level`, 3 zero bytes |

`level`: 0 pending (one viewpoint, too little evidence, or a conflict), 1
confirmed, 2 one viewpoint more, 3 two or more more (`scan_algo::voxel`,
the colours of android/README.md, "Voxel consensus"). A `CLOUD` replaces the
one before it whole; `n` 0 empties it. Sent when the engine samples its
preview anew, about every 10 frames. `RESULT` already has these dots
projected into the frame (layer kinds 13–16); `CLOUD` is for a view of its
own, turned freely. The phone draws none of more than 4000 dots.

In a room the dots are the map of it, thinned by who builds it (`POST /cloud`,
[REMOTE.md](REMOTE.md#what-it-sees---view)), about once a second and only
when something changed: level 3 what was seen well, 0 what was seen little, 1
an arrow where the phone is and looks.

### `POSE` (75)

Where a frame was taken from, in the room that `ROOM` brings: what the phone
needs to lay the room over its own picture. Sent right after the frame's
`RESULT`, while `STATUS` has a `layer`.

| Offset | Field | |
|---|---|---|
| 0 | `i64 ts_ns` | The frame's `ts_ns`, camera clock |
| 8 | `u32 flags` | Bit 0: the pose is known, `turn` to `unsure_mm` hold. Bit 1: the way goes on, but nobody knows yet where in the room this part of it lies. Bit 2: `gyro` and `gyro_ms` hold. A reader ignores bits it does not know |
| 12 | `u32 room` | The room's number: only pieces with the same go with this pose |
| 16 | `u32 mended` | Rises by one each time the way was mended and the pose moved with it by more than 3 mm or 0.1°: the picture is to glide there |
| 20 | `f32 turn[4]` | Camera to room, a unit quaternion `w, x, y, z`; the camera's axes are OpenCV's, in the picture as it is filmed |
| 36 | `f32 place[3]` | The camera's place, m, z up |
| 48 | `f32 going[3]` | How fast it goes, m/s, in the room |
| 60 | `f32 turning[3]` | How fast it turns, rad/s, about its own axes |
| 72 | `f32 unsure_mm` | How far off the place may be, 1 sigma |
| 76 | `u32 w`, `u32 h` | The size of the picture that the lens is of, px |
| 84 | `f32 fx`, `fy`, `cx`, `cy` | The lens, px, the middle of the first pixel at 0, 0 |
| 100 | `f32 dist[5]` | Its bend, OpenCV's `k1, k2, p1, p2, k3` |
| 120 | `f32 gyro[4]` | What takes a reading of the phone's gyroscope to the camera's axes, a unit quaternion `w, x, y, z` (`q_ci_wxyz` of `imu_calib.json`) |
| 136 | `f32 gyro_ms` | The sensors' clock has a frame's moment so much later than its `ts_ns` (`offset_ms` there) |

Everything that hangs on the PC's calibrations is in every `POSE`, so the
phone draws right whatever it has itself, and after a lost connection with
the first one. The pose is the tracker's own of that frame, moved by what
the builder of the room knows by then of the mended way: it is the
`pose` of [`/now`](LIVE_FEED.md#the-newest-frame), without the way round
through the builder. Speeds are those since the frame before.

A pose is 100 to 200 ms old when it comes. The phone moves it on to the
moment of the picture it lays the room over: it turns it by its gyroscope,
or by `turning` where it has none, and moves it by `going`.

### `ROOM` (76)

Pieces of the room, thinned to a dot every `apart` m or so. A piece comes
whole and takes the place of the one with its number.

| Offset | Field | |
|---|---|---|
| 0 | `u32 room` | The room's number. When it changes, everything before is forgotten |
| 4 | `f32 side` | What the bytes of a dot's place go over, m |
| 8 | `f32 apart` | How far apart the dots are, m |
| 12 | `u32 k` | Pieces |
| 16 | k pieces | Each: `i32 number`; `f32 low[3]`, its low corner, m, z up; `u32 n`; n dots of 8 bytes. n = 0 empties it |

A dot: `u8 x, y, z`, its place, `low + byte / 255 · side`; `u8 seen`, 255
where the surface was seen well, 0 where it was seen little; `u8` × 2, the
direction the surface looks, folded onto an octahedron as in
[LIVE_FEED.md](LIVE_FEED.md#the-cloud), in the room's axes; `u16` its colour,
red in the high 5 bits, green in 6, blue in 5.

The host keeps the newest of every piece and sends them a message at a time,
at most 8 KiB each but for a piece that alone has more. In turn go the piece
nearest to what the camera looks at and the one that has waited longest. A
new connection gets the whole room again. A usual room is 150 000 to 240 000
dots, 1.2 to 2 MB; on a recorded walk of 5½ minutes 0.75 Mbit/s went at the
mean. The phone keeps no more than it can draw. A piece that became empty while
the phone was away is told as empty when it is back: it may still have it.

### `PICTURE` (77)

The room as an engine draws it on the PC, seen from where the phone is: one
picture of an H.264 film, sent while `STATUS`'s `layer.film` is an object.

| Offset | Field | |
|---|---|---|
| 0 | `u32 head` | How many bytes this head has, 80: the film's begin behind it. It may grow |
| 4 | `u32 flags` | Bit 0: a key picture, which brings its parameter sets and needs none before it |
| 8 | `u32 number` | Counts up by one with each picture that is drawn, whether it goes or not. The film's pictures come in their order, and none is left out between two key pictures. A key picture whose number is not above the last one's begins another film |
| 12 | `i64 ts_ns` | The frame whose pose it goes back to, camera clock |
| 20 | `u32 room` | The room's number, as in `POSE` |
| 24 | `f32 turn[4]`, `f32 place[3]` | From where it is drawn, as in `POSE`: where the phone was expected to be when it is seen |
| 52 | `u32 w`, `u32 h` | The picture's size, px |
| 60 | `f32 fx`, `fy`, `cx`, `cy` | Its lens, which does not bend. It sees more than the phone's on every side |
| 76 | `f32 nearest` | m, see below |
| 80 | rest | One access unit, Annex B |

The film's frame is `w` wide and `h + h / 3` high. Below the picture lie, each
`w / 3` by `h / 3`, two grey ones: left, how much of the picture is covered by
what is scanned, white all of it; beside it, how far it is, `nearest / distance`,
white at `nearest`. BT.709, 16 to 235.

So the phone can show the picture from somewhere else than where it was drawn
from: it turns it by its own gyroscope to where it looks now, and by how far
things are it makes up for the hand's way. A picture that cannot go, because
more than 256 KiB of them are on their way already, does not wait: it is left
out, and so are those after it until who draws gives a key picture. A phone that
cannot go on by itself says so (`layer.film.key`).

### `MESSAGES` (71)

The engine's status lines, the JSON object `Engine::messages` returns
(`calib`, `plane`, `scan`, `photos`, `imu`, `intrinsics`, …), as the phone's
`FrameProcessor.Listener.onMessages` gets them from its own engine. Sent after
every `CONFIG` and `COMMAND`, and after a frame whose `EVENTS` has the flag
`MESSAGES` (1). The flags are `frame_out::ev`'s values. The phone shows none
longer than 64 KiB, nor one that is not a JSON object.

### `CALIBRATION` (72)

`{"name": "live_intrinsics.json", "content": {...}}`: a calibration the
host's engine saved, after a frame whose `EVENTS` has the flag
`INTRINSICS_SAVED` (2, `live_intrinsics.json`), `PLANE_SAVED` (4,
`laser_plane.json`) or `IMU_CALIB_SAVED` (16, `imu_calib.json`).
`content` is the file as the engine wrote it. The phone writes it into its
files directory, through a temporary name, as its own engine would have
saved it: the phone's next scan, on the phone or streamed, starts from it.
An `imu_calib.json` the host's engine solved on frames whose exposure was
known carries `mid_exposure_offset_ms` beside `offset_ms` (on sensor
timestamps): a phone whose frames come without their exposure uses
`offset_ms`, and neither engine solves or saves a calibration again for the
kind of its frames' times (android/README.md → Gyroscope).
`content` `null`: the host's engine deleted the file (`FORGET_INTRINSICS`,
`FORGET_PLANE`), and the phone deletes its own. A `CALIBRATION` without
`content` is neither, and one longer than 1 MiB is not kept: a calibration
file is a few kB.

`name` is one of the three names above, or the phone ignores the message:
it never writes a file of another name. The phone accepts `CALIBRATION`
always when phone-led (the engine is its own, run elsewhere), and hosted only
when `/stream/open` asked for it (`calibration`).

### `HOST_STATUS` (73)

JSON, about once a second, for the phone's screen and its log.

| Key | Meaning |
|---|---|
| `frames_received`, `frames_decoded`, `frames_processed` | Counters since the stream began |
| `latency_ms` | `{"arrival": {"median", "p95"}, "result": {"median", "p95"}}`: from exposure to the `FRAME`'s arrival, and to its `RESULT` being sent, over the last second, through the running clock fit; `null` before the fit holds |
| `engine_ms` | Median engine time per frame over the last second. Times in ms here are numbers and may have a fraction |
| `capture_id`, `writing` | The capture, and whether its files are being written |
| `room` | A room is being built of what the phone sees: there is something to lay over its picture, and only then the phone's screen has a button for it |
| `clock` | The fit so far: `rms_us`, `min_rtt_us` |

`latency_ms` is only as good as the clock fit. In WSL 2 on the dev box the
host's clock drifts against the phone's (its rate 1–6 % off, measured idle),
and the fit's rms was 18–29 ms against the JVM's phone side and 75–150 ms
against a phone: there `latency_ms`, `clock.rms_us` and the same figures in
`stream.jsonl` and `run.json` are not to be trusted. The phone's
`result_latency_ms` (`STATUS`), on its own camera clock, is.

### `layer`

What `STATUS` says of the [room laid over the picture](HOSTED.md#the-room-over-the-picture),
over the last second:

| Key | Meaning |
|---|---|
| `look` | `model`, `missing` or `tint` |
| `fps` | Pictures drawn |
| `draw_ms` | `{"median", "p95"}`: from the beginning of a picture's drawing until the graphics chip is done with it |
| `pose_ms` | `{"median", "p95"}`: from a `POSE`'s coming to its being drawn for the first time |
| `behind_ms` | `{"median", "p95"}`: from the moment of the pose to that of the picture it was moved on to |
| `picture_ms` | `{"median", "p95"}`: how old the camera's picture was when it was drawn, from its `ts_ns` |
| `dots`, `drawn`, `pieces` | Dots kept, dots drawn in the last picture, pieces kept |
| `shown` | What it shows: `room`, or why not: `waiting`, `lost`, `apart`, `old` |
| `left_out` | Pieces that did not find room on the phone (it keeps 800 000 dots): what they show is drawn as missing |
| `film` | Of the engine's pictures; `null` while the phone has no use for them: another look, or a decoder that does not take them. `key`: the next has to be a key picture; `fps`: how many different ones were drawn; `ahead_ms`: so much later than the frame its pose is of was the camera's picture it was shown with, the median; `view`: what the screen shows, `[left, top, right, bottom]` as parts of the camera's picture, below 0 and above 1 where the screen goes on beyond it; `way_ms`, `pose_ms`, `age_ms`, each `{"median", "p95"}`: until it was drawn, from its own coming, from that of its frame's `POSE`, and from the frame itself |

## Clocks

| Field | Clock |
|---|---|
| `FRAME` record `ts_ns`, `result_ns`, `encoded_ns`, `queued_ns`, `sent_ns`; `STILL` `ts_ns`, `RESULT`, `CLOUD`, `POSE` and `PICTURE` `ts_ns` | Camera clock |
| `FRAME` `pts_us` | `video_timebase`: the camera clock on `sensor`, `CLOCK_MONOTONIC` on `monotonic` |
| `IMU` `t_ns` | `CLOCK_BOOTTIME` |
| `CLOCK_*` `t1_ns`, `t4_ns` | Camera clock |
| `CLOCK_*` `t2_us`, `t3_us` | The host's reference clock: a monotonic counter in µs, named by `boot` |
| `boot_minus_mono_ns` | `elapsedRealtimeNanos − System.nanoTime()` |

The camera clock, the IMU clock and how one becomes the other are those of
[CAPTURE.md](CAPTURE.md#clocks). `boot_minus_mono_ns` in `STATUS` is read
again every second: if it moves by more than 1 ms, the phone slept, the host
says so, and the phone pairs `monotonic` frames with the new value.

## Android 12: the encoder's clock

Before Android 13 a camera that stamps `realtime` (`CLOCK_BOOTTIME`) hands
an encoder its frames on `CLOCK_MONOTONIC`, and nothing on the phone can
change it. The capture results stay on `CLOCK_BOOTTIME`. The two differ by the
time the phone has slept, which does not change while it is awake, and the
phone holds a wake lock while it streams.

The hosted recording refuses such a camera; the stream does not. The phone
says `video_timebase: "monotonic"`, pairs each output with its result by
`pts_us · 1000 + boot_minus_mono_ns` ([`FRAME`](#frame-2)), and sends the
result's `ts_ns`. The host times everything by `ts_ns`, so the capture it
writes is on the sensor's time and says `video_timebase: "sensor"`, like one
recorded on Android 13.

## Keeping the delay down

The phone:

- The encoder's thread never waits on the network: each output is copied
  into the send queue and handed back to the encoder at once. One writer
  thread writes the queue to the socket.
- When the queue holds more than 150 ms of video (by its frames' times), the
  frames waiting that are not key frames are dropped, and so are the oldest
  key frames while there is still more than 150 ms; the encoder is asked for
  a key frame, once per drop, and no video is queued until it comes (a frame
  that depends on a dropped one cannot be decoded). Everything else, `IMU`,
  clock messages, `STATUS`, `STILL`, is never dropped.
- A ping goes ahead of everything waiting.
- A connection that ends loses what was queued for it; its frames count as
  dropped.

The host:

- It answers pings on its reading thread, before anything waiting to go to
  the phone.
- At most one `RESULT`, one `CLOUD` and one `POSE` wait to be sent: a newer
  one replaces the one waiting. Everything else is never dropped.
- `ROOM` goes when nothing else waits, and no more than 32 KiB of it are on
  their way at once: the host notes how much of it went before each
  `CLOCK_PONG`, and the phone's `CLOCK_DONE` for that pong says that it has
  read all of that. So a pose never waits behind what the kernel's buffers
  would take, and the film's way up is left alone: 2 to 3 Mbit/s at most.
- `PICTURE`s go in their order and are never replaced, for each needs the one
  before it; past 256 KiB on their way, counted in the same manner, the next is not
  taken.

From the start of an exposure to its result on the phone at 30 fps, an
estimate to be measured: exposure, readout and the image processor 30–50 ms,
the hardware encoder 15–30 ms, Wi-Fi 5–20 ms for a frame of 50–150 KB,
decoding 3–8 ms (measured since: 13–16 for 1440x1080,
[LATENCY.md](LATENCY.md#the-hosts-decoder-2026-12-31)), the engine
10–30 ms, the result back 5–15 ms: about 70–150 ms. First measured on a
Galaxy A23 5G (HEVC 1440x1080, the host in WSL), as the phone's own age of a
result on its camera clock: 228 ms hosted over Wi-Fi (the ping to the phone
66–241 ms then), 222 ms phone-led over USB; the decoder held each frame an
interval longer then.

Where the phone's part goes, from the `FRAME` records' phone times
(`easyscanner-probe`, `phone_split_ms`; the A23 hosted over Wi-Fi, HEVC
20 Mbit/s at 30 fps, a locked 30 ms exposure with 20 ms of skew, 2026-12-21),
in ms after the end of the readout, median / p95:

| Stage | 1440x1080 | 960x720 |
|---|---|---|
| To the capture result | 41 / 95 | 37 / 88 |
| To the encoder's output | 98 / 109 | 66 / 77 |
| Waiting to be paired | 0 / 0 | 0 / 21 |
| Queued to written | 1 / 3 | 1 / 4 |
| Written to the first byte on the PC | 5 / 8 | 5 / 8 |
| Exposure start to arrival on the PC | 160 / 182 | 130 / 152 |

The encoder dominates, and its time scales with the picture. Asking it for
four times the frame rate (`KEY_OPERATING_RATE`, which this Qualcomm encoder
clocks itself by) brought the encoder's output to 73 / 82 and 56 / 63 ms;
asking it for Qualcomm's own low-latency mode
(`vendor.qti-ext-enc-low-latency.enable`) took 7–8 ms more off. The capture
results came in bursts, every 100 ms one 40–50 ms late and the next two
behind it, while the hosted preview's image was turned into NV21 on the
camera's thread; it is copied on a thread of its own since, and no output
waits for its result any more. The stream does all of this now: exposure to
arrival 126 / 140 ms at 1440x1080, 107 / 122 at 960x720, 98 / 113 at
640x480, of which 50 are the exposure and the skew. The measurements, the
method and what was tried and dropped (other encoder keys, AVC, intra
refresh, the session without the full-size stills) are in
[LATENCY.md](LATENCY.md).

## The capture the host writes

A host writes every stream it receives into a capture of
[CAPTURE.md](CAPTURE.md), `record.mode` `stream`, so every reader and the
replay work on a streamed run unchanged. One capture per stream: a
reconnection goes on in the same capture.

- **`capture.json`**, at the first `HELLO`: `device`, `camera` (with
  `video_pts` `sensor_timestamp_us` and the host's `chunk_s`), `imu` and the
  `calibration` names from the phone's `HELLO`; `clocks` with
  `video_timebase` `sensor`, the phone's `boot_minus_mono_ns`, and
  `reference` `{"kind": "stream", "boot"}`; `record` with `stream_id` and the
  phone's address; `source` with the `HELLO` and, hosted, the `/stream/open`
  answer.
- **`video_NNNN.mp4`**: the received access units put into MP4 without
  re-encoding, timed by their records' `ts_ns`: presentation time
  `ts_ns / 1000` µs, absolute, as `video_pts` `sensor_timestamp_us` says. A
  chunk begins with a key frame (with the
  latest `CODEC_CONFIG` where the key frame lacks the parameter sets) and ends
  at the first key frame at or after `chunk_s` of film (default 5 s), and at
  a lost connection. Frames before the first key frame of a connection cannot
  be decoded and are not written.
- **`video_NNNN.json`**: the records of the chunk's frames as they came, in
  the sidecar format, one per frame written.
- **`imu_NNNN.bin`**: the `IMU` records as they came. The header is the
  `HELLO`'s `imu` with `chunk`, and `dropped` from the latest `STATUS`.
- **`clock_NNNN.jsonl`**: each `CLOCK_DONE` as
  `{"k":"x","t1_ns","t2_us","t3_us","t4_ns","boot"}`.
- The film, IMU and clock series are cut together at each video chunk, so
  their numbers stay in step. When no chunk has been cut for `chunk_s` plus
  `key_frame_interval_s` of host time (the video stalled), the IMU and clock
  files are cut on their own.
- **`stills.jsonl`**, **`still_NNNN.jpg`**: each `STILL` that has a JPEG,
  of a `STILL_REQUEST` of the host's (one no request asked for is noted,
  and neither written nor given to the engine).
- **`calibration/`**: the `HELLO`'s files; **`calibration/close/`** the files
  the host's engine saved since, at the end.
- **`engine.jsonl`**: the host's engine's log (`src: "film"`), opened when
  the stream begins.
- **`stream.jsonl`**: a line a second, the host's own view: `t_host_us`,
  frames and bytes received, latency from exposure to arrival (median, p95),
  frames missing by `frame_number`, the phone's `queue_ms`, and each
  connection, reconnection and `KEY_FRAME` asked. With a
  [strobe](../strobe/README.md), a `strobe` line for each thing it did:
  `what` `measured` (`trim_us`), `not measured` (`why`), `flash` (the LEDs
  flash for another time from now on: `us`, one or two in turn, `by` what, and
  `of`, what the last pictures showed), `outshone` (`is`: the room gives more
  light than the flash, or no longer; the `flash_ns` of such frames is 0; not
  where the flash has one length that stays as it is), `shorter` (`us`: the two
  flashes it begins with, the short one shorter than `asked_us`, for the long one
  to be as many times as long as was asked for),
  `warning` or `running`; `lit`,
  whether the flash and not the room exposes the frames; and with `running`
  `period_ns` and the `laser`: the `ts_ns` of one frame it is on in, and that
  it is on in every `every`-th from there; `pulses` has the lengths each output
  takes in turn, and with more than one each frame's own is in `engine.jsonl`.
- **`run.json`**, at the end: the keys of [CAPTURE.md](CAPTURE.md#runjson)
  (`film` holds each connection's stretch of frames written;
  `boot_minus_mono_ns_end` is the last `STATUS`'s), and `stream`:
  `connections`, `frames_received`, `frames_written`, `frames_undecodable`,
  `last_status` (the phone's last `STATUS`), `boot_minus_mono_ns`
  (`{"min", "max"}` over every `STATUS`), `latency_ms`
  (`{"median", "p95"}` over the run), `clock` (`{"rms_us", "min_rtt_us"}`)
  and `end`: `end` (the phone's `END`), `host` (the host ended it) or `lost`.
  `outcome` is `done` when the stream ended with an `END` and every file was
  written.

Each numbered file and `run.json` is written as `.<name>.part` and renamed when
complete.

## The engine on the host

- The host decodes every `FRAME` (a frame needs the ones before it). Its
  engine takes the newest decoded frame whenever it is free, as the phone's
  takes the newest image: frames it skips are in the capture, not in
  `engine.jsonl`. The decoded frame is turned into full-range BT.601 4:2:0
  ([CAPTURE.md](CAPTURE.md#lossy-video-and-the-laser-stripe)), and may be
  scaled down; the engine scales its camera model with it.
- Before each frame, the engine gets every `IMU` sample of kinds 1 and 2
  received so far that it has not had, kind 1 first: as the phone hands its
  engine the samples drained right before a frame. Kinds 3 and 4 go into the
  capture only ([CAPTURE.md](CAPTURE.md#imu-imu_nnnnbin)).
- After each frame the host reads the result's `EVENTS`, then clears them
  (`clear_events`), as the phone's JNI call does; without it the flags stay
  set and `PHOTO_DUE` fires on every frame.
- After each frame: `RESULT`; `CLOUD` when the preview was sampled anew;
  `MESSAGES` for the flag `MESSAGES` (1); `STILL_REQUEST` for `PHOTO_DUE`
  (8); `CALIBRATION` for `INTRINSICS_SAVED` (2), `PLANE_SAVED` (4) and
  `IMU_CALIB_SAVED` (16).
- A `STILL` goes into the capture, then to the engine: its JPEG copied as
  `photos/.pending_<ts_ns>.jpg` of the engine's open session, and
  `PHOTO_ADD` `{"file", "ts", "w", "h"}`; a `STILL` with an `error` becomes
  `PHOTO_FAILED` with it.
- Each stream's engine runs on a directory of its own, outside the capture,
  holding at the start the `HELLO`'s calibration files and nothing else. The
  engine is new for the stream, and its log opens before any command or
  frame (`fresh`).
- Hosted, the host configures its engine itself: the board, the laser and the
  rest from its own settings; `camera` as the `HELLO`'s `engine_camera` has
  it; `imu.boot_minus_mono_ns` from its `clocks`. Phone-led, the phone's
  `CONFIG` is the configuration.

## Versioning

- `HELLO`'s `schema` names the version. A side that does not know it refuses
  the connection, saying so.
- Within version 1, either side may add message types and JSON keys (in a
  JSON payload, in `FRAME`'s record, in `STILL`'s object), and flag bits of
  `FRAME` and `POSE`. The fixed-size messages (`CLOCK_PING`, `CLOCK_PONG`,
  `CLOCK_DONE`, `POSE`) may grow at their end; a reader reads the fields it knows and ignores the rest.
  The messages that end in "the rest" (`FRAME`, `CODEC_CONFIG`, `IMU`,
  `STILL`, `RESULT`, `CLOUD`), and `ROOM`, keep their binary layout for all of version 1.
  `PICTURE` says how long its head is, and may grow there.
  A reader skips a type it does not know and ignores a key it does not know.
  A payload shorter than its fields ends the connection. Nothing is removed
  and nothing changes meaning: a change that would is version 2.
- Optional types go only to a side that `accepts` them.
- The engine's result changes inside the floats, not the message: a longer
  header is `header_len`, a new layer is a new kind. A phone and a host with
  engines of different versions still talk.
- `capabilities.stream.version` is 1. The hosted protocol's own
  `protocol_version` stays 1: the stream adds routes and keys to it, as it
  allows.

## Implementation notes

### Phone (Kotlin)

- **New, without Android classes, tested on the JVM** as `HostedRecording`
  is: `app/StreamProtocol.kt` (framing, every message both ways, the reader,
  the `HELLO`s), `app/StreamQueue.kt` (the send queue and its drop rule),
  `app/StreamSession.kt` (one stream across its connections: the `HELLO`s
  either way, the takeover, the writer, the ping and status beat, the
  `CLOCK_DONE`s, the `STILL_REQUEST`s that wait, the end),
  `app/HostedStream.kt` (the hosted side: listening, the idle close),
  `app/StreamClient.kt` (the phone-led side: connecting, again once a second,
  giving up), `app/StreamPairing.kt` (encoder outputs with capture results,
  on either timebase; `FrameResults` in `app/FilmVideo.kt` is the table of
  results it shares with the sidecars), `app/StreamUplink.kt` (the phone's
  half of a stream for both ways of connecting: the session, the pairing with
  its sleep update and the phone's times in each record, `FRAME` and
  `CODEC_CONFIG`, a `STILL` held behind its `FRAME`, the IMU drained every
  20 ms into `IMU` messages, the app's `STATUS` keys; `HostedStreamer` and
  `RemoteEngine` each hold one), `app/HostedStreaming.kt` (`HostedStreamer`:
  the routes' rules, the phone's `HELLO`, the feed, the stills asked for;
  `HostedStreamVideo`, the camera's stream side behind an interface). Done.
- **`HostedApi.handle`**: `POST /stream/open`, `/stream/close`;
  `capabilities.stream`, `stream_refusal`, `status.stream`; the `409`s while
  a stream is open. Done.
- **`HostedCamera2`**: `streamSide` beside `videoSide`: the encoder attached
  to the session, fed only while a host is connected; each film result to
  the pairing; a still taken in one request with the next frame that goes
  to the encoder (`TEMPLATE_VIDEO_SNAPSHOT`, the encoder among its targets)
  on `STILL_REQUEST`, paired by `StillPairing`. Done, not run on a phone.
- **`FilmEncoder`**: a mode (`stream`, `Live`) that hands each output
  (Annex B, with its key flag) and the codec configuration to the stream in
  place of `ChunkCutter`, sets `KEY_PREPEND_HEADER_TO_SYNC_FRAMES`,
  `KEY_PRIORITY` 0 and, where the codec has the feature, `KEY_LOW_LATENCY`
  (on a Qualcomm encoder its vendor low-latency mode),
  and asks for sync frames without waiting (`requestSyncFrame`). Done, not
  run on a phone.
- **`FilmFiles`**: one frame's record (`frameJson`) taken out of
  `sidecarJson`, so a `FRAME` and a sidecar carry the same text. Done.
- **`ImuSource.drain`** every 20 ms into `IMU` messages; `ImuFiles.header`
  for the `HELLO`'s `imu`. Done.
- **Drawing**: a `RESULT`'s floats go into a `FrameResult` of the
  `TripleBuffer`, as `nativeProcess`'s do (`StreamResults.fill`: the header
  slot by slot whatever `header_len`, slots the host lacks NaN, the layers up
  to the first that is not one), and `OverlayView` draws them, on the scan
  screen (phone-led) and over the hosted screen's picture (hosted), timing
  each to its draw for `result_latency_ms`. Hosted, `CLOUD` to a small
  `CloudView`, `MESSAGES` and `HOST_STATUS` to the screen's lines
  (`StreamScreen`); phone-led, `MESSAGES` to `onMessages`, and the phone
  accepts no `CLOUD` (the scan screen draws the cloud's dots from the
  results, as with its own engine). `CALIBRATION` goes into the files
  directory, for the three names only: hosted when the open asked for it,
  phone-led always. Done.
- **`HELLO`'s `engine_camera`**: what `AppSettings.nativeConfig` puts under
  `camera`; the hosted camera takes the guess from its own `CameraInfo`
  (`HostedCamera2.engineCamera`), and the locked profile's focus.
- **Phone-led**: `RemoteEngine`, a `ScanEngine` as `FrameProcessor` is
  (`configure`, `command` and its answer, the results), so `MainActivity`
  drives either engine; `PhoneLed` films the scan camera with the encoder in
  stream mode as a device capture's film, pairs each output with its capture
  result, sends the `HELLO` and connects with `StreamClient`; the host's
  address in Settings → Advanced → Engine. The phone acts on no `EVENTS` of a
  result: the guided flow's are made from `CALIBRATION` (the three `_SAVED`)
  and from `CALIB_STATE` turning to verified. A command without a connection,
  or whose connection is lost before its answer, is answered `refused: …` on
  the phone. A connection whose host's `HELLO` has another `clock.boot` or
  `capture_id` than the last one's is another program or capture: its engine
  is new, and the phone forgets its scan session and does the camera check
  and the laser plane again. Done, not run on a phone.

### Host (Rust, `easyscanner-host`)

- The crate `easyscanner-stream` (`core/stream`), done: framing and the
  messages, the `HELLO`s, the clock exchange and its fit, the send queue
  (pongs first; one `RESULT`, one `CLOUD` and one `POSE` at most waiting;
  `ROOM` last), what of a room goes next (`room.rs`), and per
  connection a reading thread that answers pings at once and a writing
  thread (`link.rs`).
- `core/host/src/live.rs`, done: the hosted client (`/status`,
  `/capabilities`, `/lock`, `GET /calibration`, `/stream/open`,
  `/stream/close` over HTTP, then the connection, again with the same
  `stream_id` once a second while it is lost; `easyscanner-host live`); the
  phone-led listener on port 8090, one stream per phone, the takeover
  (`easyscanner-host serve`). One stream across its connections is a
  `Stream`: an ingest thread takes every message in its order (the capture,
  the decoder, the engine's IMU and commands, `HOST_STATUS` and
  `stream.jsonl` once a second), the decoder's threads hand each frame on,
  an engine thread takes the newest.
- The capture writer of [above](#the-capture-the-host-writes), done
  (`stream_capture.rs`): MP4 written by a Rust muxer without re-encoding
  (`mp4.rs`, `annexb.rs`: `avcC` and `hvcC` from the parameter sets), the
  sidecars, the IMU and clock series cut with the film, the stills,
  `stream.jsonl`, `calibration/` and `close/`, `run.json`.
- The decoder, done (`decode.rs`): an `ffmpeg` child fed the access units
  through its standard input, in software; the colour conversion to
  full-range BT.601 I420 and the filters of the replay
  ([CAPTURE.md](CAPTURE.md#host-rust-easyscanner-host)), so a frame decoded
  live is the one the replay decodes from the capture. No hardware decoding.
- The engine thread, done: `easyscanner_engine::Engine`, a new one per
  stream on a directory of its own, its log opened with `LOG_OPEN` before
  anything else, driven as [above](#the-engine-on-the-host). Every path a
  phone's command carries is rewritten into that directory, and back in
  its `COMMAND_ANSWER` and in `MESSAGES`.
- Where this text leaves room, the host does this:
  - Phone-led, `record.address` is `tcp://<ip>:<port>`, the phone's end of
    its first connection: a phone-led phone serves no HTTP.
  - `serve` asks no phone who it is: anyone who can connect can stream
    to the PC and drive an engine on it. So it listens on the LAN address
    the PC reaches its network from (`--bind`, not every interface) and
    takes connections of the networks it is told (`--allow <ip>[/<n>]`,
    again for more; by default the network of the interface it listens
    on, every interface's when it listens on all), closing any other at
    once. FFmpeg reads the phone's bytes through its pipe alone
    (`-protocol_whitelist pipe`), one thread, no block of memory over
    256 MiB, and is not started for pictures an SPS says are larger than
    8192 on a side or 8K UHD's area.
  - Proposed, not in version 1: a pairing token in the phone-led `HELLO`.
    The host would print a short code when `serve` starts (or show it as
    a QR code); the user types or scans it into the app with the host's
    address; the phone's `HELLO` carries it as `pairing`, and a host that
    was given one refuses a `HELLO` without it. A key the phone does not
    send is ignored by a host that knows none, so it can be added within
    version 1 as `HELLO` keys are.
  - `serve` takes at most 8 streams at once and 3 from one address: a
    `HELLO` for one more is refused, the host's `HELLO` saying why. At most
    16 connections wait for their `HELLO`: one more is closed at once. A
    phone's whole `HELLO` must come within 2 s of its connection, however
    its bytes trickle in. An error of the listener (no file descriptor
    left) is waited out, and every stream is ended and written when
    `serve` stops.
  - Phone-led, a new stream is made while the phone's `HELLO` is answered:
    the capture and the engine exist before the host's `HELLO` names the
    capture, a stream that cannot be made is refused in that `HELLO`, and
    a second `HELLO` for the stream finds it (and is refused while the
    first connection is not silent, as any second connection is).
  - A hosted host takes the phone's calibration files from `GET
    /calibration`, byte for byte, where the phone serves them, else from
    the `HELLO`'s objects written as pretty JSON; the engine's folder
    starts with the same bytes as `calibration/`, so the replay starts as
    the live run did.
  - Hosted, the host's engine is configured with `--config` (the app's
    settings, JSON), the `HELLO`'s `engine_camera` filling the `camera`
    keys it does not give, and `imu.boot_minus_mono_ns` from `clocks`.
    The script runs the replay's steps; `PHOTOS_START`'s `dir` is
    `sessions/<capture_id>` in the engine's folder.
  - The engine gets a stream's commands, its configurations and the
    stills' `PHOTO_ADD` between frames, before the IMU samples and the next
    frame: what came while it worked on a frame goes before the next.
  - The units go to FFmpeg as a Matroska stream: the `avcC` or `hvcC` of
    the parameter sets as the track's `CodecPrivate`, then each unit as a
    block whose time is the unit's number. The demuxer hands each block to
    the decoder whole, as soon as its bytes are in, and no parser cuts the
    units anew; each decoded frame comes out with its unit's number, so a
    unit that gives no frame, or two, moves no other frame to another unit.
    A `FRAME` whose access unit starts no picture (no slice: nothing, or
    parameter sets or SEI alone; or slices of a picture begun in the unit
    before) is neither written into the film nor decoded, and noted;
    parameter sets alone are taken as a `CODEC_CONFIG`, and the rest of a
    picture asks for a `KEY_FRAME`. A frame comes out as soon as it is
    decoded and waits for no later unit (`host/tests/live_decode.rs`): some
    15 ms after its unit went in for the A23's 1440 x 1080
    ([LATENCY.md](LATENCY.md#the-hosts-decoder-2026-12-31)). Pictures of
    another size in the middle of a stream come out at their own size. A
    unit fed before the decoder's first key frame is not fed: the host asks
    for a `KEY_FRAME` instead.
  - `KEY_FRAME` is asked (at most once a second) when no key frame came
    within 2 s of the `HELLO`s, when a frame came before the connection's
    first key frame, when a unit fed gave no frame or the decoder logged an
    error, when the decoder gave no frame for 1 s though units came after
    (it is killed and starts again), and when the decoder died (it starts again at the next key
    frame). FFmpeg runs with `-loglevel level+info`, so each line of its
    log names its level: a line at `error`, `fatal` or `panic` is an
    error; a `warning` (a NAL unit skipped, a frame concealed) is logged
    and asks for nothing.
  - `HOST_STATUS` adds `decode_ms` (median and p95 from a `FRAME`'s
    arrival to its frame decoded), `frames_skipped` (decoded frames a newer
    one replaced before the engine took them), `frames_written`,
    `key_frames_asked`. `stream.jsonl`'s lines are of `k` `connected`,
    `reconnected`, `peer`, `lost`, `key_frame`, `second` (frames and bytes
    received, the arrival latency, frames missing, the phone's `queue_ms`,
    the decoder's and the engine's times, the frames processed) and `end`.
    `run.json`'s `stream` adds `frames_decoded`, `frames_processed`,
    `frames_skipped`, `frames_missing`, `key_frames_asked`,
    `result_latency_ms`, `decode_ms`, `engine_ms`.
  - Frames the phone sent after the host's `END` and before its side
    closed are written into the capture and given to the engine.
  - A phone's `CONFIG` is applied with the values that size the engine's
    memory held to ranges the app's settings stay in (`max_cloud_points`
    1 to 20 000 000, `calib_views` 4 to 1000, `plane_views` 3 to 1000,
    `board.squares_x` and `squares_y` 2 to 64), each change noted.
  - A connection is alive while anything comes on it, its pings
    included: one that only pings (the camera paused) is not taken over.
    Hosted, the first connection to the phone's stream port is tried for
    10 s, and a `stream_id` of `/stream/open` that is not 12 lower-case
    hex digits closes the stream at once. `serve` takes no `--config`: a
    phone-led engine's configuration is its phone's `CONFIG`.
  - What waits is bounded. For the phone: at most 64 pongs (the oldest
    gives way to a newer one) and 4096 other messages or 64 MiB; past
    them, or when nothing could be written to the phone for 5 s, it is
    taken not to read and its connection is lost. For the host's ingest:
    at most 30 `FRAME`s (more are dropped down to the next key frame,
    which is asked for; `run.json`'s `stream.frames_dropped`) and 512 MiB
    of messages in all (past it the connection is lost: what is not video
    is never dropped). For the decoder: 30 units (more, and it goes on
    from the next key frame). For the engine: the IMU samples of the last
    10 s, and 256 commands and configurations (one more `COMMAND` is
    answered `refused`). A decoded frame goes to the engine from the
    decoder's own thread, never through a queue.
  - What a phone's commands make in the engine's folder is counted: at
    most 64 exports (`EXPORT_PLY`) and 64 photo sessions (`PHOTOS_START`
    of a new `dir`) a stream; one more is answered `refused`. The disk
    that holds the captures keeps 512 MiB free: a chunk that would begin
    with less ends the stream (the host's `END` says why, `outcome`
    `failed`), a still is not written.
  - A `HELLO`'s `key_frame_interval_s` that is no time to wait for (a
    negative one, Android's "a key frame at the start only", or none) is
    taken as 1 s where the capture cuts the IMU and clock files of a
    stalled video. `--chunk-s` must be above 0.
  - When a thread of the host's own fails (its ingest or its engine
    panics), the stream ends: the host's `END` says why, and `run.json`'s
    `outcome` is `failed`.

### Engine (Rust)

- An accessor for the cloud's preview dots by level and a counter of when they
  were sampled, for `CLOUD` (they are kept in the engine's `preview` field and drawn as
  layers 13–16 today).
- The control log and `from` of [CAPTURE.md](CAPTURE.md#engine-rust-coreandroidsrcenginers).
- Nothing else: `process`, `imu_samples`, `configure`, `command`, `messages`
  and the result floats are used as they are.

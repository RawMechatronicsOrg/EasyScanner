# The capture: `easyscanner.capture.v1`

A capture is what a phone's sensors gave over a stretch of time, kept raw:
the film with one record per frame, the inertial samples, the stills, the
clock exchanges, the calibrations as they were at the start, and, where the
reconstruction engine ran, every input the engine got, in the order it got
them. It is the one input format of EasyScanner's engine apart from a live
camera. A phone writes it on its own; a host writes it from what a phone
serves or streams; the host program `easyscanner-host` replays it through the
same engine the phone runs.

A capture is not the result of a scan. The scan's result is the scan session,
[SCAN_SESSION.md](SCAN_SESSION.md). A capture is the input that a scan
session can be made from again.

**Status.** Partly implemented. The files a hosted recording has today
([HOSTED.md](HOSTED.md), app 0.6.0) are part of this format unchanged and are
implemented: `video_NNNN.mp4`, `video_NNNN.json`, `imu_NNNN.bin`,
`clock_NNNN.jsonl`, `run.json`. The phone writes `device` captures (Settings →
Keep raw data, `app/DeviceCapture.kt`, `app/CaptureFiles.kt`; tested on the
JVM, not yet run on a phone): `capture.json`, the film of the analysis stream
with its sidecars, `imu_NNNN.bin`, `stills.jsonl` with the `still_NNNN.jpg`
files, `calibration/` with `close/`, `run.json` with this format's keys, and
`engine.jsonl`, which the engine writes between `LOG_OPEN` and `LOG_CLOSE`. A
device capture opens and closes with its scan session, so its log is opened
on an engine that has run ([below](#the-engines-log-enginejsonl)). Not
written by the phone yet: the raw frames, clock files (the phone is given no
reference), and IMU kinds 3 and 4. `easyscanner-host` reads every file of a
capture and replays it (`easyscanner-host replay`, android/README.md, "The
host on a PC"), checked on synthetic device captures and on captures written
by the phone's own writers on the JVM; `easyscanner-host record` writes the
capture of a hosted recording (`capture.json`, the stills, `calibration/`
from `GET /calibration`, or `live_intrinsics.json` alone from a phone
without it), checked against a fake phone with and without the additions
within version 1; `easyscanner-host live` and `serve` write the captures of
a stream, checked against a phone made in Rust, their replays equal to the
live runs.

Paths: `app/` is `android/app/src/main/java/com/rawmechatronics/easyscanner/`,
`core/` is `android/core/`. Code is cited by file and function, not by line.
The live stream from a phone to a host is [STREAM.md](STREAM.md); a host
writes what it receives as a capture of this format.

## Who writes, who reads

Three programs touch a capture: the app on the phone (Kotlin), the host
program `easyscanner-host` on a PC (Rust), and the engine (Rust,
`core/engine/src/engine.rs`), which runs inside either of them. The engine
writes one file, `engine.jsonl`, on whichever machine runs it. The app or the
host writes the rest.

| File | `device`: the phone alone | `hosted`: a host fetches a hosted recording | `stream`: a host receives a stream | Read by |
|---|---|---|---|---|
| `capture.json` | app | host, from `/status`, `/capabilities` and the record answer | host, from the phone's `HELLO` | host; the app lists its own |
| `video_NNNN.mp4`, `video_NNNN.json` | app | app (fetched as they are) | host, from `FRAME` | host: decoder, then the engine |
| `imu_NNNN.bin` | app | app | host, from `IMU` | host: the engine, the clock checks |
| `clock_NNNN.jsonl` | app, when given a reference | app | host, from `CLOCK_DONE` | host: the clock fit |
| `run.json` | app | app | host | host |
| `stills.jsonl`, `still_NNNN.jpg` | app | host, from `/shots` | host, from `STILL` | host: the engine (`PHOTO_ADD`), reconstruction tools |
| `calibration/` | app | host, from `intrinsics` | host, from `HELLO` | host: the engine's files at the start of a replay |
| `engine.jsonl` | the engine on the phone | none | the engine on the host | host: replay |
| `yuv_NNNN.bin` | app (a debug option) | none | none | host: an exact replay |
| `stream.jsonl` | none | none | host | a person |

## Three ways a capture is made

`capture.json`'s `record.mode` says which.

- **`device`**: the phone records on its own, without a host: for a scan the
  app's own engine runs, or a plain recording. The app writes every file. The
  engine's log is there when the engine ran.
- **`hosted`**: a host drives the phone in hosted mode ([HOSTED.md](HOSTED.md))
  and fetches a recording's files into a folder. The host adds `capture.json`
  and, if it took stills, `stills.jsonl` and the `still_NNNN.jpg` files.
  **A hosted recording becomes a capture by files added to it, never by a
  file renamed or changed**: every file the phone served keeps its name and
  its bytes, and is read by the rules of [HOSTED.md](HOSTED.md). A folder that
  holds a hosted recording without a `capture.json` is a hosted recording, not
  a capture.
- **`stream`**: the phone streams to a host ([STREAM.md](STREAM.md)) and the
  host writes what it receives. The engine on the host writes its log beside
  it, so a live run on the host replays like a run on the phone.

## Layout

```
<capture_id>/
  capture.json          what the capture is: device, clocks, camera, IMU sensors, how it was recorded
  video_0001.mp4        the film, in chunks (HOSTED.md)
  video_0001.json       each chunk's sidecar: one record per frame (HOSTED.md)
  imu_0001.bin          easyscanner.imu.v1 (HOSTED.md)
  clock_0001.jsonl      exchanges with a clock reference (HOSTED.md)
  stills.jsonl          one row per still
  still_0001.jpg        the stills, sensor-native JPEG
  calibration/          the calibration files as they were at the open
    live_intrinsics.json
    laser_plane.json
    imu_calib.json
    close/              the same files as they were at the close, where they changed
  engine.jsonl          the engine's inputs: configuration, commands, every frame it processed
  yuv_0001.bin          raw frames as the engine got them (debug)
  stream.jsonl          the host's view of a stream, a line a second
  run.json              written last: what the capture came to
```

Every file is optional except `capture.json`. A capture without a film (stills
and IMU only) is a capture.

- `capture_id` is the folder's name: a letter or digit, then up to 79 of
  `A-Z a-z 0-9 _ -`. The app names a device capture after the scan session
  it is made beside: that session folder's name (the local time the session
  opened, `yyyyMMdd-HHmmss`, with `-2`, `-3`, … where a name was taken, e.g.
  `20261221-130500-2-2`), not the capture's own opening time. A hosted
  capture takes the `rec_id`. A host names a stream's capture as it likes.
  A reader takes `capture_id` and `record.session_id` only of this form (a
  replay makes folders by them): another `capture_id` is noted and read as
  the folder's name, another `session_id` noted and left out.
- On the phone, device captures are in
  `/sdcard/Android/data/com.rawmechatronics.easyscanner/files/captures/<capture_id>/`.
  A folder that exists is never written into.
- Numbered files (`video_`, `imu_`, `clock_`, `still_`, `yuv_`) are numbered
  from `0001`, at least four digits, each series on its own and without gaps.
  A reader notes a gap, and a number two files claim (`video_0001.mp4` and
  `video_00001.mp4`), of which it keeps the canonical name.
- A numbered file and `run.json` are written as `.<name>.part` and renamed
  when complete; a file with its final name never changes. `capture.json` is
  written once, the same way, at the open, and never changes either: what the
  capture came to is in `run.json`.
- `stills.jsonl`, `engine.jsonl` and `stream.jsonl` grow line by line under
  their final names. Every line ends with `\n`; a reader drops a last line
  without one (the writer died while writing it), and skips with a note a
  line that is not a JSON object (spoiled in the middle).
- Not part of the capture, and skipped by readers: names that begin with `.`
  (a file being written, the phone's own `.recording.json`), symbolic links
  (a capture's files are its own), and anything a reader does not know.
- A capture is complete when `run.json` is there and every numbered series
  it counts runs from `0001` up to that count. Without `run.json` the writer
  died; the complete files are still good. The stills are counted by their
  own lines: each line of `stills.jsonl` is written after its JPEG is in
  place, so a line always has its file. (A hosted capture's `run.json` is the
  phone's, which knows no stills, and its host may add stills after it.)

## Units and conventions

As in [HOSTED.md](HOSTED.md): units are in the key (`_ns`, `_us`, `_ms`, `_s`,
`_mm`, `_deg`, `_hz`); times in ns, µs and ms are integers, except a measured
duration a table calls a number (`ms` of an `engine.jsonl` frame, medians),
which may have a fraction; a measurement that is not a finite number is
`null`; `[w, h]` for sizes. Images are
sensor-native: rows and columns as the sensor reads them, never turned
(`sensor_orientation` says how to stand them up). Lengths in the board frame
are millimetres, in the frame of [SCAN_SESSION.md](SCAN_SESSION.md#units-and-frames).
Binary data is little-endian.

Readers ignore keys they do not know and line kinds (`k`) they do not know.

## Clocks

| Clock | What it is | Where it is used |
|---|---|---|
| Camera clock | The camera's `SENSOR_TIMESTAMP`, ns. `timestamp_source` `realtime`: `CLOCK_BOOTTIME`. `unknown`: on most phones `CLOCK_MONOTONIC` | Every `ts_ns`: sidecar records, stills, `engine.jsonl` frames, raw frames; `t1_ns` and `t4_ns` of the clock exchanges |
| IMU clock | `SensorEvent.timestamp`, ns, `CLOCK_BOOTTIME` | `t_ns` of the IMU records; `imu` of `engine.jsonl` frames |
| Video timebase | The clock of the MP4's presentation times: `sensor` (the camera clock) or `monotonic` (`CLOCK_MONOTONIC`) | Matching a decoded frame to its record |
| Reference clock | The host's monotonic clock, µs | `t2_us`, `t3_us` of the clock exchanges |
| Wall clock | UTC | `started_utc`, `ended_utc`: for a person, never for measuring |

`boot_minus_mono_ns` is `elapsedRealtimeNanos − System.nanoTime()`, read at
the open (a hosted capture takes it from the record answer's camera block, or
a stream's `clocks`) (three reads bracketed between two of the monotonic clock, the
tightest kept, so a preemption is not taken for a sleep). It changes only
while the phone sleeps; the app holds a wake lock while it records, and
`run.json` has the value read again at the close.

From one clock to another:

- **Camera to IMU.** `realtime`: the same clock, `t_imu = t_cam`. `unknown`:
  `t_imu = t_cam + boot_minus_mono_ns` on a phone that stamps
  `CLOCK_MONOTONIC`, which most do; check it on the data (the newest gyroscope
  sample at a frame's processing should be just after the frame). Either way
  a calibrated offset of a few ms remains: `imu_calib.json`'s `offset_ms`,
  `t_imu = t_cam + base + offset_ms·10⁶` ([SCAN_SESSION.md](SCAN_SESSION.md#imubin-imu_calibjson)).
- **Video to camera.** A frame's time is its sidecar record's `ts_ns`; the
  MP4's presentation times are only for matching
  ([below](#matching-a-decoded-frame-to-its-record)). With `video_timebase`
  `sensor` a presentation time is `ts_ns / 1000` µs. With `monotonic` it is
  `(ts_ns − boot_minus_mono_ns) / 1000` µs, to the few µs of the reads.
- **Camera to reference.** The lower-envelope fit of the exchanges in
  `clock_NNNN.jsonl`, by the formulas of [HOSTED.md](HOSTED.md#clock_nnnnjsonl):
  in each second of camera time (by the exchange's middle) the exchange with
  the least round trip, a least-squares line of their offsets, then the line
  again without those further from it than three times the median distance
  and 100 µs (a second in which every exchange waited, more one way than the
  other); with fewer than three seconds nothing is dropped. One fit per
  reference clock. 1–3 ms on a quiet LAN. The host has this one fit
  (`easyscanner_stream::clock::fit`): a stream's `run.json` (`stream.clock`),
  a hosted recording's summary and the replay of either capture report the
  same. Without clock files a capture has no reference, and everything in it
  is still on the phone's clocks.
- **A sleep.** When `run.json`'s `boot_minus_mono_ns_end` differs from
  `capture.json`'s by more than 1 ms, the phone slept: `unknown` camera times
  and `monotonic` video times cannot be joined to the IMU across the sleep.

## `capture.json`

Written once, at the open.

```json
{
  "schema": "easyscanner.capture.v1",
  "capture_id": "20261221-130500",
  "started_utc": "2026-12-21T12:05:00Z",
  "record": {
    "mode": "device",
    "writer": {"app": "easyscanner", "version": "0.7.0+installed.20261221T1200Z"},
    "chunk_s": 5, "fps": 30, "imu_hz": 200,
    "film": true, "stills": true, "engine_log": true, "yuv": false,
    "analysis_size": [1280, 960],
    "rec_id": null, "stream_id": null, "address": null,
    "session_id": "20261221-130500"
  },
  "device": {"platform": "android", "manufacturer": "samsung", "model": "SM-A236B", "sdk": 34,
             "app_version": "0.7.0+installed.20261221T1200Z"},
  "clocks": {"timestamp_source": "realtime", "video_timebase": "sensor",
             "boot_minus_mono_ns": 1234567890123, "reference": null},
  "camera": {"...": "the camera block of HOSTED.md, below"},
  "imu": {"requested_hz": 200, "sensors": [{"kind": 1, "name": "...", "vendor": "...", "resolution": 0.0011,
                                            "max_range": 34.9, "min_delay_us": 2500}]},
  "calibration": {"files": ["live_intrinsics.json", "laser_plane.json", "imu_calib.json"], "complete": true}
}
```

| Key | Meaning |
|---|---|
| `schema` | `easyscanner.capture.v1` |
| `capture_id` | The folder's name |
| `started_utc` | When the capture opened, `yyyy-MM-ddTHH:mm:ssZ` |
| `record` | How it was recorded, below |
| `device` | The phone, below |
| `clocks` | The clocks, below |
| `camera` | How the film and the stills are made: the [camera block](HOSTED.md#camera-block), with the additions below; `null` without a film |
| `imu` | `requested_hz` and `sensors` as an IMU file's header has them ([HOSTED.md](HOSTED.md#imu-files-easyscannerimuv1)); `null` without IMU files |
| `calibration` | `files`: the names in `calibration/`. `complete`: `true` when the writer knew every calibration file the phone held, so a name not listed is one the phone did not have; `false` when it knew only some (a hosted capture knows only `intrinsics`) |
| `source` | Optional, for the record: what the host got from the phone, as it got it. Hosted: `{"address", "status", "capabilities", "record"}`, the answers at the open. Stream: `{"address", "hello", "open"}`, the phone's `HELLO` and the `/stream/open` answer |

`record`:

| Key | Meaning |
|---|---|
| `mode` | `device`, `hosted` or `stream` |
| `writer` | Who wrote `capture.json`: `app` `easyscanner` or `easyscanner-host`, and its `version` |
| `chunk_s` | The film's, IMU's and clock's chunk length, s |
| `fps` | The frame rate asked for |
| `imu_hz` | The IMU rate asked for; 0 without IMU files |
| `film`, `stills`, `engine_log`, `yuv` | Booleans: what the capture may hold. `true` does not promise a file |
| `analysis_size` | `[w, h]` of the frames the phone's engine got at the open (device); `null` otherwise. A device capture holds the resolution governor for as long as it is open, so the size does not change |
| `rec_id` | Hosted: the recording's id. Else `null` |
| `stream_id` | Stream: the stream's id. Else `null` |
| `address` | Hosted and stream: the phone's address, `http://<ip>:<port>`. Else `null` |
| `session_id` | Device: the scan session made beside it ([SCAN_SESSION.md](SCAN_SESSION.md)), its folder's name, else `null`. A replay without a log names its scan's session so |
| `notes` | Sentences for a person: what the writer had to give up, e.g. `no stills: the camera refused four outputs`. Not to be parsed; `[]` when nothing |

`device`: `platform` (`android`; `ios` is reserved), `manufacturer` and
`model` (`Build.MANUFACTURER`, `Build.MODEL`), `sdk` (`Build.VERSION.SDK_INT`),
`app_version` (as `/status` has it), and `phone_number` (1–99) where the phone
has a number among several ([REMOTE.md](REMOTE.md#several-phones)); without one
the key is absent. Any other value the writer does not know is
`null`: a hosted v1 phone does not say its model.

`clocks`:

| Key | Meaning |
|---|---|
| `timestamp_source` | `realtime` or `unknown`, as the camera block's |
| `video_timebase` | `sensor` or `monotonic`: the clock of the MP4's presentation times. `null` without a film |
| `boot_minus_mono_ns` | Integer, read at the open; `null` when the writer could not read it (a hosted capture: take it from the IMU files' header) |
| `reference` | `null`: no clock files. `{"kind": "http", "url"}`: the phone asked a reference over HTTP ([HOSTED.md](HOSTED.md#clock)). `{"kind": "stream", "boot"}`: the exchanges ran in a stream, against the host whose `boot` this is ([STREAM.md](STREAM.md#clocks)) |

The camera block is the one of [HOSTED.md](HOSTED.md#camera-block), key for
key. Outside a hosted recording (a device capture, a stream's `HELLO`, a
stream capture) these keys may hold what a hosted v1 answer never holds; a
reader of captures types them so (a hosted v1 answer stays as HOSTED.md types
it):

| Key | Outside hosted v1 |
|---|---|
| `video_pts` | Also `monotonic_us`, with `video_timebase` `monotonic`. It always agrees with `clocks.video_timebase`, which is the one a reader uses |
| `exposure_ns`, `iso` | `null` when the film ran on auto exposure: each frame's own are in its record |
| `focus_diopters` | `null` when the focus was not locked (autofocus ran): each frame's own is in its record |
| `chunk_s` | `null` in a stream's `HELLO` (the host cuts the chunks); a number in every `capture.json` |
| `quality` | As in hosted v1: present with `bitrate_mode` `cq` |
| `video_color` | New: `{"range": "full" or "limited", "standard": "bt601", "bt709" or "bt2020"}`, as the encoder's output format says (`KEY_COLOR_RANGE`, `KEY_COLOR_STANDARD`); a value it does not give is `null`. Absent where the writer does not know it. A hosted stream's first `HELLO` does not have it: the encoder gives its format only once it is fed, after a host connects. The phone then sends it as `video_color` in `STATUS`, and a later `HELLO` of the stream (a reconnection) has it in `camera` |

Every other key keeps its hosted v1 type and meaning.

## Film: `video_NNNN.mp4`, `video_NNNN.json`

The film's chunks and their sidecars are those of a hosted recording,
[HOSTED.md](HOSTED.md#video_nnnnmp4): MP4 with one video track, no B-frames,
each chunk beginning with a key frame and decoding on its own, sensor-native,
and one record per frame in the sidecar, in the MP4's order. A device capture
and a host's stream capture write them the same way.

### Matching a decoded frame to its record

Frame *k* of a chunk, in decoding order, is record *k* of its sidecar: one
record per frame, in the same order. The presentation times check it: a
frame's time relative to the chunk's first frame equals its record's `ts_ns`
relative to the first record's, within a quarter of a frame interval
(`duration_ns / 4`, or `250 ms / fps`). A container or decoder that rebased
the times does not matter; one that dropped or repeated a frame shows here,
and the reader re-aligns by time. With `video_timebase` `monotonic` the
absolute presentation time is `(ts_ns − boot_minus_mono_ns) / 1000`; the
relative check is the same.

A record and a frame's time elsewhere (an `engine.jsonl` frame, a still) are
the same frame within the MP4's precision, 5 µs: a frame whose capture
result never came has the MP4's presentation time in its record, cut to µs
(and, through the monotonic timebase, a few µs off its sensor time).

A host that writes a stream's film times it from the records: presentation
time `ts_ns / 1000`, absolute, as `MediaMuxer` writes a phone's, so its
captures always say `sensor`.

### Android 12: the monotonic timebase

Before Android 13 a camera that stamps `realtime` hands an encoder its frames
on `CLOCK_MONOTONIC`, and Android offers no way to change it
(`OutputConfiguration.setTimestampBase` is Android 13). The hosted recording
of [HOSTED.md](HOSTED.md) refuses such phones (`record_refusal`), and keeps
doing so. A device capture does not refuse them: it writes the film as the
encoder gives it, says `video_timebase: "monotonic"`, and keeps the capture
results' `ts_ns` on the camera clock in the sidecars. The reader corrects by
`boot_minus_mono_ns`, as above. Nothing is lost: the sidecar's `ts_ns` is a
frame's time either way.

### What feeds the encoder in a device capture

The encoder's surface is in the same repeating request as the engine's
analysis stream, so every film frame has an analysis twin with the same
`ts_ns`, and every frame the engine processed once the film runs is in the
film (the engine skips some; the film skips none). The first frames of a
log may have no film twin: the log opens just before `PHOTOS_START`, and
the encoder joins only once the camera session is rebuilt with it, so one
to three frames are logged before the film's first frame. A replay skips
them and reports them as frames in no file. The film is the analysis stream's size: some HALs
cut the smaller streams of a session from a corner of the largest
(`CameraInfo.previewFor`), so no stream may be larger than the analysis one,
and a film of the same size is the same view. A replay then gives the engine
the decoded frame at its own size.

The encoder is a fourth output beside the preview, the analysis stream and
the JPEG reader, and Camera2 does not promise four. Where the camera refuses
the session with four, the JPEG reader gives way: the capture keeps its film
and has no stills (`record.stills` `false`, a line in `record.notes`), and the
scan session takes no photos, as when no still stream can be had
(`PHOTOS_OFF`). Where it refuses three with the encoder too, there is no
device capture with a film.

### Lossy video and the laser stripe

The laser stripe is found in the chroma: the detector takes `max − min` of
the RGB a pixel's YUV gives, in a hue window (`core/algo/src/laser.rs`). A
hardware encoder keeps 4:2:0 chroma, as the camera's YUV has it, but
quantises chroma harder than luma, and its deblocking smooths a stripe two or
three pixels wide: the stripe's centroid moves by a fraction of a pixel, and
its faint fringe falls under the detector's threshold. So:

- Film with `bitrate_mode` `cq` where the encoder has it; otherwise at least
  0.5 bit per pixel per frame (about 40 Mbit/s at 1920 × 1440 and 30 fps).
  HEVC where the phone has it.
- A replay from the film is close to the phone's run, not equal to it. A
  replay from [raw frames](#raw-frames-yuv_nnnnbin) is equal.
- To measure what the film costs, take a raw clip and the film of the same
  frames, run the stripe detector on both, and compare the centroids.

The colours: the camera's YUV, which the engine takes, is full-range BT.601
(JFIF). An encoder usually writes limited range, and BT.601 or BT.709. A
reader converts a decoded frame to full-range BT.601 4:2:0 before it hands it
to the engine, by the stream's own colour description where the bitstream has
one (its VUI), else by `camera.video_color`, else limited range and BT.709.

## IMU: `imu_NNNN.bin`

`easyscanner.imu.v1`, as [HOSTED.md](HOSTED.md#imu-files-easyscannerimuv1)
defines it, unchanged: the files of a series read in order are one stream,
each kind in time order, the kinds interleaved in batches. Every capture
writes the header keys of the `imu_NNNN.bin` column there; a device capture
may add `camera_id` and `camera_to_imu_base_ns` from the other column.

In a device capture whose engine ran, one listener feeds both: every sample
the engine was given is in the files, and the files may hold more. The
replay depends on it.

The engine is given kinds 1 and 2 only, on the phone, on a host and in a
replay. It writes every sample it is given into its scan session's `imu.bin`,
which [SCAN_SESSION.md](SCAN_SESSION.md#imubin-imu_calibjson) defines as
kinds 1 and 2; kinds 3 and 4 go into the capture's files alone.

## Clock exchanges: `clock_NNNN.jsonl`

As [HOSTED.md](HOSTED.md#clock_nnnnjsonl), unchanged: one `x` line per
exchange, `t1_ns` and `t4_ns` on the camera clock, `t2_us` and `t3_us` on the
reference clock, `boot` naming it. A device capture has them only when the app
was given a reference; a stream capture's come from the stream's own
exchanges, written by the host in the same lines.

## Stills: `stills.jsonl`, `still_NNNN.jpg`

`still_NNNN.jpg` is the camera's own JPEG, untouched: sensor-native, no
orientation tag, quality 95, with stabilisation and distortion correction off
where the camera allows. `stills.jsonl` has one line per still, appended after
its JPEG has its final name, in the order the stills were taken.

```json
{"n": 1, "file": "still_0001.jpg", "ts_ns": 218388412345678, "w": 4080, "h": 3060,
 "bytes": 3123456, "sha256": "9f2c…", "exposure_ns": 4000000, "iso": 200, "focus_diopters": 2.22,
 "physical_id": null, "paired": "timestamp", "same_request": true, "id": "p0007"}
```

| Key | Meaning |
|---|---|
| `n` | The still's number, from 1: `file` is `still_NNNN.jpg` with it |
| `file` | `still_NNNN.jpg` with `n`, beside `stills.jsonl`. A reader takes no other name: it reads one that is not of that form as the name `n` gives |
| `ts_ns` | The exposure's `SENSOR_TIMESTAMP`, camera clock: the key that joins a still to the film's frames, the engine's frames, the IMU and the poses |
| `w`, `h` | The JPEG's size |
| `bytes`, `sha256` | The file; `sha256` lower-case hex |
| `exposure_ns`, `iso`, `focus_diopters`, `physical_id` | The capture result's; `null` where it reported nothing |
| `paired` | How the JPEG was paired with its capture result: `timestamp` (both carried it) or `order` (a camera that does not stamp its JPEGs, with nothing to confuse) ([HOSTED.md](HOSTED.md#shot-record)); `null` when it is not known: an app before SensorHead step 5, whose still had no capture result within 300 ms (the app now pairs every still or fails it), or a hosted shot record of a phone from before its `paired` (HOSTED.md's shot record has it now: a hosted capture copies it) |
| `same_request` | `true`: taken in one request with the film's and the analysis stream's frame of the same `ts_ns`, as the app's photo keyframes are. `false`: taken on its own (a hosted shot, between stretches of film) |
| `id` | The name the still was asked for under: a hosted shot's `id`, a stream's `STILL_REQUEST` `id`; `null` when none |
| `intrinsics` | The app's [calibration](HOSTED.md#intrinsics) when it holds at the still's focus; absent otherwise |
| `shot` | Hosted captures: the [shot record](HOSTED.md#shot-record) as the phone gave it |

A still that failed has no line and no file.

## Calibration snapshot: `calibration/`

The calibration files the app keeps in its files directory, copied byte for
byte as they were at the open: `live_intrinsics.json` and `laser_plane.json`
(the formats of `core/algo/src/config.rs`, `IntrinsicsFile` and `PlaneFile`;
android/README.md, "Calibration notes") and `imu_calib.json`
([SCAN_SESSION.md](SCAN_SESSION.md#imubin-imu_calibjson)). A file the phone
did not have is absent. A replay starts the engine on a directory that holds
these files and nothing else, so it loads what the phone's engine had loaded.

`calibration/close/` holds the files whose contents differ at the close: the
engine saved a new calibration during the capture. A replay can compare what
it saved against them.

A hosted capture writes the files the phone serves at `GET /calibration`
([HOSTED.md](HOSTED.md#calibration-get-calibration)), byte for byte, each
checked against its `sha256`; `calibration.complete` is then `true`. A phone
without that route (`capabilities.calibration` absent) gives only
`live_intrinsics.json`, rebuilt from the `intrinsics` block of
`/capabilities` (its keys are the file's), and `complete` is `false`. A stream capture writes what the phone's `HELLO` carried.

## The engine's log: `engine.jsonl`

Everything the engine was given, in the order it was given it: its
configuration, its commands, and every frame it processed with the IMU
samples it had by then. With the film (or the raw frames), the IMU files,
the stills and `calibration/`, it lets a replay give a new engine the same
inputs in the same order.

The engine writes it itself, so the phone and the host write it alike. Two
engine commands (`engine::cmd`, `Cmd` in `app/NativeLib.kt`) open and close it:

| Code | Name | Arg | |
|---|---|---|---|
| 22 | `LOG_OPEN` | `{"path": "<capture>/engine.jsonl", "app_version": "<the driver's version>"}` | Opens the log; an existing file is refused. Answers `ok` or why not |
| 23 | `LOG_CLOSE` | none | Writes the `close` line and closes it |

Neither is logged.

**When it opens.** A log opened on a new engine, after `Engine::new` and
before any command or frame, is `fresh: true`; a configuration applied before
it is the `open` line's `config`. A host opens its engine's log so for every
stream. The phone opens a device capture's log when the scan session opens,
just before `PHOTOS_START`, on the scanner screen's engine, which has
usually run already (a device capture follows the session, not the screen,
and the screen's engine is not restarted for it): `fresh: false` with a
`calibration/` snapshot is the normal case of a device capture. Such an
engine held state the log does not (the board tracker's last position, the
gate's hysteresis, a calibration under way, the cloud): a replay starts a
new engine from the `calibration/` snapshot and the IMU samples up to the
`open` line's `imu`, which is the phone's state as far as the capture holds
it, and says that its comparison is approximate until the frames are as
logged. A log opened on an engine that had run, of a capture without a
`calibration/` snapshot, is for diagnosis only: a replay refuses it unless
told to go on.

One line per JSON object, in the order the engine ran it:

```
{"k":"open","engine":"easyscanner-core","engine_version":"0.1.0","app_version":"0.7.0","frame_out_header":78,"fresh":true,"config":null,"imu":{}}
{"k":"config","config":{...},"result":"ok"}
{"k":"cmd","code":8,"name":"SCAN_START","arg":null,"answer":"scanning","from":"app"}
{"k":"frame","ts_ns":218388412345678,"w":1280,"h":960,"src":"analysis","imu":{"1":218388420001234,"2":218388419876543},"ev":0,"ms":23.4,"check":{"corners":49,"gate":0,"points":12345}}
{"k":"frame","ts_ns":218388445679011,"w":1280,"h":960,"src":"film","meta":{"exposure_ns":4000000,"skew_ns":16500000,"duration_ns":33333333},"imu":{"1":218388453001234},"ev":0,"ms":24.1,"check":{"corners":49,"gate":0,"points":12407}}
{"k":"close","frames":5400}
```

| `k` | Keys |
|---|---|
| `open` | The first line. `engine`: `easyscanner-core`. `engine_version`: its crate version. `app_version`: the program that drives it. `frame_out_header`: the length of the per-frame result's header (`frame_out::h::LEN`). `fresh`: `true` when the engine had processed no frame and run no command before the log opened (configurations do not count: the last is `config`). `config`: the configuration in force, as the JSON object last applied; `null` when none was (the engine's defaults). `imu`: as a `frame` line's, the newest sample of each kind given before the log opened; `{}` when none |
| `config` | A configuration applied: `config`, the JSON object as given (`AppSettings.nativeConfig` on the phone); `result`: `ok`, or the error the engine answered |
| `cmd` | A command: `code` (`engine::cmd`), `name` (`SCAN_START`, …), `arg` (the argument string exactly as given, or `null`), `answer` (the string the engine answered), `from` (`app`: the phone's own UI; `phone`: a phone's `COMMAND` over a stream; `host`: the host itself) |
| `frame` | A processed frame. `ts_ns`: its sensor timestamp. `w`, `h`: the size the engine got. `src`: `analysis` (the camera's YUV, on the phone) or `film` (a decoded film frame, on a host). `meta`: what the engine was given of the frame's capture result (`Engine::process_with`; on the phone, `nativeProcess`: the frame's own result's values, or the newest result's when its own came after the frame, `FrameMetaStore`), only the values it was given: `exposure_ns` (`SENSOR_EXPOSURE_TIME`), `skew_ns` (`SENSOR_ROLLING_SHUTTER_SKEW`), `duration_ns` (`SENSOR_FRAME_DURATION`), and in a run with a [strobe](../strobe/README.md) `flash_at_ns` and `flash_ns` (the flash that lit the frame: from `ts_ns` to its middle, and its length, as the board was told for this very frame: it may differ from one frame to the next, and is absent where the board was told anew just then; the engine then takes the whole frame as seen at that moment and exposed that long; `flash_ns` 0 and no `flash_at_ns`: a flash came, but the room gave the frame more light, so it counts as exposed by the shutter) and `laser` (whether the laser was on in it; `false`: no stripe is looked for); absent when it was given none, as in every log written before there was any: such a frame ran on its sensor timestamp alone. `imu`: by kind (`"1"`, `"2"`, …), the `t_ns` of the newest sample of that kind given to the engine before this frame, over the whole run; a kind never given is absent. `ev`: the frame's event flags (`frame_out::ev`, the header's `EVENTS`), as the frame's result has them, before the driver clears them (`clear_events`). `ms`: the engine's time for it (`h::T_TOTAL_MS`). `check`: three header values to see a replay part ways: `corners` (`h::N_CORNERS`), `gate` (`h::GATE_REASON`), `points` (`h::CLOUD_RAW`). `solve`: present on the frame that took up the outcome of a camera calibration's solve, which runs on a thread of its own: `solved`, `rejected`, `holds` (a check held), `drifted` (a check failed). `error`: present instead of `ev`, `ms` and `check` when the engine failed on the frame, after it may have changed its state (a solve taken up) |
| `close` | The last line when the log was closed: `frames`, the frame lines written |

Frames the engine skipped (the phone takes the newest image when its thread is
free) have no line; they are still in the film.

### Replaying a log

1. Make an empty directory, copy `calibration/`'s files (not `close/`) into
   it, and create the engine on it, configured with the `open` line's
   `config` unless that is `null` (`Engine::with_config`: configured before
   it reads the files, so it reads them for the configured camera).
2. Hand the engine, kind 1 then kind 2, the samples of the IMU files of
   that kind with `t_ns` at most the `open` line's `imu` value for the kind:
   what the phone's engine had been given before the log opened, as far as
   the files hold it.
3. For each line, in order:
   - `config`: configure with its `config`.
   - `cmd`: run its `code` and `arg`, but every path in an argument becomes
     one inside the replay's directory: `PHOTOS_START`'s `dir` a new
     directory there (the same one for the same `dir`); `EXPORT_PLY`'s file
     a file of the same name there;
     `PHOTO_ADD`'s `file` a copy of the still whose `ts_ns` is the arg's
     `ts`, made as `photos/.pending_<ts>.jpg` in that session's directory
     (the engine moves it). Compare the answer.
   - `frame`: first hand the engine, kind 1 then kind 2, the samples of the
     IMU files of that kind with `t_ns` after the previous line's `imu` value
     for the kind (the `open` line's for the first frame; none: from the
     start) and at most this line's. Then process the frame of `ts_ns`: from
     the raw frames when they hold it, else the film's frame with that
     `ts_ns`, decoded, turned into full-range BT.601 4:2:0 and scaled to
     `w` × `h` (a device capture's film already has that size), with the
     line's `meta` and nothing when it has none (not the sidecar's record:
     the phone's engine may have been given the newest result's values
     instead, or none). Read the
     result's `EVENTS`, then clear them (`clear_events`), as the phone's JNI
     call does. Compare `ev` and `check`, or the failure where the line has
     `error`. A calibration solve's outcome is taken up at the frame whose
     line has `solve` and at no other: the replay's engine holds a finished
     solve until then (`Engine::hold_solves`, `release_solve`), and waits for
     the solve's thread before that frame.
4. A frame that is in no file is skipped and reported.

How exact it is:

- Same pixels, same inputs. From raw frames, the engine gets the bytes the
  phone's got. A stream capture's log has `src: "film"`: its replay decodes
  the same film, and gets the same pixels as the live run when it decodes and
  converts the same way.
- From the film of a device capture, the pixels differ
  ([lossy video](#lossy-video-and-the-laser-stripe)), and so do the results
  in detail.
- `fresh: false` ([above](#the-engines-log-enginejsonl)): started from the
  snapshot, not from what the phone's engine held; the first frames may
  differ, and the replay says from which frame on every one is as logged.
- The camera calibration is solved on a thread of its own and taken up at the
  first frame after it finishes (`calib.rs`), which on another machine would
  be another frame. The log names the frame (`solve`), and the replay takes
  the outcome up there, whatever it is, so its commands meanwhile get the
  answers the phone's did. A log of an engine before `solve` was logged says
  so only for an outcome saved or verified (`ev` `INTRINSICS_SAVED` or
  `INTRINSICS_VERIFIED`), and the replay takes those up there.

A replay that ran writes its own `engine.jsonl` elsewhere, never into the
capture.

## Raw frames: `yuv_NNNN.bin`

A debug option for short clips: the frames exactly as the engine got them.
At 1280 × 960 that is 1.8 MB a frame, 55 MB a second at 30 fps. A file holds
one clip: from the moment the option is switched on to its end, at most 10 s
or 2 GiB, whichever comes first.

| Bytes | |
|---|---|
| 0–7 | Magic `ESYUV01\n` |
| 8–11 | `u32` little-endian `n`, the header's length |
| 12 … 12+n | The header: UTF-8 JSON, padded with spaces so that `12 + n` is a multiple of 8 |
| then | Frames, each a 24-byte head and its planes, padded with zero bytes to a multiple of 8 |

A frame's head, little-endian: `i64 ts_ns`, `u32 width`, `u32 height`,
`u32 layout`, `u32 bytes` (the planes' length). `layout` 1 is I420: the Y
plane, `width` × `height` bytes, rows packed with no padding; then U and V,
each `width/2` × `height/2`. `width` and `height` are even. The writer repacks
the camera's planes (any row and pixel stride, planar or semi-planar) into
this, keeping every value: the replay builds a `YuvFrame` with
`uv_pixel_stride` 1. Each frame has its own head, so a size may change between
frames.

A reader skips, with a note, a file whose header is over 64 KiB or of
another `schema`, and a frame over 16384 pixels a side.

Header keys: `schema` (`easyscanner.yuv.v1`), `chunk` (the file's number),
`source` (`analysis`: the engine's stream), `camera_id`, `range` (`full`),
`standard` (`bt601`).

The frames are those the engine processed, in its order, so each has a
`frame` line in `engine.jsonl` when the log is open.

## `run.json`

Written at the close, last: the keys of a hosted recording's
[`run.json`](HOSTED.md#runjson), and what this format adds:

| Key | Meaning |
|---|---|
| `ended_utc`, `outcome`, `reason` | As in a hosted recording: `done`, or `failed` and why |
| `video_chunks`, `clock_chunks`, `imu_chunks`, `imu_samples`, `imu_dropped`, `film`, `physical_ids` | As in a hosted recording |
| `stills` | Stills written |
| `engine_frames` | `frame` lines in `engine.jsonl`; absent without a log |
| `yuv_chunks`, `yuv_frames` | Raw frame files and frames; absent without them |
| `boot_minus_mono_ns_end` | Read again at the close ([Clocks](#clocks)); a reader notes a sleep when it differs from the open's by more than 1 ms |
| `stream` | Stream captures: what the host saw, [STREAM.md](STREAM.md#the-capture-the-host-writes) |
| `notes` | Sentences for a person, as `record.notes`: what the writer had to give up by the close. Written when there is something to say; a reader prints them and the `record.notes` |

In a hosted capture `run.json` is the phone's, as fetched.

## Reserved: several cameras, depth

For later versions, not specified here. A v1 reader ignores them.

- **Several cameras at once.** The top-level film, sidecars and stills stay
  the primary camera's, so a v1 reader reads a capture of several cameras as
  one of the primary camera. Each other camera stream has a folder
  `cameras/<key>/` with the same files, where `<key>` is its Camera2 id, or
  `<camera_id>.<physical_id>` for one lens of a logical camera.
  `capture.json`'s key `cameras` is reserved for their blocks, and a sidecar
  record's key `camera` for the key of the camera it belongs to.
- **Depth** (LiDAR on an iPhone, a phone's ToF sensor). The folder `depth/`,
  files `depth_NNNN.bin` with sidecars `depth_NNNN.json`, and the key `depth`
  of `capture.json` are reserved.
- **iOS.** `device.platform` `ios`, and the clock names an iPhone needs for
  `timestamp_source`, are reserved.

## Versioning

- `capture.json`'s `schema` names the version. A reader refuses a schema it
  does not know.
- Within version 1 a writer may add keys, line kinds, files and folders; it
  never removes a key or changes what one means. A reader ignores what it
  does not know. A change that would break a reader is version 2.
- The files taken from a hosted recording follow [HOSTED.md](HOSTED.md), and
  `imu_NNNN.bin` follows `easyscanner.imu.v1`: this format does not change
  them. Their own versions move on their own.
- `engine.jsonl`'s frames carry what the engine got, not what it computed: a
  newer engine replays an older log. The `open` line's `frame_out_header`
  says how long that engine's result header was.

## Implementation notes

### Phone (Kotlin)

- **The film.** `FilmEncoder`, `ChunkCutter`, `FilmSidecars` and `FilmFiles`
  (`cameraJson`, `sidecarJson`, `runJson`, `publish`) write a device capture's
  film as they write a hosted recording's. `CameraController` adds the
  encoder's surface to the session beside the preview, the analysis stream
  and the JPEG reader, sets a capture callback on the repeating request for
  the sidecar records (today it keeps only `Image.timestamp`), and locks the
  `ResolutionGovernor` while a capture is open. The encoder is set up at the
  analysis size; a session refused with four outputs is built again without
  the JPEG reader ([above](#what-feeds-the-encoder-in-a-device-capture)).
  Without `setTimestampBase` (Android 12) it writes
  `video_timebase: "monotonic"` instead of refusing.
- **New:** `CaptureFiles` beside `FilmFiles`: `capture.json`, a `stills.jsonl`
  line, the folder name; `app/YuvClips.kt` for the raw frames.
- **IMU.** One `ImuSource` drain feeds the engine (`FrameProcessor`, kinds 1
  and 2) and the capture's `ImuChunks` (every kind): a sink that hands each
  batch to both.
- **Clock.** `ClockLog` and `ClockLogger` when a reference URL is set.
- **Stills.** The photo keyframe path (`MainActivity`, `StillPairing`)
  writes the JPEG as `still_NNNN.jpg` and its line as well as the session's
  pending file.
- **The engine.** With the engine's log kept, the capture opens in
  `FrameProcessor`'s `init`: `LOG_OPEN` is posted right after
  `nativeCreate`, ahead of any command and frame, and `LOG_CLOSE` in
  `release`, before `nativeDestroy`. The raw frames are copied from the
  `Image`'s planes before `nativeProcess`.
- **Off the phone.** `SessionExport` copies a capture to
  `Download/EasyScanner/captures/<capture_id>/` as it copies a session;
  `adb pull` of `files/captures/` works too.
- `HostedRecording` and the hosted files do not change.

### Host (Rust, `easyscanner-host`)

`core/host`, implemented: `capture` (the reader), `writer`, `yuv` (frames,
colours, raw frames), `film` (FFmpeg), `replay`, `hosted` (the client of
HOSTED.md), `clock` (the reference), `record`, `stream_capture`, `mp4`,
`annexb`, `decode` and `live` (a stream's capture, STREAM.md), and the
binary.

- A crate in the `android/core` workspace, beside `scan-algo`,
  `easyscanner-engine` and `easyscanner-jni`: it links the engine's `rlib`
  (`easyscanner_engine::Engine` and what `lib.rs` re-exports); OpenCV comes
  from the PC. Gradle builds only `easyscanner-jni`.
- **Driving the engine** as the JNI calls do: after each `process`, read the
  result's `EVENTS`, then call `clear_events` (`nativeProcess` does both
  today; without it the flags stay set, and `PHOTO_DUE` would fire on every
  frame). Kinds 1 and 2 only to `imu_samples`.
- **Reading.** `capture.json` with serde, every struct `#[serde(default)]`
  and none `deny_unknown_fields`; the sidecars; the IMU series through
  `scan_algo::imu_record::read`, one file after another; the sidecars' frame
  records and the lines of `stills.jsonl` as the types of
  `easyscanner_stream::records` (`FrameRecord`, `Sidecar`, `Still`), the `x`
  lines as `easyscanner_stream::clock::Exchange`; the clock fit of
  [Clocks](#clocks) (`easyscanner_stream::clock::fits`, one per reference
  clock);
  the MP4 chunks demuxed and decoded (FFmpeg's `ffprobe` and `ffmpeg` as
  child processes, in software), converted to full-range BT.601 I420 and
  given to the engine as a `YuvFrame` (`core/algo/src/laser.rs`). The colour
  description is the stream's (`yuvj` formats, `color_range`,
  `color_space`), else `camera.video_color`, else limited range and BT.709.
  Frames are matched to records by time relative to the chunk's first frame;
  where `video_timebase` says the container's times are the phone's, the
  absolute times are tried first, since relative times alone cannot tell a
  first frame dropped from times shifted by a frame. The shift is found on
  the packets' times (`ffprobe`); each decoded frame is then matched by the
  time the decoder itself gives it (FFmpeg's `showinfo`, read from its log
  in step with the frames), so a packet that does not decode shifts no
  later frame. The decoder's exit status and errors, and its frames against
  the chunk's packets, are checked and noted; a chunk FFmpeg cannot read is
  noted and skipped. FFmpeg gets a chunk as `file:<absolute path>`, the MP4
  demuxer forced, no protocol but `file` (and `pipe`), no rotation by its
  metadata. What the reader reads past (a gap in a series, a cut last line,
  a missing close line) is a note.
- **Replay** of `engine.jsonl` as [above](#replaying-a-log); without a log, every
  frame in order (the raw frames and the film's, as `--source` allows), with
  the IMU samples up to 50 ms past the frame's time on the IMU clock (about
  what a phone has been given when it processes a frame; the clocks joined
  by `realtime` or `boot_minus_mono_ns`, without `imu_calib.json`'s offset),
  without its capture metadata (as the capture's own engine processed it;
  `--sidecar-meta`: its film sidecar record's `exposure_ns`, `skew_ns` and
  `duration_ns`, `Engine::process_with`), and a script: check `calibration/`'s camera calibration (or solve one),
  calibrate the laser plane unless the engine has one it can use, then scan
  into a session to the end. As implemented:
  - A logged frame whose pixels are in no file still gets its IMU samples,
    so the engine's IMU stream stays the phone's.
  - The replay's engine holds a finished solve (`Engine::hold_solves`)
    and releases it (`release_solve`) at the frame whose line has `solve`
    (or, in an older log, whose `ev` has `INTRINSICS_SAVED` or
    `INTRINSICS_VERIFIED`), after waiting for the solve's thread
    (`Engine::calibration_solving`); a marked frame in no file releases it
    at the next one processed. The summary counts the outcomes taken up as
    logged. The run without a log waits for the thread before every frame
    and holds nothing.
  - A frame the engine fails on is a difference, not the replay's end; a
    line with `error` expects the failure.
  - Answers are compared after the rewritten paths are put back, the
    longest first. A `PHOTO_ADD` of a still whose session the log never
    opened gets a path outside every session, so the engine drops it as the
    phone did.
  - A log is data from elsewhere: no path in it reaches the engine as it
    is. A path-carrying command (`PHOTOS_START`, `PHOTO_ADD`, `EXPORT_PLY`)
    runs only when its argument reads as the engine's own (a JSON object
    for the first two, a file for the last) and its path was moved into the
    output folder; otherwise it is not run, and the replay counts it as an
    answer that differs. `LOG_OPEN` and `LOG_CLOSE` are never logged: a
    line of either is not run.
  - The replay writes into a new or empty folder outside the capture
    (default `<capture>.replay`): `engine/` (the engine's folder),
    `engine.jsonl` (its own log), `results.jsonl` (each frame's pose,
    corners, gate, laser and cloud counts, events), `sessions/<name>/` and
    `exports/`, the exported clouds.
- **Writing** (`writer`): `capture.json` once, the stills (JPEG in place,
  then its line), `calibration/` and `calibration/close/`, any other file as
  `.<name>.part` renamed into place, `run.json` last where it is not the
  phone's. A hosted capture (`record`): the files fetched per
  [HOSTED.md](HOSTED.md#files-fetch-and-delete), each freed on the phone once
  it is in place; `calibration/` from `GET /calibration` before the open
  (`live_intrinsics.json` from `/capabilities` on a phone without it); the
  stills from `/shots` before the film, each line from its shot record
  (`paired` the record's, `null` on a phone that does not say;
  `same_request` `false`; `shot` the record); and
  `capture.json` written last, once the IMU files' header says what sensors
  there were (`device` has `platform`, `app_version` and, from `/status`,
  `manufacturer`, `model`, and `sdk` from `sdk_int`; `clocks.boot_minus_mono_ns` is the camera
  block's, `null` on a recording from before it; `source` the answers at the
  open). On a phone from before the additions within version 1 the host
  writes the old way, and says so in `record.notes`: `live_intrinsics.json`
  alone (`complete` `false`), `paired` `null`, no device identity, no
  `boot_minus_mono_ns`.
- A stream capture ([STREAM.md](STREAM.md#the-capture-the-host-writes)):
  `stream_capture.rs` and `mp4.rs`, written by `live.rs`. Its film is
  written by the host's own MP4 muxer, each sample presented at its
  record's `ts_ns / 1000` µs on the movie's timeline (an empty edit of the
  first sample's time), so `ffprobe` reads the phone's times back; the
  replay's decoder keeps the container's times (`-copyts`). `clocks.reference`
  is `{"kind": "stream", "boot"}`, `video_timebase` `sensor`.

### Engine (Rust, `core/engine/src/engine.rs`)

Implemented (`core/engine/src/control_log.rs`).

- The control log: `LOG_OPEN` and `LOG_CLOSE` in `cmd`; the last
  configuration kept as the JSON it came as for the `open` line (`Config` is
  not `Serialize`); the newest `t_ns` per kind kept in `imu_samples`; a line
  written in `configure`, `command` and `process`.
- `command_from` learns who sent a command, for `from`; `command` is `app`
  (the JNI path stays as it is). `process_from` learns where a frame came
  from, for `src`; `process` is `analysis`.
- `fresh`: no frame processed and no command run since `Engine::new`.
- `lib.rs` re-exports `Engine`, `cmd`, `h`, `ev` and the rest a host needs.
- The log is not part of `frames.jsonl` or the scan session, which do not
  change.
- Where this text leaves room, the engine does this: `LOG_OPEN` answers
  `ok`, or why not (a log open already, a bad argument, a file that exists);
  `LOG_CLOSE` answers `ok`, or `no control log open`. A command's empty
  argument is `arg` `null`; a code the engine does not know has `name`
  `null`. A configuration is written as the JSON value it parses to (keys in
  their sorted order), or as a string when it is not JSON. `ms` has two
  decimals. `config` and `cmd` lines reach the disk at once, `frame` lines
  at least once a second while frames come. A log the engine cannot write
  is closed with a warning. An engine dropped with its log open leaves it
  flushed and without a `close` line.

# Hosted mode: the `easyscanner.hosted` protocol, version 1

In hosted mode a computer on the same Wi-Fi, the *host*, is the brain. It
locks the phone's camera, asks for stills, films the stretches it chooses and
pulls every file. The phone moves nothing and decides nothing: it serves its
camera over HTTP until the mode is switched off. A host may drive other
machines in step with the phone (a turntable, an arm); nothing in this
protocol depends on that.

**Status.** This is protocol version 1, as the app answers it from version
0.6.0. Up to version 0.5 the app answered another wire:
[Changes from the wire before version 1](#changes-from-the-wire-before-version-1)
lists every difference, and [Migration](#migration) how a host written for
that wire moves to this one.

Paths: `app/` is `android/app/src/main/java/com/rawmechatronics/easyscanner/`,
`core/` is `android/core/`. Code is cited by file and function, not by line.

The scan output the app writes on its own, without a host, is a different
format: [SCAN_SESSION.md](SCAN_SESSION.md). A recording becomes a capture
when a host adds files to it, [CAPTURE.md](CAPTURE.md). The live stream to a
host is [STREAM.md](STREAM.md): this protocol opens and closes it
([Stream](#stream-post-streamopen-post-streamclose)); its connection is that
document's. The mode is switched on from the phone's screen, or from a PC over
adb: [REMOTE.md](REMOTE.md). A host on a PC that speaks this protocol: `easyscanner-host record`
(android/README.md, "The host on a PC"), checked against a fake phone, not yet
against a phone.

## Transport

- HTTP/1.1 on the phone's Wi-Fi IPv4 address and nowhere else, only while
  the mode is on. Port 8080 unless Settings say another (1024–65535). The
  listener follows the phone to another access point.
- No credentials. Anyone on that network can use the camera while the mode
  is on.
- Connections are kept alive. A host should hold one open: a new connection
  costs a Wi-Fi round trip.
- A request body is a JSON object with a `Content-Length`; a chunked body is
  refused (`400`). Body at most 256 KiB, request head at most 16 KiB. A
  request that has begun must be complete within 10 s. An idle connection is
  closed after 30 s.
- At most 32 connections at a time; the next is answered `503`
  `too many connections` and closed.
- `HEAD` is answered for every `GET` route, without the body.
- Errors are `{"error": "<text for a person>"}` with the status: `404` no
  such route, `405` a known route with another method, `400` a malformed
  request, `500` a failure in the phone. Each route lists its own.
- Units are in the key: `_ns`, `_us`, `_ms`, `_s`, `_mm`, `_deg`, `_hz`.
  Times in ns, µs and ms are integers. The *camera clock* is the clock of the camera's
  `SENSOR_TIMESTAMP` ([`timestamp_source`](#camera-block)).
- Readers ignore keys they do not know. Within version 1 the phone may add
  keys and routes; it never removes a key or changes what one means. A change
  that would is version 2.

`GET /healthz` answers `ok` (`text/plain`).

Code: `app/HostedHttp.kt` (`HostedHttpServer`), `app/HostedService.kt`
(address, port, wake lock, Wi-Fi lock), `app/HostedApi.kt` (`handle`).

## Identity: `GET /status`

A host recognises the phone by `/status` and polls it every few seconds.

```json
{
  "app": "easyscanner",
  "protocol": "easyscanner.hosted",
  "protocol_version": 1,
  "app_version": "0.6.0+installed.20261221T1200Z",
  "state": "ready",
  "mode": "locked",
  "settled": true,
  "settle_issues": [],
  "control_op": null,
  "last_error": null,
  "camera_id": "0",
  "still_size": [4080, 3060],
  "profile": {"exposure_ns": 4000000, "iso": 200, "focus_diopters": 2.22, "focus_fixed": false,
              "wb_mode": "manual", "wb_gains": [1.92, 1.0, 1.0, 1.71], "torch": false},
  "profile_fingerprint": "3f9a0c1d22e4",
  "shots": {"queued": 0, "exposed": 0, "stored": 2, "failed": 0, "stored_bytes": 6123456},
  "recording": null,
  "stream": null,
  "storage_free_bytes": 52000000000,
  "device": {"battery_pct": 81, "charging": true, "battery_temp_c": 31.5, "thermal": "none",
             "manufacturer": "samsung", "model": "SM-S918B", "sdk_int": 34}
}
```

| Key | Meaning |
|---|---|
| `app` | `easyscanner`. No other app's name, and no `vendor` |
| `protocol` | `easyscanner.hosted` |
| `protocol_version` | `1`. A host refuses a version it does not know |
| `app_version` | The app's version name, then `+installed.` and the install time (UTC): a debug build keeps its version name, so the install time tells builds apart |
| `state` | `ready` (stills can be taken), `opening`, `error` (see `last_error`; the phone reopens the camera by itself), `closed` |
| `mode` | `locked` on a [profile](#profile), or `metering` (auto focus, exposure, white balance) |
| `settled` | Locked, and the latest frame is on the profile within the [tolerances](#shot-record) |
| `settle_issues` | Why not settled: `no frame yet`, `exposure`, `iso`, `focus`, `lens moving` |
| `control_op` | An operation under way, for display: `lock`, `profile change`, `unlock`, `record`, `stream`; else `null` |
| `last_error` | The camera's last failure, `null` once it works again |
| `camera_id` | The Camera2 id of the camera served |
| `still_size` | `[w, h]` of the stills, sensor-native |
| `profile`, `profile_fingerprint` | The locked profile; both `null` while metering |
| `shots` | Shots held, by state, and `stored_bytes` of their JPEGs |
| `recording` | The open recording, `{"rec_id", "state"}`, or `null` |
| `stream` | The open [stream](#stream-post-streamopen-post-streamclose), `{"stream_id", "connected"}` (`connected`: a host is on it now), or `null` |
| `storage_free_bytes` | Free bytes on the phone's storage |
| `device` | `battery_pct` (0–100), `charging`, `battery_temp_c`, `thermal` (Android's thermal status: `none`, `light`, `moderate`, `severe`, `critical`, `emergency`, `shutdown`). A value the phone does not give is left out. Also what the phone is, added within version 1: `manufacturer`, `model` (`Build.MANUFACTURER`, `Build.MODEL`) and `sdk_int` (`Build.VERSION.SDK_INT`), always present; and `phone_number` (1–99), the number shown large on the phone's screen to tell several apart, `null` when it has none |

Code: `HostedApi.status()`, `HostedCamera2.state()`, `HostedCamera2.device()`;
the version string in `HostedService.onStartCommand`.

## Capabilities: `GET /capabilities`

What the open camera is and can do.

```json
{
  "camera_id": "0",
  "lens_facing": "back",
  "lens": "main",
  "equivalent_focal_mm": 24.3,
  "sensor_orientation": 90,
  "manual_sensor": true,
  "focus_fixed": false,
  "focus_min_diopters": 10.0,
  "iso_range": [50, 3200],
  "exposure_range_ns": [10000, 500000000],
  "still_size": [4080, 3060],
  "still_sizes": [[4080, 3060], [2040, 1530]],
  "preview_size": [640, 480],
  "intrinsics": null,
  "record": {
    "version": 3,
    "routes": ["POST /record/open", "POST /record/start", "POST /record/stop", "POST /record/close",
               "GET /record/{rec_id}", "GET /record/{rec_id}/files/{name}", "DELETE /record/{rec_id}/files/{name}"],
    "idle_close_s": 60,
    "files": ["video_NNNN.mp4", "video_NNNN.json", "imu_NNNN.bin", "clock_NNNN.jsonl", "run.json"],
    "imu": {"kinds": [1, 2, 3, 4], "max_hz": 500}
  },
  "record_refusal": null,
  "stream": {"version": 1, "schema": "easyscanner.stream.v1",
             "routes": ["POST /stream/open", "POST /stream/close"], "port": 8081,
             "video_timebase": "sensor", "imu": {"kinds": [1, 2, 3, 4], "max_hz": 500}},
  "stream_refusal": null,
  "calibration": {"routes": ["GET /calibration", "GET /calibration/{name}"],
                  "names": ["live_intrinsics.json", "laser_plane.json", "imu_calib.json"]}
}
```

| Key | Meaning |
|---|---|
| `lens_facing` | `back`: only back cameras are served |
| `lens` | `main`, `ultra_wide`, `tele` or `unknown`, by the focal length on a 35 mm frame (under 20 mm ultra-wide, over 40 mm tele). A camera of several lenses that the phone switches between is `main` |
| `equivalent_focal_mm` | That focal length, 0.1 mm; `null` when the camera does not say enough |
| `sensor_orientation` | 0, 90, 180 or 270: Android's `SENSOR_ORIENTATION`, the clockwise turn that makes the sensor-native image upright in the phone's natural orientation. Stills, preview and film are all sensor-native: the host turns them |
| `manual_sensor` | The camera promises that exposure time and ISO can be set. One without it can be locked only with `exposure_by_trial` |
| `exposure_by_trial` | Added within version 1. The camera does not promise it, but lists auto exposure as something that can be off, and both ranges: the first [lock](#post-lock) tries it. Absent on a phone from before it, which refuses such a camera |
| `exposure_by_hand` | Added with it. Whether exposure time and ISO can be set, `manual_sensor` or as the trial came out; `null` until there was one. `false` with `exposure_by_trial`: the camera locks on what it meters, and takes no `exposure_ns` and no `iso` |
| `focus_fixed` | The lens does not move (closest focus 0 dpt): its focus is 0 everywhere and is never checked |
| `focus_min_diopters` | The closest focus, diopters (1/m) |
| `iso_range`, `exposure_range_ns` | `[min, max]`, or `null` when the camera does not say |
| `still_sizes` | JPEG sizes with the sensor's aspect, `[w, h]`, largest first |
| `still_size` | The one in use: the largest the camera takes next to the preview |
| `preview_size` | The [preview](#preview-get-preview)'s size |
| `calibration` | Added within version 1: the [calibration files](#calibration-get-calibration) the node serves, `routes` and `names`. Absent on a phone from before it, so a host looks for the key |
| `intrinsics` | The app's calibration of this camera, [below](#intrinsics); `null` when it holds none |
| `record` | What a [recording](#recording) can do; `null` when this phone cannot record |
| `record_refusal` | Why not, when `record` is `null` (a phone below Android 13 whose camera stamps `REALTIME`); every `/record` route then answers `503` with the same text. `null` otherwise |
| `record.version` | `3`. The numbering of the wire before version 1 goes on: 2 added `imu_hz`, 3 replaced the rig's address with the [clock](#clock) |
| `record.idle_close_s` | An open recording is closed after this long without a request about it ([idle close](#idle-close-and-restarts)) |
| `record.files` | The file names a recording has |
| `record.imu` | The inertial sensors the [IMU files](#imu-files-easyscannerimuv1) can hold: `kinds`, and `max_hz`, the fastest rate all of them claim (at most 1000). Android may give less (200 Hz while the phone's microphone access is switched off): the rate that counts is the one in the timestamps. `null`: no gyroscope and no accelerometer |
| `stream` | What a [stream](#stream-post-streamopen-post-streamclose) can do; `null` when this phone cannot stream. `version` 1; `schema` the stream's protocol; `routes`; `port`, the one a host connects to (Settings → Hosted mode → Connection → *Stream port*, `node_stream_port`, default 8081, never the hosted port: the next one when it is); `video_timebase`, the clock of the encoder's presentation times (`sensor`, or `monotonic` on Android 12 with a camera that stamps `REALTIME`: [STREAM.md](STREAM.md#android-12-the-encoders-clock)); `imu` as `record.imu` |
| `stream_refusal` | Why not, when `stream` is `null`: the camera cannot be locked (no manual exposure, or autofocus without manual focus), or no encoder takes a video of the sensor's aspect. `null` otherwise |

Code: `HostedCamera2.capabilities()`, `HostedCameras.lens()`, `HostedLens`,
`HostedApi.capabilities()`, `HostedCamera2.videoRefusal()`, `HostedRecorder`
(`VERSION`, `IDLE_MS`, `ROUTES`), `ImuSource.maxHz`, `HostedStreamer`
(`capabilities`, `refusal`), `HostedCamera2.streamRefusal()`.

### `intrinsics`

The camera model the app holds for this camera: its own calibration
(`live_intrinsics.json`, from the app's calibration screen).

```json
{"fx": 1001.2, "fy": 1000.8, "cx": 639.1, "cy": 480.3, "width": 1280, "height": 960,
 "dist": [0.0812, -0.2141, 0.0003, -0.0001, 0.1520],
 "rms_px": 0.31, "focus_diopters": 2.22, "calibrated": true, "camera_id": "0"}
```

| Key | Meaning |
|---|---|
| `fx`, `fy`, `cx`, `cy` | Pixels, at `width` × `height` |
| `width`, `height` | The image size the values are for. It has the stills' aspect, not their size |
| `dist` | `[k1, k2, p1, p2, k3]`: OpenCV's order and model. Not Android's order (that one is in [`geometry.distortion`](#camera-block)) |
| `rms_px` | The calibration's reprojection error; absent when unknown |
| `focus_diopters` | The focus it was solved at; absent when unknown. The focal length moves with the focus: the values hold within 0.1 dpt of it |
| `calibrated` | `true`: solved by the app's calibration |
| `camera_id` | The camera it belongs to |

For another image size of the same aspect, scale with the pixel-centre
convention: `s = W / width`, `fx' = fx·s`, `fy' = fy·s`,
`cx' = (cx + 0.5)·s − 0.5`, `cy' = (cy + 0.5)·s − 0.5`. An image of another
aspect is another crop of the sensor, and the values do not apply to it.

The same block, under the same key, is in a [shot record](#shot-record) and
in a recording's [camera block](#camera-block), there only when it holds at
the focus the still or the film was shot at.

Code: `core/algo/src/config.rs` (`IntrinsicsFile`, `INTRINSICS_FILE`),
`core/algo/src/geom.rs` (`Intrinsics`, `Intrinsics::for_frame`),
`HostedCamera2.calibration()`, `HostedCalibration` (`block`, `at`).

### Calibration: `GET /calibration`

Added within version 1. The calibration files the app holds in its files
directory, the three names of [CAPTURE.md](CAPTURE.md#calibration-snapshot-calibration),
so a host can write `calibration/` complete. Read-only, and answered whatever
else the node does: a recording or a stream open, a shot under way.

`GET /calibration` lists the files the phone has (none: `[]`):

```json
[{"name": "live_intrinsics.json", "size": 412, "sha256": "4be1…"},
 {"name": "laser_plane.json", "size": 187, "sha256": "9f2c…"}]
```

`GET /calibration/{name}` answers `200` with the file's bytes
(`application/json`) and `X-Sha256`, the same lower-case hex as the list's.
Only `live_intrinsics.json`, `laser_plane.json` and `imu_calib.json` are
served: any other name, a path, and a file the phone does not hold are `404`.
Other methods are `405`. A file is read whole when asked, so its `X-Sha256`
is that of the bytes in the body even if the app saved a new one since the
list.

Code: `HostedApi.calibrationList`, `calibrationFile`.

## Profile

A *profile* is what every still and the film are shot with. Locked, the
camera holds it by hand; metering, it runs auto focus, exposure and white
balance. A host locks before it shoots anything it will measure.

```json
{"exposure_ns": 4000000, "iso": 200, "focus_diopters": 2.22, "focus_fixed": false,
 "exposure_mode": "manual", "wb_mode": "manual", "wb_gains": [1.92, 1.0, 1.0, 1.71], "torch": false}
```

| Key | Meaning |
|---|---|
| `exposure_ns`, `iso` | Exposure time and sensitivity |
| `exposure_mode` | Added within version 1; absent is `manual`: both are set by hand. `auto_locked`: the camera takes neither by hand; both are what auto exposure came to when it was frozen |
| `focus_diopters` | The lens distance, diopters; 0 and meaningless with `focus_fixed` |
| `focus_fixed` | As in `/capabilities` |
| `wb_mode` | `manual`: the white balance the lock measured, set by hand from then on (`wb_gains`: R, G even, G odd, B). `auto_locked`: the camera takes no gains by hand; the white balance is frozen where the metering left it, and `wb_gains` is `null` |
| `torch` | The phone's light |

`profile_fingerprint`: 12 hex digits, equal for equal profiles (exposure,
ISO, focus to 0.001 dpt, `wb_mode`, torch, gains to 0.0001). It is opaque:
compare it, do not compute it.

### `POST /lock`

Body `{}`, or `{"iso": n}` or `{"exposure_ns": n}` (positive, not both) to
fix one of the two beforehand; the other then follows so that the picture is
as bright, within the camera's ranges.

The phone meters: one autofocus run (none on a fixed lens), then auto
exposure and white balance for at least 0.8 s on frames of the lock itself,
until they converge or 3 s have passed (a scene that never converges is
locked as it is), with the torch as the saved profile has it. While it
meters, auto exposure holds the frame rate at 30 fps, so the autofocus gets as
many frames in the dark as in good light: the metered exposure is at most a
1/30 s frame, and a dark scene meters a higher ISO (ask for a longer exposure
with the `exposure_ns` hint). It freezes exposure time, ISO, focus distance
and white balance, and waits until a frame is on the new profile, up to 3 s.

A camera with `exposure_by_trial` is tried at its first lock, which takes two to three seconds longer: the phone sets by hand
what it metered, then a quarter of that ISO, then the first again, then a quarter of that exposure, then more red and blue,
and looks at its own preview each time. What it reports is not enough: the Galaxy M31 repeats the ISO it is asked for and leaves
it where it was. If the pictures bear it out the camera is locked by hand like any other (Galaxy A12). If not, or where they
cannot tell (too dark, burnt out, or the light changed meanwhile), the phone meters again and freezes what auto exposure came to
(`exposure_mode` `auto_locked`), and the white balance likewise; a hint is then refused. What was found is kept on the phone
until its system is updated; where the pictures could not tell nothing is, and the next lock tries again.
`research/pair/phone_check.py --exposure` looks at the same from the PC.

What is only frozen does not outlive the camera's session. A [stream](#stream-post-streamopen-post-streamclose) begins a new one: the
phone meters and freezes anew before it answers, so the light has to be the film's by then, and after the stream it is back in
`metering`: lock again. A camera that is taken away in the middle of such a stream does not go on when it comes back: close the
stream, lock, open another.

`200`:

```json
{"mode": "locked", "settled": true, "settle_ms": 2140, "profile": {"...": "..."}, "profile_fingerprint": "3f9a0c1d22e4"}
```

A refused lock leaves the camera as it was.

| Status | Why |
|---|---|
| `400` | The body is not a JSON object; both hints; a hint that is not a positive number |
| `409` | A recording is filming; a stream is open |
| `503` | The camera is not ready; it has no manual exposure; a hint for one that takes none by hand; it focuses by itself but takes no distance by hand; another operation is under way (`busy: …`); autofocus did not finish within 4 s (the text adds the AF state of the lock's latest frame in Camera2's words, such as `active_scan`, and how many of its frames came); no frame; not settled within 3 s |

### `POST /profile`

Body: any of `exposure_ns`, `iso`, `focus_diopters`, `torch` (boolean).
Values are clamped to the camera's ranges, the focus to
`[0, focus_min_diopters]`; on a fixed lens a focus is taken and sets nothing.
`{}` locks on the saved profile again (after an unlock). Without a saved
profile the patch must carry `exposure_ns`, `iso` and, unless `focus_fixed`,
`focus_diopters`; such a profile has `wb_mode: "auto_locked"`.

Answer as `/lock`. Refused: `400` an unknown key, a value of the wrong kind
(`exposure_ns` or `iso` not a positive number, `focus_diopters` not a
number, `torch` not a boolean), or no saved profile and an incomplete patch;
`409` filming, or a stream is open; `503` not ready, busy, not settled within 3 s,
or `exposure_ns` or `iso` for a camera that takes none by hand.

### `POST /unlock`

Back to metering; the saved profile is kept for a `{}` patch. The torch is
off while unlocked. `200` `{"mode": "metering", "settled": false, "profile":
null, "profile_fingerprint": null}`. `409` while filming or while a stream is open.

### A camera that is taken away

Another app that opens the camera takes it: `state` becomes `error`, every
still on its way fails, and the phone opens the camera again once it is free
(after 1 s, then doubling up to 30 s), locked on the profile it had. A white
balance or an exposure that was only frozen (`auto_locked`) cannot be put back without
metering: such a camera comes back `metering`, shots answer `409`, and the
host must lock again.

Code: `HostedProfile`, `HostedControls` (`refusal`, `metered`, `patched`,
`checkHint`, `checkPatch`),
`HostedCamera2.lock`, `profile`, `unlock`, `apply`, `lost`, `settleIssues`.

## Stills

A still is a full-resolution JPEG (quality 95) at `still_size`, sensor-native
(no rotation, no orientation tag), on the locked profile, with distortion
correction, video stabilisation and optical stabilisation off where the
camera allows it.

### `POST /shots`

```json
{"id": "scan-0042", "meta": {"az_deg": 90.0}, "wait": "exposed", "timeout_ms": 10000}
```

| Key | Meaning |
|---|---|
| `id` | Chosen by the host: a letter or digit, then up to 79 of `A-Z a-z 0-9 _ -`. A known id is never shot twice: asking again is asking how it went. Without an id the phone names the shot (`s<ms>-<n>`) |
| `meta` | Any JSON value; kept and given back in the record |
| `wait` | `exposed` (default): answer once the exposure is over, so the host may move on. `stored`: once the JPEG is written. `none`: at once |
| `timeout_ms` | 0–60000, default 10000 |

The answer's body is the [shot record](#shot-record).

| Status | Meaning |
|---|---|
| `201` | A new shot that reached `wait` |
| `200` | A known id that reached `wait`; or `wait: "none"` for a known id |
| `202` | `wait: "none"` for a new shot |
| `504` | Not reached within `timeout_ms`: the record so far. The same id again waits on |
| `500` | The shot failed (`state: "failed"`, `error`). Final for this id: retry with a new one |

A refusal records nothing, and the same id may be sent again:

| Status | Why |
|---|---|
| `400` | A bad body, `id`, `wait` or `timeout_ms` |
| `409` | A recording is filming (stills are taken between stretches); a stream is open (its stills go through its `STILL_REQUEST`); no locked profile |
| `503` | The camera is not ready; still not settled after waiting up to 3 s; 8 shots already waiting |
| `507` | Less than 200 MiB free |

Stills asked for while one is on its way are taken one after the other, in
order. A still the camera says nothing more about fails after 10 s plus twice
its exposure.

### Shot record

```json
{
  "id": "scan-0042", "state": "stored", "meta": {"az_deg": 90.0}, "error": null,
  "created_at_ms": 1766318400123,
  "profile": {"...": "..."}, "profile_fingerprint": "3f9a0c1d22e4",
  "verified": true, "deviations": [],
  "frame": {"sensor_timestamp_ns": 218388412345678, "exposure_ns": 4000000, "iso": 200,
            "focus_diopters": 2.2, "physical_camera_id": null},
  "latency_ms": {"to_exposed": 180, "to_stored": 640},
  "width": 4080, "height": 3060, "bytes": 3123456,
  "sha256": "9f2c…", "paired": "timestamp",
  "intrinsics": {"...": "..."}
}
```

| Key | Meaning |
|---|---|
| `state` | `queued`, `exposed`, `stored`; or `failed` with `error` |
| `created_at_ms` | The phone's wall clock (Unix ms) when the shot was asked for |
| `profile`, `profile_fingerprint` | The profile the shot was asked on |
| `frame` | What the sensor reported, `null` until exposed: `sensor_timestamp_ns` on the camera clock (the film's clock), `exposure_ns`, `iso`, `focus_diopters` (0 on a fixed lens), `physical_camera_id` (which lens of a logical camera, else `null`). A value the camera did not report is `null` |
| `verified` | `null` until exposed. `true` when the frame is on the profile: exposure time and ISO within 3 % (ISO at least 1), focus within 5 % or 0.1 dpt (not checked on a fixed lens). A value the camera did not report passes |
| `deviations` | Where it was not, e.g. `exposure_ns 4000000 -> 4400000` |
| `latency_ms` | From the request to the exposure and to the stored file |
| `width`, `height`, `bytes`, `sha256` | The JPEG, once stored; `sha256` in lower-case hex |
| `paired` | Added within version 1: how the JPEG was paired with its capture result, `timestamp` (both carried the sensor timestamp) or `order` (a camera that does not stamp its JPEGs, with nothing to confuse); `null` until stored. [CAPTURE.md](CAPTURE.md#stills-stills-jsonl-still_nnnnjpg)'s `stills.jsonl` has it under the same name and meaning. A host that reads a record without the key (a phone from before it) takes `null` |
| `intrinsics` | The app's [calibration](#intrinsics), only when it is for this camera and `frame.focus_diopters` is within 0.1 dpt of its `focus_diopters`; absent otherwise |

The JPEG and the capture result arrive on two paths and are paired by the
sensor timestamp both carry, whatever their order. On a camera that does not
stamp its JPEGs they are paired by order only where nothing can be confused
(one still on its way, one JPEG that came after it was asked for); otherwise
the shot fails. A photograph is never stored under another shot's id.

### Fetch, list, delete

- `GET /shots/{id}.jpg?wait_ms=n` (0–60000, default 0) waits until the shot
  is stored or failed. `200` `image/jpeg` with `X-Sha256: <hex>` and
  `Cache-Control: no-store`. `409` the shot failed (final). `504` not stored
  yet (ask again). `404` no such shot, or its file is gone.
- `GET /shots/{id}`: the record. `404` no such shot.
- `GET /shots?state=stored`: the records held, of one state or all.
- `DELETE /shots/{id}`: frees the phone's copy; `200` `{"deleted": "<id>"}`.
  `409` while `queued` or `exposed`; `404` no such shot.

Stills are kept until the host deletes them. All of them are dropped when the
mode stops and when it starts: a record does not outlive the mode, and a
`404` after a restart is final.

Code: `HostedApi.shoot`, `start`, `shot`, `record`, `list`,
`HostedApi.deviations`, `app/StillPairing.kt`, `HostedCamera2.shoot`,
`onStillImage`.

## Preview: `GET /preview`

MJPEG: `multipart/x-mixed-replace; boundary=frame`. Each part is `--frame`,
`Content-Type: image/jpeg`, `Content-Length`, a blank line, the JPEG and
CRLF. `preview_size` (the smallest stream of the sensor's aspect that is at
least 640 wide), quality 75, at most 10 frames a second, sensor-native like
the stills. The answer has no length and closes its connection when it ends.
It ends after 5 s without a new frame (the camera lost); a viewer that still
wants it asks again. A viewer that stops reading for 10 s is dropped when
somebody new connects.

The preview is for a person framing and focusing. Its frames carry no
timestamp; measure on stills and film.

Code: `HostedApi.preview()`, `HostedCamera2.onPreviewImage`, `HostedPreview`
(the JPEGs are compressed off the camera's thread, one at a time).

## The room over the picture

While a PC streams from the phone and builds a room of it (the
[Scan Tool](../scantool/README.md)), the hosted screen has a button, "Show
what is scanned over the picture". It is off until somebody presses it. Then
what the phone sees fills the screen, in one of three looks:

- **3D model**, the look at first: where the room is scanned the phone shows
  its model, drawn by a game engine on the PC from where the phone is, as far as
  the screen goes, above and below what the camera sees too. Where nothing is scanned yet the camera's own
  picture shows, grey and dim. So the real room turns into its model as one walks.
- **What is missing**: the camera's picture as it is, and over all that is
  not scanned yet an orange wash with a bright rim. This is also what the first look shows
  while no model comes.
- **What is scanned**: the camera's picture, and an even wash over what is there.

"Look" goes from one to the next, and the phone keeps the choice; "Close" or
Android's back goes to the page. The PC does all of it too:
`phone.py layer model|missing|tint|off` ([REMOTE.md](REMOTE.md)).

**The model comes from the PC as a film.** The [window's program](../viewer/README.md#on-the-phones-screen)
hears of every pose that goes to the phone, draws the room from there with its graphics card, an eighth wider on
every side, and sends it as H.264 ([`PICTURE`](STREAM.md#picture-77)). A
picture is 230 to 300 ms old by its camera's frame when it is seen, and the hand has gone on. So each says from
where it was drawn, how much of it is covered and how far away all of it is: the phone turns it
by its own gyroscope to where it looks now, and shifts what is near more than what is
far. It needs the program built, an FFmpeg with NVIDIA's encoder on the PC, and a phone that decodes
H.264. Where one of these is missing, or no picture has come for half a second, the
orange look takes over within 0.3 s, large words say why for some seconds, and the model comes
back by itself.

**What the other two are made of.** The PC sends the room thinned to a dot every 2 cm and
where each frame was taken from ([`ROOM`, `POSE`](STREAM.md#pose-75)). Those
poses are 100 to 200 ms old when they come. The phone turns the newest on by
its own gyroscope to the moment of the picture its camera has just given,
moves it on as fast as the PC says it goes, and draws the dots as the lens
sees them from there. Near dots hide far ones. A surface that is seen from behind hides
what lies behind it and counts as missing: that side was not scanned. What
nobody has scanned and stands before something that was is shown as scanned; the phone
cannot know that it is there.

**Nothing in it flashes or jumps.** All that lies over the picture goes through
one gate: it comes and goes within 0.3 s, comes only once the phone's place has been known for
half a second, and turns from the one to the other no more than twice a
second, however often the tracker loses its way and finds it. A loss of less than a quarter of a
second is none. A picture that comes and goes faster is a danger for people with
photosensitive epilepsy. New parts come in over half a second and more. A guess that
was a little off is put right within 0.1 s; when the PC has mended the way,
the layer glides to its new place within half a second; where the phone turns out to be somewhere
else altogether, the layer goes where it was and comes in anew where it is. Where a light flashes
for another time in every other frame ([strobe](../strobe/README.md)), only
the brighter pictures are shown: all of them would blink fifteen times a
second.

**When it cannot say**, the layer fades within 0.3 s, the picture stays, and
large words say why:

| Words | |
|---|---|
| Waiting for the room | No pose has come yet, or nothing of a room |
| Lost: point at what is scanned | The tracker does not know where the phone is |
| Not joined to the room yet | It knows its way, but not where in the room that lies (a walk with no board) |
| The PC is behind | The newest pose is older than half a second |
| The camera has stopped | It gave no picture for a second and a half |
| The PC is not connected | |
| No 3D model from the PC. Orange: not scanned yet | The model was asked for, and no picture of it came for some seconds |
| This phone cannot show the 3D model. … | Its decoder or its graphics driver does not take it |
| Too warm for the 3D model. … | At `severe`, and for a minute after |

**The scan comes first.** The layer takes the camera's small picture, which
goes to the preview anyway, on the preview's own thread; the film, its
encoder and its times are not touched. It draws when the camera gives a
picture, 30 times a second at most, and only what is in view; where a phone is slow it takes
fewer dots, or draws the model coarser. At Android's thermal state `severe` the model goes, and
what is missing is shown until the phone has been cooler for a minute; at
`critical` all of it goes away by itself, and the page says so: there the map of
the room goes on, a small view one can turn ([`CLOUD`](STREAM.md#cloud-68)).
What it costs is in
[LATENCY.md](LATENCY.md#experiment-9-the-room-over-the-picture-2026-12-31) and, for the model, [below it](LATENCY.md#experiment-10-the-engines-model-on-the-phones-screen-2026-12-31).

It asks for no permission. It needs OpenGL ES 3. A phone
without a gyroscope shows it too, less well: it turns the pose on by what the
PC says of its last turn.

Code: `app/RoomPose.kt` (the pose moved on), `app/RoomPieces.kt` (the pieces),
`app/RoomLayer.kt`, `app/RoomFilm.kt` (the model's film, decoded), `app/RoomView.kt` (the drawing), `HostedActivity`,
`HostedCamera2.pictures`.

## Tilt: `GET /tilt`

How the phone lies, from its latest sensor readings.

```json
{
  "rotation": {"q_wxyz": [0.7071, 0.0212, -0.0105, 0.7067], "heading_accuracy_rad": 0.35,
               "t_ns": 1234567890123, "age_ms": 42},
  "gravity": {"xyz": [0.12, 9.79, 0.31], "source": "accelerometer",
              "t_ns": 1234567885123, "age_ms": 47}
}
```

- **Device frame**: Android's sensor frame. x to the right, y up, z out of the
  screen, with the phone held in its natural orientation (portrait for most
  phones). The back camera looks along −z; how its image sits on the sensor
  is `sensor_orientation`.
- **`rotation`**: Android's rotation vector (`TYPE_ROTATION_VECTOR`) as a unit
  quaternion, scalar first, that turns a vector from the device frame into
  the world frame (x east, y magnetic north, z up): `v_world = q·v_device·q*`.
  `heading_accuracy_rad`: Android's estimate, `null` when it gives none. The
  tilt against vertical does not depend on the heading.
- **`gravity`**: m/s² in the device frame, in Android's convention for
  gravity: at rest it points away from the earth (about +9.81 along the axis
  that points up). `source: "accelerometer"`: the latest
  `TYPE_ACCELEROMETER` reading, so a phone that moves adds its own
  acceleration. A later version may give `"gravity"` (`TYPE_GRAVITY`).
- `t_ns`: the reading's `SensorEvent.timestamp`, `CLOCK_BOOTTIME` (the clock
  of the [IMU files](#imu-files-easyscannerimuv1)). `age_ms`: how long before
  this answer the reading arrived.
- A block is `null` when the phone has no such sensor or no reading yet.
- Readings come at Android's UI rate (about 15 a second); poll at a few Hz.

Code: `HostedCamera2.open` (the listeners), `HostedCamera2.onSensorChanged`,
`HostedCamera2.tilt()`, `HostedTilt.json`.

## Recording

A recording films the stretches a host asks for (for a host that turns the
object, the moves between its stops), with the phone's inertial samples and the clock
exchanges beside the film. One recording at a time: opened once, filmed in
stretches, closed at the end. Its files stay on the phone until the host has
fetched and deleted each one.

States: `open`, then `filming` (start), back to `open` (stop), and so on;
`closed` for good (close, [idle close](#idle-close-and-restarts), the mode
stopped). While filming, a new still, a lock, a profile change and an unlock
are `409`; a shot id already known is still answered.

Code: `app/HostedRecording.kt` (`HostedRecorder`), `HostedApi.record()`,
`HostedCamera2.videoSide`, `HostedCamera2.attach`, `app/FilmEncoder.kt`,
`app/ClockLog.kt`.

### `POST /record/open`

```json
{
  "rec_id": "scan-20261221-120000-a1b2c3",
  "chunk_s": 5, "fps": 30, "bitrate": 40000000, "bitrate_mode": "vbr",
  "exposure_ns": 4000000, "iso": 200,
  "imu_hz": 400,
  "clock": "http://192.168.0.10:8000/clock"
}
```

| Key | Meaning |
|---|---|
| `rec_id` | Required. A letter or digit, then up to 79 of `A-Z a-z 0-9 _ -`; not `open`, `start`, `stop` or `close` |
| `chunk_s` | Number, 1–60: a chunk ends at the first key frame after this much film |
| `fps` | Whole number, 1–120 |
| `bitrate` | 1 000 000 – 1 000 000 000 bit/s; clamped to the encoder's range |
| `bitrate_mode` | `vbr` (default) or `cq`: constant quality, the best the encoder offers, where it has the mode |
| `exposure_ns`, `iso` | The film's own, positive; `null` or absent: the locked profile's. Focus and white balance are always the profile's |
| `imu_hz` | Whole number, 0–1000. Absent or 0: no [IMU files](#imu-files-easyscannerimuv1) |
| `clock` | Optional: the URL of a [clock reference](#clock). Absent: no clock files |

The phone sets up an encoder next to the full-size stills (the stills are not
made smaller for it) on the locked profile, starts the inertial sensors and
the clock exchanges, and answers with the [record answer](#record-answer-get-recordrec_id),
`state: "open"`. The same open again (same `rec_id`, not closed) is answered
with the recording as it is: an answer that got lost.

A refused open keeps nothing.

| Status | Why |
|---|---|
| `400` | A bad body or value; `exposure_ns` longer than a frame (`1e9 / fps`); `clock` not an [acceptable URL](#the-reference) |
| `404` | This app cannot record at all |
| `409` | Another recording is open; a stream is open; `rec_id` exists; no locked profile; `wb_mode` or `exposure_mode` not `manual` (the camera session is rebuilt, and what is only frozen would not survive it); the locked exposure is longer than a frame and no `exposure_ns` was sent; `imu_hz` above 0 on a phone without a gyroscope or accelerometer |
| `502` | The clock reference did not answer the open's exchange |
| `503` | The camera is not ready; no encoder takes the sensor's aspect at `fps`; the camera refuses video next to full-size stills; the phone cannot film on the sensor clock (`record_refusal`) |
| `507` | The recording cannot be written |

### `POST /record/start`, `/stop`, `/close`

- `start` `{"rec_id"}`: films from now on, in a new chunk that begins with a
  key frame. Answers once the first frame is in the film; `503` when none
  came within 3 s (the stretch is stopped again), or when the film broke off
  earlier (`error`). Already filming: answered as it is.
- `stop` `{"rec_id"}`: stops at the next frame; the chunk under way gets its
  final name. Not filming: answered as it is.
- `close` `{"rec_id"}`: stops filming if it films, finishes the last chunk,
  sidecar, IMU file and clock file, stops the sensors and the exchanges, and
  writes `run.json`. Idempotent: a closed recording is answered as it is.

`rec_id` may be left out: `start` and `stop` mean the open recording, `close`
the open one, else the last. `start` or `stop` with no recording open, or
with another id than the open one, is `409`; `close` with an unknown id is
`404`, and with no id when the phone holds no recording at all, `409`.

### Record answer: `GET /record/{rec_id}`

Every `/record` route that is not a file answers with this.

```json
{
  "rec_id": "scan-20261221-120000-a1b2c3",
  "state": "closed",
  "files": [{"name": "video_0001.mp4", "size": 18234567, "sha256": "4be1…"}],
  "camera": {"...": "..."},
  "clock": {"url": "http://192.168.0.10:8000/clock", "exchanges": 412, "failed": 0,
            "last_delay_ns": 2100000, "last_error": null},
  "frames": 900, "chunks": 6, "physical_ids": [], "error": null,
  "imu": {"requested_hz": 400, "chunks": 6, "samples": 48231, "dropped": 0, "error": null},
  "outcome": "done", "reason": ""
}
```

| Key | Meaning |
|---|---|
| `files` | The complete files, by name: `size` in bytes, `sha256` in hex. A file is written as `.<name>.part` and listed once it has its final name; it never changes after that |
| `camera` | How the film is made: the [camera block](#camera-block) |
| `clock` | The [exchanges](#the-exchanges) so far: `url` as given, `exchanges` logged, `failed`, `last_delay_ns` (the last round trip less the reference's own time), `last_error`. `null` without `clock` |
| `frames`, `chunks` | Frames in the film, chunks complete |
| `physical_ids` | The lenses of a logical camera the frames came from. More than one: not every frame has the same intrinsics |
| `error` | Why the film broke off; `null` |
| `imu` | With `imu_hz` above 0: `requested_hz`, `chunks` (complete files), `samples` (written), `dropped` (lost to a full buffer since the open), `error`. An IMU failure ends the IMU's part at once and the recording closes `failed` |
| `outcome`, `reason` | Once closed: `done`, or `failed` with the reason |

While the recording is open the figures are live; once closed, they are as
it ended. `404`: no such recording.

### Files: fetch and delete

- `GET /record/{rec_id}/files/{name}`: the file, byte for byte, sent from the
  disk with its `Content-Length`; `video/mp4` for `.mp4`, else
  `application/octet-stream`; `X-Sha256: <hex>`; `Cache-Control: no-store`.
  `404` no such recording, or no complete file of that name.
- `DELETE /record/{rec_id}/files/{name}`: the host has stored the file, and
  the phone frees it. `200` `{"deleted": "<name>"}`; `404`; `500` it could not
  be deleted. A file is only ever deleted this way. A closed recording whose
  last file is deleted goes with it; the phone still knows it until the mode
  stops.

A host writes a file under a temporary name, checks its size and SHA-256
against the listing and the header, renames it into place, and only then
deletes it on the phone.

### Idle close and restarts

No request to a `/record` or `/shots` route for `idle_close_s` (60 s) closes
an open recording as `failed` (`no request from the host for 60 s …`): the
film stops and `run.json` is written, as a lease running out would stop a
machine. `/status` does not count: a host's monitor polls it whether a scan
runs or not.

Recordings are kept in the app's external files
(`files/node-recordings/<rec_id>/`), not in the cache. Switching the mode
off closes an open recording as `failed` (`the node was stopped`). After the
mode or the app starts again, every recording on the phone is served as
closed, and what was half written (`.part`) is deleted. Such a recording
answers with `files`, `camera`, `clock` as at the open, and `outcome`, but
without the figures (`run.json` has them) and with an empty `reason`; its
`outcome` is empty too when the app died before closing it, and then it has
no `run.json`. A recording an app up to 0.5 left answers a `camera` in the
version 1 meaning: its old `intrinsics` (the phone's lens data) as `geometry`,
`intrinsics` `null` (those versions kept no calibration of the app's) and no
`video_pts` (it cannot be known); `clock` is `null` for one that has a `rig`.
Its `rig_NNNN.jsonl` files are served as before.

Code: `HostedRecorder.tick`, `touch`, `shutdown`, `init`, `writeMeta`
(`.recording.json`, the phone's own note of a recording, never served).

## Stream: `POST /stream/open`, `POST /stream/close`

The live stream ([STREAM.md](STREAM.md)): every frame the encoder gives, with
its capture result, the IMU and the clock exchanges, over one TCP connection
the host opens to the phone, and the host's results back. These two routes
open and close it; everything on the connection is STREAM.md's. The keys and
statuses below are the whole of what this protocol adds for it, as
[Transport](#transport) allows: `protocol_version` stays 1. They came after
app 0.6.0: a host tells a phone that has them by `capabilities.stream`.

One stream at a time, never beside a recording. While a stream is open,
`POST /lock`, `/profile`, `/unlock`, `/shots` (a new id) and `/record/open`
are `409` (`a stream is open`): the stream is on the profile, and its stills
go through its own `STILL_REQUEST`.

### `POST /stream/open`

Body, every key optional:

```json
{"fps": 30, "bitrate": null, "bitrate_mode": "vbr", "max_long_side": 1920, "key_frame_s": 1,
 "imu_hz": 200, "low_latency": true, "exposure_ns": null, "iso": null, "results": true,
 "calibration": false}
```

| Key | Meaning |
|---|---|
| `fps`, `bitrate`, `bitrate_mode`, `exposure_ns`, `iso`, `imu_hz` | As for [`/record/open`](#post-recordopen). Defaults: `fps` 30, `bitrate` by the size the film gets: 20 000 000 at 1440x1080 and 30 fps, as many bits a pixel below it (8 888 888 at 960x720) down to 1 000 000, never more above it; `bitrate_mode` `vbr`, `exposure_ns` and `iso` the locked profile's, `imu_hz` 200 where the phone has a gyroscope or an accelerometer, else 0. `null` is the default |
| `max_long_side` | 160–4096, default 1920: the film is the largest size of the sensor's aspect the encoder takes at `fps`, no longer than this |
| `key_frame_s` | Whole seconds, 1–60, default 1 |
| `low_latency` | Default `true`: `KEY_LOW_LATENCY` where the encoder has `FEATURE_LowLatency`, and a Qualcomm encoder's own low-latency mode |
| `results` | Default `true`: the phone's `HELLO` accepts `RESULT` and `CLOUD` |
| `calibration` | Default `false`: the phone's `HELLO` accepts `CALIBRATION`, and the phone keeps what the host's engine saves |
| `codec`, `encoder_keys` | The stream's codec (`hevc`, `avc`) and, for experiments, extra encoder keys: [STREAM.md](STREAM.md#hosted-post-streamopen) |

The phone sets the encoder up next to the full-size stills on the locked
profile, starts the inertial sensors, and listens on `port` for one host.
The camera feeds the encoder only while a host is connected. Answer `200`:

```json
{"stream_id": "5f1c2a9e0b7d", "port": 8081, "state": "listening",
 "video": {"encoder": "c2.exynos.hevc.encoder", "prepend_header_requested": true, "low_latency": false},
 "clocks": {"timestamp_source": "realtime", "video_timebase": "sensor", "boot_minus_mono_ns": 1234567890123},
 "camera": {"...": "the camera block"}, "imu": {"...": "the IMU header"}}
```

`stream_id`: 12 lower-case hex digits, the one the host's `HELLO` names.
`video`, `clocks`, `camera` (the [camera block](#camera-block) with
`chunk_s` `null` and `video_pts` as `video_timebase` says), `imu` (the
[IMU files'](#imu-files-easyscannerimuv1) header without `chunk` and
`dropped`; `null` without `imu_hz`): as in the phone's `HELLO`
([STREAM.md](STREAM.md#hello-1-and-64)). A refused open keeps nothing.

| Status | Why |
|---|---|
| `400` | A bad body or value; `exposure_ns` longer than a frame |
| `404` | The phone cannot stream (`stream` is `null`; the text says why) |
| `409` | A stream is open already (its id in the text); a recording is open; a scan of the app's own is open; no locked profile; `exposure_mode` not `manual` and `exposure_ns` or `iso` sent; the locked exposure is longer than a frame and no `exposure_ns` was sent; `imu_hz` above 0 without a gyroscope or an accelerometer |
| `503` | The camera is not ready, or busy with another operation; no encoder takes the sensor's aspect at `fps` within `max_long_side`; the camera refuses video next to full-size stills; an exposure that is only frozen could not be metered anew, or does not fit a frame at `fps`; the stream port cannot be opened |

A stream with no host connected for 60 s is closed as `/stream/close`
closes it, without `END`.

### `POST /stream/close`

Body `{"stream_id"}`, which may be left out. The phone stops taking frames,
sends what is queued, then a last `STATUS` and `END` (reason `close`), shuts
its side of the connection down and, once the host has closed its side or
2 s have passed, closes it. The encoder and the sensors stop, the port
listens no more, and the camera is the stills' alone again. Answered once
the stream is closed:

```json
{"stream_id": "5f1c2a9e0b7d", "state": "closed", "reason": "close",
 "frames_encoded": 1800, "frames_sent": 1796, "frames_dropped": 4, "key_frames_asked": 3,
 "queue_ms": 0, "bytes_sent": 183456789, "stills_sent": 12, "results": 0,
 "imu_dropped": 0, "prepend_header_seen": true, "boot_minus_mono_ns": 1234567890123,
 "result_latency_ms": null, "encoder_failure": null, "device": {"battery_pct": 78}}
```

The counters of the stream's last `STATUS` ([STREAM.md](STREAM.md#status-7)),
read at the close, and `reason`: how it ended (`close`; `the host ended the
stream: <its reason>`; `no host for 60.0 s`; `the node was stopped`).
Idempotent: a stream that closed already, by any of these, is answered as it
ended; with no stream at all, `{"stream_id": null, "state": "closed"}`. A
`stream_id` that is not the open stream's is `409`, one that is not a string
`400`.

Code: `app/HostedStreaming.kt` (`HostedStreamer`, `HostedStreamVideo`,
`StreamFilm`), `HostedApi.handle`, `app/StreamPairing.kt`,
`app/StreamSession.kt`, `app/HostedStream.kt`, `HostedCamera2.streamSide`,
`FilmEncoder.stream`.

## Clock

The film, the stills and the IMU samples are stamped on the phone's clocks.
The host has its own. To join them, the phone makes NTP-style exchanges with
a clock reference the host names, and logs them; the host fits the map.

### The reference

`clock` in `/record/open` is a full URL: `http://`; a host on the local
network (an IPv4 address in 10/8, 172.16/12, 192.168/16, 169.254/16 or 127/8,
`localhost`, or an mDNS name ending in `.local`); an optional port, path and
query; no user name, no fragment. Anything else is `400`.

An mDNS name is resolved by the phone on the Wi-Fi network, and only an IPv4
address that passes the same rule is connected to (the `Host` header keeps
the name); a name that resolves to anything else is a failed exchange.

The phone sends `GET` to the URL exactly as given. The reference answers
`200` with a JSON object:

| Key | Meaning |
|---|---|
| `t2_us` | Integer, µs on the reference clock: when the request arrived |
| `t3_us` | Integer, µs on the reference clock: just before the reply went out |
| `boot` | Optional integer naming the reference clock: another value is another clock (the reference restarted) |

Other keys are ignored. Any other answer (another status, a redirect
included, which is not followed; not JSON; `t2_us` or `t3_us` missing or not
an integer; a `boot` that is not an integer or `null`) is a failed exchange. The reference
clock must be monotonic; it need not be wall time.

Example, not part of the protocol: a host whose machine already serves an
exchange of its own (a rig's firmware with a monotonic clock) may pass that
machine's URL, as long as it answers `t2_us` and `t3_us`; keys beside them
are ignored, and the host logs the machine's samples itself.

### The exchanges

- `t1_ns`: the camera clock just before the request is written, once the
  connection is up, so the connection set-up is not part of the exchange.
- `t4_ns`: the camera clock once the whole reply is read.
- The requests go over the Wi-Fi network the phone listens on, also when it
  has no internet. Connect timeout 2.5 s, read timeout 3 s, and 3 s for the
  whole exchange, connect to last byte: a reference still sending after that
  is cut off. An answer over 64 KB is no clock's: it is a failed exchange.
- One exchange is made during the open (`502` when it fails: nothing is
  filmed against a clock that does not answer; it is bounded by the 3 s above,
  and other `/record` calls wait for it). Then 20 attempts, worked or failed,
  at 25 ms intervals,
  then one about every 100 ms until the close, between stretches too, and one
  at the close. Only "several a second while the recording is open" is part
  of the contract.
- A failed exchange is counted (`clock.failed`, `clock.last_error`), not
  logged, and the next is tried.
- The phone does nothing else with the reference: no health check, no
  paging of samples, no check of what answers.

### `clock_NNNN.jsonl`

One line per exchange that worked, in the order made:

```
{"k":"x","t1_ns":218388400000000,"t2_us":123456789012,"t3_us":123456789410,"t4_ns":218388408120000,"boot":3735928559}
```

| Key | Meaning |
|---|---|
| `k` | `x`: an exchange. A reader skips lines of another `k` |
| `t1_ns`, `t4_ns` | The camera clock, ns |
| `t2_us`, `t3_us` | As the reference answered |
| `boot` | As the reference answered; absent when it gave none |

Files are numbered from `clock_0001.jsonl` (at least four digits). A file is
closed once `chunk_s` of camera time has passed since its first line, and the
next line begins the next file; a time without exchanges makes no file. Each
is written as `.clock_NNNN.jsonl.part` and renamed when closed.

Reading them. Per exchange, the offset of the reference from the camera clock
is `θ = ((t2_us·1000 − t1_ns) + (t3_us·1000 − t4_ns)) / 2` ns, and the round
trip `δ = (t4_ns − t1_ns) − (t3_us − t2_us)·1000` ns. Fit offset and drift
over the recording to the exchanges with the least `δ` (a lower envelope):
1–3 ms on a quiet LAN. Split the exchanges where `boot` changes or `t2_us`
goes backwards: that is another reference clock.

Code: `app/ClockClient.kt` (`ClockClient.exchange`: `t1`, `t4`;
`ClockExchange.parse` and `line`; `LocalAddress.httpUrl`, the URL rule),
`app/ClockLog.kt` (`ClockLog` writes the files, `ClockLogger` the schedule).

A recording an app version before 0.6.0 left on the phone has its clock log
as `rig_NNNN.jsonl`, with other kinds of line beside the `x` lines: the
phone still serves those files under that name.

## Film format

### Camera block

The `camera` of a record answer: how the film is made, fixed at the open.

```json
{
  "camera_id": "0",
  "timestamp_source": "realtime",
  "video_pts": "sensor_timestamp_us",
  "active_array": [4080, 3060],
  "video_size": [3840, 2880],
  "fps": 30, "codec": "video/hevc", "bitrate": 40000000, "bitrate_mode": "vbr",
  "key_frame_interval_s": 1, "chunk_s": 5,
  "sensor_orientation": 90,
  "exposure_ns": 4000000, "iso": 200, "focus_diopters": 2.22,
  "ois": false, "zoom": 1.0,
  "intrinsics": null,
  "geometry": {"...": "..."}
}
```

| Key | Meaning |
|---|---|
| `timestamp_source` | `realtime`: `SENSOR_TIMESTAMP` is `CLOCK_BOOTTIME` (`elapsedRealtimeNanos`), the IMU's clock. `unknown`: taken as `CLOCK_MONOTONIC` (`System.nanoTime`); add the IMU header's `boot_minus_mono_ns` to reach IMU time |
| `video_pts` | `sensor_timestamp_us`: a frame's MP4 presentation time is its `ts_ns / 1000`, µs |
| `active_array` | `[w, h]` of the sensor's active array |
| `video_size` | `[w, h]` of the film: the active array's aspect (within 0.5 %), long side at most 4096, the largest the camera streams and the encoder takes at `fps` |
| `codec` | `video/hevc` where an encoder takes that size at `fps`, else `video/avc`; hardware encoders first |
| `bitrate`, `bitrate_mode`, `quality` | What the encoder was given, not what was asked: `vbr`, `cbr`, `cq` (with `quality`) or `encoder_default` |
| `key_frame_interval_s` | 1 |
| `exposure_ns`, `iso`, `focus_diopters` | What the film is shot at |
| `ois` | `true`: optical stabilisation stays on, the camera cannot switch it off |
| `zoom` | 1.0 |
| `intrinsics` | The app's [calibration](#intrinsics) when it holds at `focus_diopters`, else `null` |
| `boot_minus_mono_ns` | Added within version 1: `elapsedRealtimeNanos − System.nanoTime()` read once at the open, the IMU header's key, meaning and value; absent on a recording an earlier version left. A stream's `/stream/open` answer has the same value as `clocks.boot_minus_mono_ns` |
| `geometry` | The camera's geometry as the phone reports it, below |
| `video_color` | Added within version 1: the encoder's output colour, `{"range", "standard"}` ([CAPTURE.md](CAPTURE.md#camerajson)). A stream's `/stream/open` answer and first `HELLO` do not have it (the encoder is fed only after a host connects); its `STATUS` has it as `video_color` once the encoder has given its format, and a later `HELLO` of the same stream has it here |

`geometry`: a starting point; the host calibrates its own. Each value comes
from the camera's characteristics, or, where they lack it, from the first
capture result of the session with the encoder; `null` where the phone
reports nothing.

| Key | Meaning |
|---|---|
| `calibration` | `[fx, fy, cx, cy, s]`, `LENS_INTRINSIC_CALIBRATION`, pixels of the pre-correction active array |
| `distortion` | `[k1, k2, k3, p1, p2]`, `LENS_DISTORTION`: Android's order, not OpenCV's |
| `pose_rotation` | Quaternion `[x, y, z, w]`, `LENS_POSE_ROTATION` |
| `pose_translation` | Metres, `LENS_POSE_TRANSLATION` |
| `pose_reference` | `primary_camera`, `gyroscope`, `undefined` or `automotive` |
| `pixel_array`, `physical_size_mm` | `[w, h]` |
| `pre_correction_active_array`, `active_array_rect` | `[left, top, right, bottom]` |
| `crop_region` | `[left, top, right, bottom]` of the film's requests: in the pre-correction active array when distortion correction is off, in the active array otherwise |
| `distortion_correction` | Mode in force: `off`, `fast`, `high_quality`; `null` unknown |
| `video_stabilization` | Mode in force: `off`, `on`, `preview_stabilization`; `null` unknown |

The film's requests ask for distortion correction and video stabilisation
off where the camera offers the control; a camera without the control says
`off`. `null` means no capture result came within 1 s to read the mode from.
A pose from the film needs both off.

Code: `FilmFiles.cameraJson`, `FilmFiles.geometryJson`, `FilmSpec`,
`CameraGeometry`, `HostedCamera2.spec`, `HostedCamera2.geometry`,
`HostedCalibration.at`, `FilmEncoder.choose`, `FilmVideo.sizes`.

### `video_NNNN.mp4`

MP4 with one video track and no sound. Numbered from `video_0001.mp4` (at
least four digits) through the whole recording: a stop ends a chunk, and the
next start begins the next number. Each chunk begins with a key frame and
decodes on its own; a chunk ends at the first key frame at or after
`chunk_s` of film, which begins the next. No B-frames: the file's order is the
order of exposure. Orientation 0: rows and columns are the sensor's.
Presentation times are sensor timestamps in µs (the encoder's surface is on
the sensor time base, Android 13 and later). A container or a decoder may
rebase them: match a decoded frame to its sidecar record by its time relative
to the chunk's first frame.

### `video_NNNN.json`

The chunk's sidecar: one JSON object, its frames one to a line.

```
{"chunk":1,"file":"video_0001.mp4","codec":"video/hevc","size":[3840,2880],"frames":[
{"ts_ns":218388412345678,"frame_number":4411,"exposure_ns":4000000,"iso":200,"skew_ns":16500000,"duration_ns":33333333,"focus_diopters":2.22,"physical_id":null,"focal_length_mm":5.43,"lens_state":"stationary","intrinsic":[3125.0,3125.0,2040.0,1530.0,0.0]}
]}
```

One record per frame of the MP4, in its order. Every value is that frame's
capture result's; `null` where it reported nothing.

| Key | Meaning |
|---|---|
| `ts_ns` | `SENSOR_TIMESTAMP`: the start of the first row's exposure, camera clock |
| `frame_number` | Camera2's frame number |
| `exposure_ns`, `iso` | As shot |
| `skew_ns` | `SENSOR_ROLLING_SHUTTER_SKEW`: from the start of the first row's exposure to the start of one past the last row's, so sensor row `r` of `R` starts `skew_ns·r/R` after the first, and image row `y` of `H` (its sensor rows binned) `skew_ns·(y + ½)/H` after it, for an image that spans the sensor's height (no crop, zoom or stabilisation) and whose row 0 is read first (android/README.md → Frame metadata). 0 for a global shutter |
| `duration_ns` | `SENSOR_FRAME_DURATION` |
| `focus_diopters` | `LENS_FOCUS_DISTANCE`; 0 on a fixed lens |
| `physical_id` | The lens of a logical camera; `null` on a camera of one lens |
| `focal_length_mm` | `LENS_FOCAL_LENGTH` |
| `lens_state` | `stationary` or `moving` |
| `intrinsic` | `[fx, fy, cx, cy, s]` of this frame's result, or `null` |

A frame whose result never came is listed with its time from the MP4 and
`null` for the rest. The sidecar is written once its chunk is complete and
every frame has its result, or once results 1 s later have come without it,
or at the close.

Code: `FilmFiles.sidecarJson`, `FilmFrame`, `FilmSidecars`, `ChunkCutter`,
`FilmEncoder`, `HostedCamera2.onRepeating`.

### IMU files: `easyscanner.imu.v1`

`imu_NNNN.bin`, with `imu_hz` above 0. The same format as a guided scan's
`imu.bin` ([SCAN_SESSION.md](SCAN_SESSION.md)); this section defines it for
both.

| Bytes | |
|---|---|
| 0–7 | Magic `ESIMU01\n` |
| 8–11 | `u32` little-endian `n`, the header's length |
| 12 … 12+n | The header: UTF-8 JSON, padded with spaces so that `12 + n` is a multiple of 8 |
| then | Records of 24 bytes, little-endian: `i64 t_ns`, `u32 kind`, `f32 x`, `f32 y`, `f32 z` |

numpy: `np.frombuffer(b, np.dtype([('t','<i8'),('kind','<u4'),('x','<f4'),('y','<f4'),('z','<f4')]), offset=12+n)`.

| `kind` | Sensor | Unit |
|---|---|---|
| 1 | Gyroscope (`TYPE_GYROSCOPE`, the system's bias estimate removed) | rad/s |
| 2 | Accelerometer (`TYPE_ACCELEROMETER`, gravity included) | m/s² |
| 3 | Gyroscope uncalibrated: the raw rate, without the bias correction (Android's bias estimate is not kept) | rad/s |
| 4 | Accelerometer uncalibrated | m/s² |

Axes are Android's sensor frame ([tilt](#tilt-get-tilt)). `t_ns` is the
event's `SensorEvent.timestamp`, `CLOCK_BOOTTIME`. Each kind is in time
order; the kinds come interleaved in batches: sort by `t_ns`. A recording
writes kinds 3 and 4 where the phone has those sensors, beside 1 and 2.

The header has one dialect for both writers. A writer sets the keys of its
column; a reader ignores keys it does not know.

| Key | Value | `imu_NNNN.bin` | `imu.bin` |
|---|---|---|---|
| `schema` | `easyscanner.imu.v1` | yes | yes |
| `clock` | `boottime` | yes | yes |
| `requested_hz` | Integer: the rate asked of the sensors | yes | yes (200) |
| `camera_timestamp_source` | `realtime` or `unknown`, as `timestamp_source` | yes | yes |
| `boot_minus_mono_ns` | Integer or `null`: `elapsedRealtimeNanos − System.nanoTime()`, read at the open | yes | yes |
| `sensors` | Array, one object per kind: `kind`, `name`, `vendor`, `version` (may be absent), `resolution`, `max_range`, `min_delay_us` | yes | yes |
| `chunk` | The file's number, from 1 | yes | no |
| `dropped` | Samples lost to a full buffer since the recording opened, as this file began: a running total | yes | no |
| `camera_id` | The camera the session used | no | yes |
| `camera_to_imu_base_ns` | Integer or `null`: `t_imu = t_cam + camera_to_imu_base_ns + offset`, the app's guess of the two clocks | no | yes |
| `calibration` | The camera↔IMU calibration known at the open (an `imu_calib.json` entry), or `null` | no | yes |
| `record`, `kinds`, `frame`, `order`, `camera_clock` | Sentences for a person; not to be parsed | no | yes |

A recording's IMU files are numbered from `imu_0001.bin`, a sequence of their
own. Every 100 ms the samples collected go into the file under way; a file is
closed once it holds `chunk_s` of sensor time, and at the close. No file is
made without a sample. The files, read in order, are one stream. Each is
written as `.imu_NNNN.bin.part` and renamed when complete. `run.json` has the
true totals: a loss after the last file began is in no header.

Code: `app/ImuFiles.kt` (`ImuFiles.header`, `preamble`, `ImuChunks`),
`app/ImuSource.kt`, `HostedRecorder.listen`, `drainImu`, `closeImu`;
`core/algo/src/imu_record.rs` (`header`, `ImuRecorder`, `read`),
`core/algo/src/imu.rs` (`start_recording`), `ImuSource.describe`.

### `run.json`

Written at the close: the last file of a recording.

```json
{
  "ended_utc": "2026-12-21T12:03:04Z",
  "outcome": "done", "reason": "",
  "video_chunks": 6, "clock_chunks": 7,
  "physical_ids": [],
  "film": [{"t_start_ns": 218388400000000, "t_end_ns": 218418400000000}],
  "imu_chunks": 6, "imu_samples": 48231, "imu_dropped": 0
}
```

| Key | Meaning |
|---|---|
| `outcome`, `reason` | `done`, or `failed` and why |
| `video_chunks`, `clock_chunks` | Complete files of each |
| `physical_ids` | As in the record answer |
| `film` | Each stretch filmed, from start to stop on the camera clock; a stretch still running at the close ends there |
| `imu_chunks`, `imu_samples`, `imu_dropped` | With `imu_hz` above 0: the totals |

Code: `FilmFiles.runJson`, `HostedRecorder.close`.

## Changes from the wire before version 1

Every difference between the wire app versions up to 0.5 answered and
version 1, which the app answers from 0.6.0: the history a host written for
the old wire needs.

| Where | Before | Version 1 |
|---|---|---|
| `/status` | `app`: another app's name, whose wire the old one imitated | `"app": "easyscanner"`, `"protocol": "easyscanner.hosted"`, `"protocol_version": 1` |
| `/status`, `/capabilities` | `"vendor": "easyscanner"` | removed |
| `/status` | `version` | `app_version` |
| `/status` | `shots.exposing` (always 0), `running` (always true) | removed |
| `/status` | no `device.thermal` | `device.thermal` |
| `/capabilities` | `jpeg_sizes`: `["4080x3060", …]` | `still_sizes`: `[[4080, 3060], …]` |
| `/capabilities` | `analysis_size` | `preview_size` |
| `/capabilities` | no calibration | `intrinsics` |
| `/capabilities` | refusal only as `503` from `/record` routes | also `record_refusal`; `record` is `null`, not absent, where the phone cannot record |
| `/capabilities` | `record.version: 2`; `files` lists `rig_NNNN.jsonl` | `record.version: 3`; `clock_NNNN.jsonl` |
| `/lock`, `/profile` | answer has `notes: []`, `issues: []` | removed |
| `/lock`, `/profile` | a bad hint or patch is `503` | `400` |
| Shot record | calibration under `easyscanner.intrinsics` | `intrinsics` |
| `GET /shots/{id}.jpg` | `X-Shot-Sha256`, `X-Shot-Width`, `X-Shot-Height` | `X-Sha256`; width and height are in the record |
| Preview | `GET /video` | `GET /preview` |
| Tilt | `GET /sensors.json`: `rot_vector` `[qx, qy, qz, qw, accuracy]` and `accel`, each with a wall-clock time in ms | `GET /tilt`, [own layout](#tilt-get-tilt) |
| `/record/open` | `rig`: required, a rig's address | `clock`: optional, a URL |
| `/record/open` | the rig's `GET /health`, `capabilities.poses` (`409`), probe of `GET /poses` | one exchange with the clock URL (`502`) |
| `/record/open` | `rec_id` `open`, `start`, `stop`, `close` accepted | refused, `400` |
| Exchanges | `GET /poses?after=&max=256`: samples paged, events, gaps, restarts detected | `GET <clock>`: exchanges only |
| Record answer | `rig`: `address`, `pose_hz`, `polls`, `samples`, `reboots`, `last_delay_ns`, `last_error` | `clock`: `url`, `exchanges`, `failed`, `last_delay_ns`, `last_error`; `null` without a clock |
| Clock log | `rig_NNNN.jsonl`: `x`, `s`, `ev`, `gap`, `cmd`, `reboot` lines | `clock_NNNN.jsonl`: `x` lines only |
| Camera block | the phone's geometry as `intrinsics` | as `geometry` |
| Camera block | no calibration, no `video_pts` | `intrinsics` (the app's calibration or `null`), `video_pts` |
| Record files | `X-File-Sha256` | `X-Sha256` |
| `run.json` | `rig_segments`, `rings: []` | `clock_chunks`; no `rings` |
| `imu.bin` (core) | `clock` a sentence; `sensors` an object by name; no `requested_hz` | as the recording's files |

### Added within version 1

Backward-compatible additions to version 1; nothing is removed or redefined, a
host that does not know them ignores them, and a host that wants them checks
for the key (a phone from before them lacks it).

| Where | Addition |
|---|---|
| `GET /calibration`, `GET /calibration/{name}` | The [calibration files](#calibration-get-calibration); `capabilities.calibration` lists them |
| Shot record | `paired` |
| `/status` `device` | `manufacturer`, `model`, `sdk_int`, `phone_number` |
| Camera block (`/record/open` and every record answer) | `boot_minus_mono_ns` |

Unchanged: the routes of profile, shots and recording other than those
above, their bodies, statuses and states; the shot record otherwise; the
film, sidecar and IMU byte formats; file naming and the `.part` rule.

## Migration

The app switched in one version, 0.6.0: every row of the table at once, no
aliases for the old names. PC hosts written for the old wire move this way:

1. **Accept both.** A host tells them apart by `/status`: the old wire says
   `"vendor": "easyscanner"`; version 1 says `app` `easyscanner` and
   `protocol` `easyscanner.hosted`, with the `protocol_version` the host
   knows. A phone that says `easyscanner.hosted` with a `protocol_version`
   the host does not know is refused with that reason.
2. **Give a clock URL.** For a recording the host passes a URL that answers
   `t2_us` and `t3_us` ([The reference](#the-reference)) and logs any
   machine samples itself.
3. **Fetch what older phones left.** A phone from 0.6.0 on still serves the
   files of recordings an earlier version left on it, under their old names
   (`rig_NNNN.jsonl`), so nothing waiting to be fetched is stranded or
   deleted.
4. **Drop the old wire** once no phone speaks it: `vendor`,
   `easyscanner.intrinsics`, `rig` in the open, a phone's `rig_NNNN.jsonl`.

A host that knows only the old wire does not work with a phone from 0.6.0 on:
update the host first.

## Code

| Part | Where |
|---|---|
| HTTP server | `app/HostedHttp.kt` |
| Routes, status, shots, preview | `app/HostedApi.kt` |
| Profile rules | `app/HostedApi.kt` (`HostedProfile`, `HostedControls`) |
| Tilt, the app's calibration in the answers | `app/HostedApi.kt` (`HostedTilt`, `HostedCalibration`) |
| Camera, stills, preview, tilt, device | `app/HostedCamera2.kt` |
| JPEG pairing | `app/StillPairing.kt` |
| Recording | `app/HostedRecording.kt` |
| Stream | `app/HostedStreaming.kt`, `app/StreamPairing.kt`; the connection `app/StreamProtocol.kt`, `app/StreamQueue.kt`, `app/StreamSession.kt`, `app/HostedStream.kt` ([STREAM.md](STREAM.md)) |
| Encoder, chunks, sidecars | `app/FilmEncoder.kt`, `app/FilmVideo.kt`, `app/FilmFiles.kt` |
| IMU files | `app/ImuFiles.kt`, `app/ImuSource.kt`, `core/algo/src/imu_record.rs` |
| Clock exchanges | `app/ClockClient.kt` (`ClockClient`, `ClockExchange`, `LocalAddress`), `app/ClockLog.kt` (`ClockLog`, `ClockLogger`) |
| The mode's service and screen | `app/HostedService.kt`, `app/HostedActivity.kt` |
| The room over the picture | `app/RoomPose.kt`, `app/RoomPieces.kt`, `app/RoomLayer.kt`, `app/RoomView.kt` |
| The app's calibration | `core/algo/src/config.rs`, `core/algo/src/geom.rs` |

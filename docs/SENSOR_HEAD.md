# SensorHead: one sensor layer on the phone

A design, not built yet (2026-12-21, written at `584666b`, app 0.7.0). It
maps the phone's sensor code as it is, says what one layer should own and
emit, and orders the steps that get there with the app working after each.

Paths: `app/` is `android/app/src/main/java/com/rawmechatronics/easyscanner/`,
`core/` is `android/core/`; a bare `Name.kt` is in `app/`. Unlike the other
documents this one cites lines, as they are at `584666b`; they will drift.
The iOS app lives in a private repository: it is summarised, not quoted.

## The recommendation in short

1. **No new record model.** A frame is a sidecar record (`FilmFrame`), the
   same text in a `FRAME`; a still is a `stills.jsonl` line, the same object
   in a `STILL`; IMU is `easyscanner.imu.v1`; a clock exchange is an `x`
   line; a camera is the camera block. SensorHead emits those.
2. **SensorHead is a few shared parts plus one owner per process** (camera
   lease, clock, IMU), not one class that does everything. Both camera
   drivers, the scan screen's and the hosted mode's, stand on the parts.
3. **Hosted mode keeps its own driver** (locked profile, blocking HTTP
   calls, reopen after a loss). A merge into one driver is not worth its risk
   now; section 3 says when to revisit.
4. **The duplication that costs is in the middle:** three camera blocks, two
   still pairers, two copies of the phone's half of a stream, two
   `boot_minus_mono` reads, two clock fits in Rust. Each has a difference a
   host can see (section 1.3). They go first.
5. **Rust shares what the host and iOS can use:** the record types and one
   clock fit in `easyscanner-stream`; `scan-algo` keeps the frame-time model.
   Pairing results with buffers stays Kotlin: it is a Camera2 artefact.
6. **Multi-camera and LiDAR come later**, into the places capture.v1 and
   stream.v1 already reserve. Not in the first steps.

## 1. Today

### 1.1 Who does what

Feeds: **E** the phone's engine, **D** a device capture, **H** the hosted
API (stills, recordings, preview), **HS** the hosted stream, **P** the
phone-led stream.

| Owner | What it does | Feeds |
|---|---|---|
| `CameraController` (895 lines) | The scan screen's Camera2 session: TextureView preview, YUV analysis reader, JPEG stills, one film slot (`CaptureFilm`, :216-251); auto or the settings' manual exposure and focus; rebuilt on every analysis size the governor picks | E, D, P |
| `HostedCamera2` (1440 lines) | Hosted mode's own Camera2 session: 640-wide YUV → JPEG preview, full-size JPEG stills, one encoder for a recording or a stream; metering and locked profile with a settle check; reopen with back-off; its own `ImuSource` (:217) and `/tilt` listeners (:227-228) | H, HS |
| `FilmEncoder`, `ChunkCutter`, `FilmSidecars` | MediaCodec film: MP4 chunks with sidecars, or live outputs for a stream. Shared by every film | D, H, HS, P |
| `filmFrame` (FilmEncoder.kt:35-50) | Capture result → frame record; the one function both drivers use | all |
| `FrameMetaStore` | Analysis image ↔ record, for `nativeProcess` (1 µs, else the newest, :57-67) | E |
| `StreamPairing` | Encoder output ↔ record, ¼ frame (:43), 100 ms wait (:125) | HS, P |
| `StillPairing` | JPEG ↔ result by time, else by order where unambiguous (:103-114) | H, HS |
| `ImuSource` | Gyroscope and accelerometer, drained by one consumer only (:148-170). Two instances: MainActivity.kt:174, HostedCamera2.kt:217 | E, D, H, HS, P |
| `ImuFanOut` (ImuFiles.kt:247-273) | One drain to the engine and a copy to the capture's files | E, D |
| `ClockClient`, `ClockLog` | HTTP exchanges with a host's reference during a hosted recording | H |
| `StreamSession` | The in-stream clock pings and `CLOCK_DONE` | HS, P |
| `DeviceCapture` | capture.v1 on the phone: film set-up, camera block, still lines, IMU tap | D |
| `PhoneLed` | Phone-led film set-up, `HELLO`, camera block, Wi-Fi lock | P |
| `HostedStreamer.Stream` (HostedStreaming.kt:308-658), `RemoteEngine` | The phone's half of stream.v1, one per way of connecting | HS / P |
| `HostedRecorder` | Recording files, its own IMU drain (HostedRecording.kt:304-319) | H |
| `MainActivity` | Wires IMU, engine and camera (:174-195); starts and stops the IMU (:253, :300); runs the governor (:310-313, :378-395); routes stills to the engine, the capture or the PC (:429-474) | E, D, P |
| `HostedService` | Holds `HostedCamera2` (:140); `active` (:264) keeps the scan screen off the camera (MainActivity.kt:235-239) | H, HS |

Already shared, and to keep: `CameraInfo.query` (both drivers), `filmFrame`,
`cameraGeometry`, `FilmEncoder`, `FrameResults` (FilmVideo.kt:193-223), and
the hosted seams `HostedCamera` (HostedApi.kt:355), `HostedVideo`
(HostedRecording.kt:42), `HostedStreamVideo` (HostedStreaming.kt:83),
`StreamVideoSink` (HostedStreaming.kt:50) and `HostedImu` (ImuFiles.kt:31),
behind which the hosted code is tested on the JVM with fakes.

The two drivers come from two products: `CameraController` from the scan
app (v0.1), `HostedCamera2` from the Orbiter rig's "node" (2026-11-15,
`128a2d5`). The 0.7.0 work added a film and a stream to each.

### 1.2 Where two owners do one job

| Job | Owners | How they differ |
|---|---|---|
| Session and device life | CameraController.kt:586-706; HostedCamera2.kt:262-467, 1254-1318 | Posted calls vs blocking `onCamera`/`await`; stills shrink first vs the encoder drops first; only hosted reopens after a loss (:241-258) |
| Request policy | CameraController.kt:719-761; HostedCamera2.kt:476-521 | Only the scan camera pins `CONTROL_AE_TARGET_FPS_RANGE` (:733). A still inside a film: `TEMPLATE_STILL_CAPTURE` (CameraController.kt:530) vs `TEMPLATE_VIDEO_SNAPSHOT` (HostedCamera2.kt:818) |
| Record fan-out | CameraController.kt:362-373, 539-552, 801-813; HostedCamera2.kt:523-531, 833 | Same `filmFrame`, routed by hand in five places |
| Still pairing | CameraController.kt:547-552, 776-792 (exact time, 5 ms sleep-poll up to 300 ms); `StillPairing` | Only `StillPairing` handles a camera whose JPEGs carry no sensor time |
| Still record | DeviceCapture.kt:280-305; RemoteEngine.kt:273-288; HostedStreaming.kt:582-606 | Phone-led `STILL` has no `intrinsics`; `paired` is filled differently |
| Camera block | HostedCamera2.kt:1328-1356 (waits for a fresh result); DeviceCapture.kt:254-277 (`film.latest`); PhoneLed.kt:203-232 (no result) | Phone-led lacks crop, modes and `video_color` |
| Encoder set-up | HostedCamera2.kt:999-1041 and 1121-1167 (one loop, twice); PhoneLed.kt:114-118; DeviceCapture.kt:169-203 | "One encoder per camera" is `encoderFree` (HostedCamera2.kt:1107-1111) in one driver, the single `film` slot plus MainActivity.kt:1495 in the other |
| Clocks | HostedCamera2.kt:183-185, 209; PhoneLed.kt:119-124; DeviceCapture.kt:61-64, 191-197; CaptureFiles.kt:235 (bracketed read); ImuSource.kt:198 (one plain read) | Sleep is checked three times: CameraController.kt:604-611, RemoteEngine.kt:358-361, HostedStreaming.kt:439-441 |
| IMU drains | `ImuFanOut` (FrameProcessor.kt:120), HostedRecording.kt:304-319, HostedStreaming.kt:520-547, RemoteEngine.kt:571-598 | Single-consumer by contract; `listen` drops what is undrained and resets `dropped` (ImuSource.kt:110-126) |
| Phone's half of a stream | HostedStreaming.kt:438-451, 483-547, 609-632; RemoteEngine.kt:356-401, 498-598 | Line-for-line copies: outputs, codec configuration, results, stills held behind their `FRAME`, IMU messages, `STATUS` keys, the sleep offset |
| Calibration files, device status | HostedCamera2.kt:1209-1227, 1386-1413; PhoneLed.kt:185-194, 235-265 | Copies |
| Clock fit (Rust) | core/stream/src/clock.rs:188 (bins, drops outliers; live.rs:1412, 1550); core/host/src/capture.rs:286-334 (1 s windows, keeps outliers; record.rs:290, replay.rs:505) | Two answers for one capture |

The three frame pairings (`FrameMetaStore`, `FilmSidecars`, `StreamPairing`)
are not duplication: each joins the records to another buffer stream
(analysis images, filed encoder outputs, streamed encoder outputs) on one
`FrameResults`, with tolerances that differ for reasons (exact; Android 12's
monotonic film; ¼ frame). A film is either filed or streamed, so every frame
is already paired once per buffer stream. What is duplicated is the record's
routing and the stills' pairing.

### 1.3 Bugs and risks

| # | What | Evidence | Status |
|---|---|---|---|
| R1 | Phone-led stills fail on a camera whose JPEGs do not carry the sensor time: the scan camera pairs a JPEG with its result only by an equal timestamp, so the still loses its tag; `RemoteEngine.still` drops a still without a tag, and the host's `STILL_REQUEST` times out. Hosted pairs such a camera by order | CameraController.kt:549, 776-777, 785-792; RemoteEngine.kt:274; StillPairing.kt:103-114 | Fixed in step 5 (`StillShots`: the scan camera pairs through `StillPairing`, by order where nothing can be confused; `StillPairingTest`) |
| R2 | The phone-led `HELLO` builds its camera block without a capture result: `crop_region`, `distortion_correction` and `video_stabilization` are `null` and `video_color` is absent, where a device capture of the same film has them. A pose from the film needs both modes off (HOSTED.md, "Camera block"); the host cannot tell | PhoneLed.kt:223, 230; DeviceCapture.kt:270-276 | In the code |
| R3 | A hosted recording writes `boot_minus_mono_ns` from two reads: the IMU header's from one plain read, the camera block's from the bracketed one. CAPTURE.md "Clocks" promises the bracketed read | HostedRecording.kt:242, 288; ImuSource.kt:198; HostedCamera2.kt:997 | Fixed in step 1 (`SensorClock`; one read for both) |
| R4 | Hosted `/lock`'s autofocus timed out once in a dark scene (4 s). Likely contributors, not proven: metering pins no frame rate, so AE may slow the frames and each AF step; the preview is JPEG-compressed ten times a second on the camera thread, which also delivers the results the lock waits for. Both are known Camera2 pitfalls: other Camera2 code pins the frame rate while metering for this reason, and a 125 ms preview compression on the camera thread has timed locks out before | HostedCamera2.kt:476-521, 701-707, 234, 910-927 | Fixed in step 3: the frame rate pinned while metering, the preview off the camera thread; on the A23 /lock went from 33/40 to 12/12 in the dark. The preview's NV21 copy still runs on the camera thread every 100 ms: measured in step 6, it holds one capture result in three back 40–50 ms (STREAM.md, "Keeping the delay down") |
| R5 | Two clock fits in the host: a stream's live `run.json` clock comes from one, its replay's from the other, and only the first drops outliers | core/stream/src/clock.rs:188; core/host/src/capture.rs:286 | In the code |
| R6 | One `ImuSource` drained by two consumers splits the samples between them, and one consumer's `listen` resets the other's counters. Safe today only because each mode has one consumer; a local engine beside a PC stream, or a recording beside a stream, would break it silently | ImuSource.kt:115-126, 148-170 | Fixed in step 7 (one source, a cursor per consumer); phone-led still drains the scan's cursor |
| R7 | The camera passes between the scan screen and hosted mode by a UI rule and an asynchronous close: the hosted camera can open while the scan camera still holds the device, and recovers only through its 1 s reopen back-off | MainActivity.kt:235-239, 252; CameraController.kt:578; HostedCamera2.kt:241-258 | Fixed in step 4 (`CameraLease`); the drivers' close callbacks remain (a pause within milliseconds of a resume can release early) |
| R8 | The A23 crops smaller streams from the corner of the largest. Hosted's 640-wide YUV preview runs beside a 1440×1080 film and 4080×3060 stills; if the quirk reaches them, `/preview` and the hosted screen's overlay show a corner | CameraController.kt:71-78; HostedCamera2.kt:133-139, 405-413 | To check on the A23 |
| R9 | A still taken for a phone-led `STILL_REQUEST` is a `TEMPLATE_STILL_CAPTURE` request that also feeds the film; the frame interval around it may jump. Hosted uses `TEMPLATE_VIDEO_SNAPSHOT` for that case | CameraController.kt:530; HostedCamera2.kt:818 | To check in a host's sidecar. From the code (step 5): the still's request pins the film's frame rate as every request does, but a frame cannot be shorter than its slowest output's minimum frame duration, and the A23's 4080x3060 JPEG takes 66 ms, so that frame should be about two frame times long, whichever template. Its record is the film's like any frame's (`ResultTap`): its `duration_ns` and the gap to its neighbours' `ts_ns` show it |
| R10 | A logical camera can switch lenses mid-film; every record says `physical_id`, nothing acts on a change, and the calibration is per camera id | FilmEncoder.kt:45 | Latent; matters for multi-camera |

## 2. The target

### 2.1 What SensorHead owns

```
SensorHead (one per process)
  CameraLease ── which mode holds the camera devices; a new holder waits for the old one's close
  SensorClock ── camera clock, boot_minus_mono (bracketed), video timebase, "the phone slept"
  ImuSource ──── one listener at the fastest rate asked; one cursor per consumer
  a camera driver per open camera, one mode at a time:
     ScanCamera (CameraController)              HostedCamera (HostedCamera2)
       auto/settings control, the governor        locked profile, reopen, blocking calls
       preview, analysis, stills, film slot       small YUV preview, full stills, film slot
     shared parts: RequestPolicy · ResultTap · FilmSlot · StillPairing · CameraBlock
  emits: frame records · stills with records · encoder outputs · IMU batches · clock exchanges
     │
  consumers: FrameProcessor · DeviceCapture · HostedRecorder · StreamUplink (hosted and phone-led)
```

| Part | Its job | Replaces |
|---|---|---|
| `CameraLease` | One holder of the camera devices per process; `acquire` returns once the last holder's close has run | The UI rule and its race (R7) |
| `SensorClock` | `cameraNow`, `bootMinusMono` (the tightest of three bracketed reads), `timestampSource`, the monotonic-film rule (Android < 13 and `realtime`), `slept(then, now)` | The clock lines of 1.2 (R3) |
| `ImuSource`, one per process | `cursor(hz, kinds, startAt)`: each consumer drains its own cursor over one ring; the sensors run at the fastest rate any cursor asked for; `dropped` per cursor | The two instances (R6). `ImuFanOut` may stay: one thread feeding the engine and the capture is right as it is |
| `RequestPolicy` | The keys both drivers set: geometry off (OIS, stabilisation, distortion correction), the frame rate pinned (also while metering), JPEG orientation and quality. Writes into a key-value sink, so it tests on the JVM | CameraController.kt:732-743; HostedCamera2.kt:477-481 (R4) |
| `ResultTap` | Per capture result of a request that fed the analysis stream or the film: one `filmFrame`, then to the sinks registered (engine meta, film sidecars or stream pairing, still pairing) | The five hand routes of 1.2 |
| `FilmSlot` | The encoder's place in a session, one per camera: output with `TIMESTAMP_BASE_SENSOR`, clocks, monotonic offset, stretches, refusal, and "start at the first size the camera takes" | `CaptureFilm`, HostedCamera2's encoder fields (:193-209) and its two set-up loops |
| `StillPairing` (exists) | The one JPEG ↔ result pairer | The scan camera's map and poll (R1) |
| `CameraBlock` | One builder: `FilmSpec`, geometry from a fresh result, video colour, the calibration at the focus | Three builders (R2) |
| `StreamUplink` | The phone's half of stream.v1, either way of connecting: pairing with the clock offset and its sleep update, `FRAME` and `CODEC_CONFIG`, a `STILL` held behind its `FRAME`, `IMU` messages, `STATUS` keys, `CALIBRATION` kept | The copies in `RemoteEngine` and `HostedStreamer.Stream`, which keep only what differs (engine control; routes and listening) |

SensorHead does not own the governor or the scan's choice of sizes (the scan
driver's policy), the engine, the files of a capture or a recording, the
HTTP routes or the screens.

### 2.2 What it emits

Every record is one the documents already define; SensorHead makes each once.

| Record | Defined in | Kotlin today | Goes to |
|---|---|---|---|
| Frame record | HOSTED.md "video_NNNN.json" | `FilmFrame` (FilmFiles.kt:81), `filmFrame` | Sidecar line; `FRAME` record (`FilmFiles.frameJson`); the engine's `FrameMeta` (FrameMetaStore.kt:9-17, then core/algo/src/rolling.rs:89) |
| Still | CAPTURE.md "Stills"; STREAM.md "STILL" | `Still` (CameraController.kt:203), `CaptureStill` (CaptureFiles.kt:50) | `stills.jsonl` line; `STILL` object (the line without `n` and `file`, plus `error`); `PHOTO_ADD` |
| IMU sample | HOSTED.md "IMU files" | `HostedImu.drain` batches | `imu_NNNN.bin`; `IMU`; `nativeImu` |
| Clock exchange | HOSTED.md "clock_NNNN.jsonl" | `ClockExchange` (ClockClient.kt) | `x` lines; `CLOCK_DONE` |
| Camera block | HOSTED.md "Camera block", CAPTURE.md additions | `FilmSpec` + `CaptureFiles.camera` | `capture.json`, `HELLO`, the record answer |
| Reserved, unused | CAPTURE.md "Reserved"; STREAM.md types 12 and 13 | none | `camera` key and `cameras/<key>/`; `depth/` and `DEPTH`; `RAW_FRAME` |

The record carries exposure, skew and duration per frame because they
change: the A23's skew is 20.09 ms at 1440×1080, and the governor moves the
scan to 960×720, possibly another sensor mode.

### 2.3 The consumers' interfaces

```kotlin
/** What a camera driver hands on; called on the camera's or the still's thread, never blocks. */
interface FrameSink {
    fun record(f: FilmFrame) {}                                   // each request that fed the analysis stream or the film
    fun still(s: Still) {}                                        // a JPEG with its record and tag (StillPairing)
    fun stillFailed(tag: String?, why: String, fatal: Boolean) {}
}
// encoder outputs: StreamVideoSink as it is; IMU: HostedImu as it is, implemented by a cursor
```

| Consumer | Takes |
|---|---|
| `FrameProcessor` (engine) | The analysis `ImageReader`; `FrameSink.record` into its `FrameMetaStore`; an IMU cursor, drained through `ImuFanOut` |
| `DeviceCapture` | A `FilmSlot` filed by `FilmEncoder`; `FrameSink.still`; the engine's IMU batches through `ImuFanOut` |
| `HostedRecorder` | `HostedVideo` and `HostedImu`, as now |
| `StreamUplink` (in `RemoteEngine`, `HostedStreamer`) | `StreamVideoSink`, `FrameSink.still`, an IMU cursor, `SensorClock` |

### 2.4 Shared or per platform

| Piece | Where | Why |
|---|---|---|
| Camera session, requests, encoder | Kotlin (Camera2, MediaCodec); Swift (AVFoundation, ARKit, VideoToolbox) | Platform APIs; where the optimisations pay |
| Pairing results with buffers (frames, encoder outputs, JPEGs) | Kotlin only | Camera2 hands results and buffers on two threads. A `CMSampleBuffer` or an `ARFrame` carries its own metadata, and a photo answers by its settings' id. Per-frame JNI would cost more than the ~150 lines it saves |
| Record schemas | The documents and golden fixtures; reference types in Rust `easyscanner-stream` | Extend the fixtures of `android/tools/stream_fixtures.py` to a sidecar, a `stills.jsonl` line and an IMU header; the Kotlin and Swift writers are tested against them; the Rust types (moved from core/host/src/capture.rs:189, 231, 337) read them |
| Clock exchanges | Made on each phone; fitted only in Rust, `easyscanner_stream::clock::fit` | One fit for live, record and replay (R5); no fit on a phone |
| Frame time: mid-exposure, rolling shutter, the gyroscope join | `scan-algo` (rolling.rs, imu.rs), as now | Already shared; iOS takes it up once it gives exposure and readout |
| imu.v1 files | `scan-algo` imu_record.rs (Rust); `ImuFiles` (Kotlin) | Kotlin writes per batch without JNI; iOS can write through Rust |
| Stream, phone side | Kotlin as it is; Rust for iOS | Kotlin's is done and tested both ways. For iOS, promote the host tests' Rust phone (core/host/tests/live_e2e.rs) into `easyscanner-stream`, so framing, queue and clock are the host's own |
| IMU units and axes | Per platform | The iOS writer turns CoreMotion's g, and its sign, into imu.v1's m/s² in Android's sensor frame; check with a phone lying still |

`easyscanner-stream` rather than a new crate: it is pure Rust with one
dependency (`serde_json`), the host links it already, and an iOS staticlib
can. `scan-algo` stays "what a scan may trust" (SHARED_CORE.md).

### 2.5 The iOS counterpart

Today the iOS app has two camera owners that never run at once, switched by
its scan view: the laser mode on AVFoundation (one session, one video data
output, focus locked by lens position, exposure on auto, stills cut from
video frames) and the LiDAR mode on its own ARKit session with scene depth.
CoreMotion runs at 100 Hz, matched to frames through host time. It keeps no
film, no per-frame file and no IMU file, has no network, and links
`scan-algo` without `imu_record` or `rolling`. That is Android's shape: two
drivers, one at a time. SensorHead on iOS is the same parts:

- **Clock:** host time in ns. A frame's presentation time, converted from
  the session's synchronisation clock, and CoreMotion's and ARKit's
  timestamps are all host uptime. One `timestamp_source` name for it
  (reserved in CAPTURE.md).
- **Frame record:** `ts_ns`; `exposure_ns` and `iso` from the sample
  buffer's EXIF attachment; `intrinsic` from the intrinsic-matrix
  attachment; `duration_ns` from the format; `skew_ns` `null` until measured
  (iOS gives no readout time); the focus as a new key `lens_position` (iOS
  gives 0–1, not diopters), `focus_diopters` `null`. New keys are allowed
  within v1.
- **IMU:** kinds 1 and 2 of imu.v1, converted as in 2.4, at 100–200 Hz.
- **LiDAR:** scene depth (Float32 with its confidence map, about 256×192) at
  its frame's time, into the reserved `depth/depth_NNNN.bin` with sidecars
  and stream type 12 `DEPTH`. Specified with the first iOS capture, not
  before.
- **Order:** a device capture first (the host's replay checks the records),
  the stream second.

### 2.6 What not to build

- No new record format or version: capture.v1, stream.v1 and imu.v1 as they are.
- No event bus or plug-in registry: five known consumers, plain interfaces.
- No single camera driver for both modes now (section 3).
- No Rust or JNI camera pipeline or pairing on Android; no port of the
  Kotlin stream code to Rust.
- No clock fit on the phone; no third clock transport.
- No second encoder per camera (a device capture beside a phone-led
  stream): the host writes the stream's capture.
- No multi-camera, Android ToF depth, `RAW_FRAME` streaming or ARCore in
  these steps.

## 3. Hosted mode's camera: merge or keep

| | Scan screen | Hosted mode |
|---|---|---|
| Preview | TextureView at the analysis size | 640-wide YUV → JPEG, 10 a second, for `/preview` and its screen |
| Analysis stream | YUV at the governor's size | None |
| Control | Auto, or the settings' values; continuous AF until the Focus step | Metering, then a locked profile with a settle check, white-balance gains, torch |
| Stills | Largest of the analysis aspect, in one request with the analysis frame and the film | Full size on the locked profile; in a stream, with the next film frame |
| Film | The analysis size (the A23's crop rule), for a device capture or phone-led | Its own size up to 4096, for a recording or a stream |
| Calls | Posted, with callbacks | Blocking, from HTTP threads |
| A lost camera | Reopened on resume | Reopened with back-off, the profile restored |

| Option | For | Against |
|---|---|---|
| A. One driver, two policies | One session code; one place for every Camera2 quirk; "one sensor layer" read literally | Rewrites ~2300 lines that run end to end on a phone today; two thread models to reconcile; HOSTED.md's contract is tested at length (`HostedApiTest`, `HostedRecordTest`) and every edge of it would move |
| **B. Two drivers on shared parts** | Most of the duplication goes (1.2), at low risk, step by step; each driver keeps a policy of a few hundred lines; it is iOS's shape too, where ARKit and AVFoundation cannot be one session | Two session builders remain; a quirk in building a session is still fixed twice |

**Recommendation: B.** The strongest case for A is drift: the two drivers
already differ in the frame-rate pin, the still template and the camera
block, and each new Camera2 quirk will land in one of them first. B answers
that by moving exactly those into the parts (`RequestPolicy`, `CameraBlock`,
`FilmSlot`, `ResultTap`, `StillPairing`) and leaving only what truly
differs. Revisit A when the scan screen needs a locked profile (a locked
exposure for a scan brings the settle check across), when several cameras
must be held at once, or when after step 7 each driver is mostly glue.

## 4. Migration

Each step ships alone, keeps the app working, and is proved by JVM tests
(`gradlew testDebugUnitTest`; the Rust ones by `cargo test`) and a device
smoke check on the A23 with the host's own tools (android/README.md, "The
host on a PC"):

- **Hosted:** `easyscanner-host live http://<phone>:8080 --out <dir> --lock`
  for about 30 s, or `easyscanner-host record … --seconds 10 --lock`.
- **Phone-led:** `easyscanner-host serve --out <dir>` and a scan with
  Settings → Advanced → Engine on the PC.
- **Local:** a scan with Keep raw data, `adb pull` of `files/captures/`,
  then `easyscanner-host replay`.
- **Every time:** `run.json` says `outcome: done`; no unmatched frames in the
  sidecars; `imu_dropped` 0; the clock fit's rms as before; the step's own check.

| # | Step | Files | JVM proof | Device smoke | After |
|---|---|---|---|---|---|
| 1 | `SensorClock`: the bracketed `boot_minus_mono`, the camera clock, the timebase rule, the sleep test; `ImuSource` and `CaptureFiles.bootMinusMono` use it (R3) | new `SensorClock.kt`; `CaptureFiles.kt`; `ImuSource.kt` | New `SensorClockTest` (`FakeClock`: a preempted read is not taken, a sleep over 1 ms is seen); `ImuFilesTest`; `HostedRecordTest` | Hosted `record`: the IMU header's and the camera block's `boot_minus_mono_ns` within 50 µs | — |
| 2 | `CameraBlock` for phone-led and the device capture, from the film's first result (`CaptureFilm.latest`; the `HELLO` waits up to 1 s for it); `video_color` in the `HELLO`; their clocks from `SensorClock` (R2) | new `CameraBlock.kt`; `PhoneLed.kt`; `DeviceCapture.kt` | `CaptureFilesTest`, `StreamFixturesTest`; new: a `HELLO` made after a result has the crop and the modes | Phone-led: the host's `capture.json` has `geometry.crop_region` and `distortion_correction: "off"` | 1 |
| 3 | `RequestPolicy` for both drivers: the frame rate pinned while metering; hosted's preview JPEG off the camera thread; both drivers' clocks from `SensorClock` (R4, R8) | new `RequestPolicy.kt`; `HostedCamera2.kt`; `CameraController.kt` | New `RequestPolicyTest` (both drivers set the geometry keys and the pinned range, metering too); `HostedControlsTest` and `HostedApiTest` unchanged | `/lock` ten times in a dark room, torch on and off: no AF timeout, or a 503 that names the AF state; `/preview` while streaming shows the whole view | 1 |
| 4 | `CameraLease` and the `SensorHead` holder (the clock, the one `ImuSource`); `MainActivity` and `HostedService` take the camera through the lease (R7) | new `CameraLease.kt`, `SensorHead.kt`; `MainActivity.kt`; `HostedService.kt` | New `CameraLeaseTest` (a new holder waits for the old one's release; a release that never comes times out, saying why) | Scan screen open, then hosted mode on: `/status` never shows `error`; back to the scan: the camera opens | 1 |
| 5 | Stills once: the scan camera pairs with `StillPairing` (no poll; the order fallback) and routes its results through `ResultTap`; one still-record builder for `stills.jsonl` and `STILL`, so phone-led gets `intrinsics` (R1, R9) | `StillPairing.kt`; new `StillRecord.kt`, `ResultTap.kt`; `CameraController.kt`; `DeviceCapture.kt`; `RemoteEngine.kt`; `HostedStreaming.kt` | `StillPairingTest` with JPEGs stamped 0; new `StillRecordTest` (a capture's line equals a `STILL` without `n`, `file`, `error`); `RemoteEngineTest`; `HostedStreamTest` | Phone-led scan with photos: the host's `stills.jsonl` has `paired: timestamp` and `intrinsics`; the frame interval around each still in the sidecar (R9) | 2, 3 |
| 6 | `StreamUplink`: the phone's half of stream.v1 once; `RemoteEngine` and `HostedStreamer` keep their own parts and take `SensorClock` | new `StreamUplink.kt`; `RemoteEngine.kt`; `HostedStreaming.kt` | `RemoteEngineTest`, `HostedStreamTest`, `StreamCrossTest`, `StreamResultsTest` unchanged; `LiveHostE2eTest` both ways (`android/tools/live-e2e.ps1`) | Both streams end to end; the same `STATUS` keys; the result latency as before (~225 ms) | 5 |
| 7 | The hosted driver on the shared parts: the process's `ImuSource` with cursors (one ring, a cursor per consumer, `startAt`), `CameraBlock`, `FilmSlot` for its two set-up loops (R6) | `ImuSource.kt`; new `ImuRing.kt`, `FilmSlot.kt`; `HostedCamera2.kt`; `SensorHead.kt` | New `ImuRingTest` (two cursors each get every sample; one's `listen` leaves the other alone; `startAt`); `ImuFilesTest`; `HostedRecordTest`; `HostedStreamTest` | A hosted stream at `imu_hz` 400 with `/tilt` polled: `imu_dropped` 0; a recording, then a stream, on one lock | 2, 3, 4 |
| 8 | Rust: one clock fit (`capture::fit_clock` becomes `easyscanner_stream::clock::fit`); the capture's record types move into `easyscanner-stream` (R5) | core/stream/src/clock.rs, new core/stream/src/records.rs; core/host/src/capture.rs, record.rs, replay.rs | `cargo test -p easyscanner-stream -p easyscanner-host` (`live_e2e`: the replay is the live run; `record_e2e`; `capture_reader`) | A phone-led stream: `run.json`'s `clock.rms_us` equals its replay's | — |

**What runs in parallel** (no file is touched by two steps of one wave):

| Wave | Steps | Why they do not collide |
|---|---|---|
| 1 | 1, 8 | 8 is Rust only |
| 2 | 2, 3, 4 | {CameraBlock, PhoneLed, DeviceCapture} · {RequestPolicy, HostedCamera2, CameraController} · {CameraLease, SensorHead, MainActivity, HostedService} |
| 3 | 5, 7 | {StillPairing, StillRecord, ResultTap, CameraController, DeviceCapture, RemoteEngine, HostedStreaming} · {ImuSource, ImuRing, FilmSlot, HostedCamera2, SensorHead} |
| 4 | 6 | Needs step 5's `RemoteEngine` and `HostedStreaming` |

Step 8 may run at any time. Steps 1, 2 and 8 are small; 3 to 7 medium.
Step 3 fixes what was seen today (R4) and is the one to start first of wave 2.

Later, not scheduled: the multi-camera probe (section 5); an iOS device
capture (2.5); phone-led without the analysis YUV stream, which it only
drops (PhoneLed.kt:50-57), once the A23 shows what that saves in heat and delay.

## 5. Several cameras

What Camera2 offers, and what phones make of it:

- **Concurrent cameras** (Android 11): `CameraManager.getConcurrentCameraIds()`
  lists the sets of cameras that may be open at once, and
  `isConcurrentSessionConfigurationSupported` checks a plan. The streams
  guaranteed per camera are few and small (one or two YUV or PRIV streams,
  the larger up to 1920×1440, or with a JPEG). Most phones list the front
  camera with a back one, for video calls; two back cameras are rare. Two
  devices share the `realtime` clock but not the start of an exposure:
  their frames are up to a frame period apart, which each record's `ts_ns`
  already says.
- **Logical multi-camera** (Android 9): a camera with the
  `LOGICAL_MULTI_CAMERA` capability and `getPhysicalCameraIds()`. One session
  may carry streams of its lenses (`OutputConfiguration.setPhysicalCameraId`),
  each lens's result comes in `TotalCaptureResult.getPhysicalCameraResults()`,
  and `LOGICAL_MULTI_CAMERA_SENSOR_SYNC_TYPE` says whether their timestamps
  are synchronised in hardware (`CALIBRATED`) or `APPROXIMATE`. Physical
  streams have smaller guarantees of their own, and many vendors expose the
  logical camera but not its physical streams to other apps.
- **The app today** records `physical_id` per frame and treats a logical
  camera as one camera (R10).

What it would take: a camera key in each record and the `cameras/<key>/`
folders (both reserved in CAPTURE.md); a driver and a `FilmSlot` per camera
under one lease; a second hardware encoder (many SoCs run two 1080p
encodes, not all); a calibration per camera and the extrinsics between
them; an engine that takes two image streams, which it does not. The likely
use is the ultra-wide holding the board in view while the main camera reads
the stripe.

**Not in the first steps.** First a read-only probe: `/capabilities` and
`capture.json` list the concurrent sets, the logical and physical ids and the
sync type, so that real phones say what is possible before anything is
designed for it. On iOS, `AVCaptureMultiCamSession` runs several cameras on
recent iPhones; ARKit with LiDAR is one camera plus depth.

**The A23, as its camera service lists it** (`adb shell dumpsys media.camera`,
2026-12-21; read-only, nothing opened):

| Id | Facing | Level | Sensor | Focal | Lenses | Notes |
|---|---|---|---|---|---|---|
| 0 | back | 3 | 4080×3060 | 4.00 mm | | the main camera the app uses; manual sensor, RAW |
| 2 | back | LIMITED | 2576×1932 | 1.13 mm | | ultra-wide; no manual sensor, so no locked profile |
| 52 | back | 3 | 1600×1200 | 1.96 mm | | 2 MP, manual sensor |
| 54 | back | 3 | 1600×1200 | 2.13 mm | | 2 MP, manual sensor |
| 20, 21 | back | 3 | 4080×3060 | 4.00 mm | 0 + 52 | logical multi-camera |
| 23 | back | LIMITED | 2576×1932 | 1.13 mm | 0 + 2 | logical multi-camera |
| 1, 41 / 3 | front | LIMITED | 3264×2448 | 2.67 mm | | 3 is secure-only |
| 40, 50 | back | 3 / LIMITED | as 0 / as 2 | | | duplicates of 0 and 2 |

It lists **no concurrent camera sets** (`Concurrent ID combinations: None`),
so two cameras at once are only possible through a logical camera's
physical streams: 23 (main + ultra-wide, LIMITED, no manual exposure) or
20/21 (main + a 2 MP lens). Whether an app may open the ids above 3, and
which physical stream combinations the HAL accepts, needs the probe in the
app (`/capabilities`), not the dump.

## 6. Open questions for the owner

| Question | Recommendation |
|---|---|
| Merge the hosted driver now? | No: the shared parts first (section 3); decide after step 7 |
| Should hosted mode take cameras without manual sensor control (LIMITED: AE and AWB lock only)? | Later, as a hosted policy; not part of SensorHead |
| On a dark-scene AF timeout, keep the `503`, or lock where the lens stands and say so? | Keep the contract; pin the frame rate and free the camera thread first (step 3), and put the AF state in the 503's text |
| Should the phone keep its own raw capture while it streams to a PC? | No: the host writes it. If ever wanted, file the stream encoder's own outputs rather than add a second encoder |
| Run the phone's engine beside the PC's (a quick preview on the phone while the PC reconstructs)? | Not now: heat, on a phone that already drops to 960×720 alone. Step 7's cursors make it possible later |
| The iOS stream in Swift, or through Rust? | Rust: promote the host tests' phone into `easyscanner-stream` |
| The iOS rolling-shutter skew, which iOS does not report? | `null` until measured per model and kept as a calibration; the engine handles `null` |
| The record types in `easyscanner-stream`, or in a new crate? | `easyscanner-stream`; split only if it grows past the wire and the records |
| The result latency is ~225 ms on Wi-Fi against STREAM.md's estimate of 70–150 ms: where does it go? | Measured to the PC in step 6 (the `FRAME` record's phone times, `easyscanner-probe`): of 160 ms from exposure to arrival at 1440x1080, 50 are exposure and skew, ~98 the camera and the encoder up to the encoder's output, 1 the queue, 5 the network. The encoder now runs at four times the frame rate (98 → 73 ms) and in Qualcomm's low-latency mode (→ 66 ms), the preview's copy is off the camera's thread ([LATENCY.md](LATENCY.md)); the host engine's time and arrival to draw are still to split |
| Drop the analysis stream in phone-led mode? | Measure on the A23 first (heat, latency); the film is then the largest stream, so the crop rule holds |

## 7. Lessons taken

- **Other Camera2 work:** the per-frame record is the central object; the
  timebase is data on every stream, corrected rather than refused
  (EasyScanner does this already); the camera thread stays free of heavy
  work; the frame rate is pinned while metering; FULL and LIMITED cameras
  lock differently.
- **iOS:** two drivers, one at a time, is the natural shape on both
  platforms. What the iPhone lacks is the record (no per-frame file, no IMU
  file), not the plumbing, so the shared schemas and fixtures matter more to
  it than shared code.

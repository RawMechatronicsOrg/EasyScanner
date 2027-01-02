# Where a streamed frame's time goes on the phone

A research log (2026-12-21, branch `research/encoder-latency` from `29f5809`):
the phone as a low-latency streamer of video and sensor data, measured
stage by stage on a Galaxy A23 5G, and what was changed or tried to cut
each stage. [STREAM.md](STREAM.md) describes the stream itself; this file
keeps the numbers and the reasons behind its encoder and camera settings.

## The current best

The A23 hosted over Wi-Fi (192.168.0.172, the probe on the dev box), HEVC
(`c2.qti.hevc.encoder`), 20 Mbit/s VBR, 30 fps, a key frame a second, a
dark fabric locked at 30 ms and ISO 2700 (20 ms of rolling-shutter skew).
Main (`29f5809`) and this branch run back to back, thermal status severe
(skin 42 °C, the phone on USB at 100 %). Milliseconds, median / p95, from
the end of the sensor's readout (`ts_ns + exposure_ns + skew_ns`) unless
the row says otherwise:

| Stage | 1440x1080 main | 1440x1080 now | 960x720 main | 960x720 now | 640x480 now |
|---|---|---|---|---|---|
| Readout end → capture result (`result_ns`) | 42 / 96 | 36 / 46 | 40 / 90 | 29 / 37 | 26 / 34 |
| Readout end → encoder output (`encoded_ns`) | 72 / 79 | 66 / 76 | 55 / 62 | 46 / 57 | 40 / 53 |
| Waiting to be paired (`queued_ns`) | 0 / 24 | 0 / 0 | 0 / 36 | 0 / 0 | 0 / 0 |
| Queued → written (`sent_ns`) | 1 / 4 | 1 / 3 | 1 / 3 | 1 / 3 | 1 / 3 |
| Written → first byte on the PC | 5 / 12 | 4 / 6 | 5 / 11 | 5 / 8 | 2 / 6 |
| First → last byte on the PC | 6 / 16 | 4 / 14 | 4 / 14 | 4 / 14 | 2 / 13 |
| **Exposure start → arrival (last byte)** | **136 / 166** | **126 / 140** | **119 / 156** | **107 / 122** | **98 / 113** |
| Frame kB (P, key) | 82, 192 | 74, 139 | 86, 158 | 87, 142 | 40, 75 |

At 1440x1080 the 126 ms are: the exposure 30 and the skew 20 (a scene and
configuration choice, not optimised here; the middle row's light is 25 ms
older than the end of the readout), the image processor to the capture
result 36, the encoder 30 more, the queue 1, the network 4 to the first
byte and 4–5 more to the last. At 960x720 the image processor takes 29 and
the encoder 17. What changed (commits on this branch):

- `e8554c7`: the hosted preview's images are copied off the camera's thread
  (experiment 1). The bursts of late capture results are gone, and with them
  the wait for a late result: the p95 of exposure to arrival falls by 7–33 ms.
- `f16f3b1`: the stream asks Qualcomm's encoders for their own low-latency
  mode, `vendor.qti-ext-enc-low-latency.enable` (experiment 2): each frame
  7–8 ms sooner at both sizes.
- `4eb043c`: `/stream/open` takes `codec` and `encoder_keys`, so a codec or
  an encoder key is tried from the PC without a new build.

## Method

- **The probe.** `easyscanner-probe hosted http://<phone>:8080 --lock
  --seconds 20 --bitrate 20M --max-long-side N [--codec avc]
  [--encoder-keys JSON]` (the 20 Mbit/s was the default at every size then)
  (`android/core/probe`, [android/README.md](../android/README.md#measuring-the-stream-easyscanner-probe)).
  It plays the host, maps the camera clock onto the PC's through the clock
  exchange, and writes a row per frame (`frames.csv`) with the `FRAME`
  record's phone times (`result_ns`, `encoded_ns`, `queued_ns`, `sent_ns`,
  [STREAM.md](STREAM.md#frame-2)) and the PC's arrival times. The clock fit's
  round trip was 1.5–2 ms, its rms about 50 µs: the phone-to-PC rows are
  good to a millisecond, the phone's own rows are exact on its clock.
- **Statistics.** 20 s a run, about 585 frames; the first 30 frames (the
  first second, with the connection's key frame) are left out; median and
  p95 over the rest.
- **Controls.** Every experiment ran against a control run on the same build
  in the same sitting, alternated where a key could be switched from the PC
  (`encoder_keys`), so a change is read against runs minutes apart. Control
  runs agreed with each other to 1–2 ms at the median.
- **Thermal.** The phone sat on USB at 100 % charge facing a dark fabric;
  its thermal status was `moderate` (skin 39–41 °C) for experiments 1–2 and
  `severe` (skin 41–42 °C) from experiment 2's later runs on, read from
  `STATUS`'s device block and `dumpsys thermalservice` before and after each
  run. The encoder's times did not follow the status: controls at moderate
  and at severe gave the same 71–74 ms at 1440x1080.
- **What is not measured here:** the host's decode (measured since,
  [below](#the-hosts-decoder-2026-12-31)), its engine and the
  result's way back (STREAM.md, "the result back"), and any scene but the
  dark fabric, where the noise of ISO 2700 makes every P frame nearly as big
  as a key frame.

## Experiment 1: the preview's copy off the camera's thread (kept)

`HostedCamera2.onPreviewImage` turned a 640x480 preview image into NV21 on
the camera's thread every 100 ms, whether anyone looked or not, and the
capture results queued behind it: every 100 ms one came 40–50 ms late and
the next two after it. Now the YUV reader has a thread of its own
(`node-preview-yuv`), and with nobody asking for the preview for 2 s (no
`/preview`, the hosted screen not shown) its images go back uncopied.
Thermal moderate; main's build against this one:

| Stage | 1440x1080 before | after | 960x720 before | after |
|---|---|---|---|---|
| Readout end → capture result | 42 / 93 | 36 / 45 | 36 / 87 | 29 / 38 |
| Readout end → encoder output | 71 / 80 | 73 / 83 | 54 / 62 | 55 / 64 |
| Waiting to be paired | 0 / 21 | 0 / 0 | 0 / 33 | 0 / 0 |
| Written → first byte on the PC | 5 / 9 | 4 / 8 | 6 / 27 | 5 / 8 |
| **Exposure start → arrival** | 135 / 159 | 135 / 152 | 123 / 166 | 116 / 133 |

The median arrival stays where the encoder's output puts it; what goes is
the tail of outputs that waited for a late result. Even without the bursts
the capture result comes 29–36 ms after the readout (experiment 5).

## Experiment 2: the encoder's latency keys (one kept)

On top of experiment 1, at 1440x1080 (`encoder_keys`, one at a time against
the same build's control; the stream already sets `KEY_PRIORITY` 0,
`KEY_MAX_B_FRAMES` 0 and `KEY_OPERATING_RATE` 4 × fps). Thermal moderate:

| Stage | control | `latency` 1 | `low-latency` 1 | qti low latency | again | control |
|---|---|---|---|---|---|---|
| Readout end → capture result | 36 / 47 | 36 / 44 | 36 / 43 | 35 / 44 | 36 / 44 | 35 / 45 |
| Readout end → encoder output | 71 / 80 | 72 / 79 | 71 / 78 | **64 / 72** | **65 / 72** | 71 / 79 |
| **Exposure start → arrival** | 133 / 154 | 133 / 150 | 133 / 148 | **125 / 139** | **127 / 144** | 133 / 168 |
| Frame kB (P, key) | 81, 160 | 88, 144 | 80, 160 | 82, 146 | 78, 130 | 81, 160 |

- `KEY_LATENCY` (`latency`) 1: taken (it is in the codec's input format),
  no effect. Dropped.
- `KEY_LOW_LATENCY` (`low-latency`) 1, forced on a codec without
  `FEATURE_LowLatency`: no effect. Dropped.
- `vendor.qti-ext-enc-low-latency.enable` 1: 7 ms sooner, twice; key frames
  smaller (130–146 kB against 160), P frames alike. **Kept** as the
  default of a stream with `low_latency` on a `c2.qti.*` encoder; the open's
  `video.low_latency` says whether the codec took it (it lists the key in
  its input format).
- `KEY_PRIORITY` 0 and `KEY_MAX_B_FRAMES` 0 were in place already.
- The operating rate above 4 × fps, on top of the vendor mode: 240 gave
  67 / 74 and 32767 66 / 73 against 64–65 / 72 at 120. Left at 4 × fps.

The vendor mode at both sizes, same build, the key taken away with
`{"vendor.qti-ext-enc-low-latency.enable": null}` (the commit's check;
thermal severe), and the 960x720 pair from the moderate sitting:

| Stage | 1440 off | 1440 on | 960 off | 960 on | 960 control (moderate) | 960 qti (moderate) |
|---|---|---|---|---|---|---|
| Readout end → encoder output | 74 / 82 | 67 / 75 | 55 / 64 | 47 / 56 | 54 / 62 | 46 / 56 |
| **Exposure start → arrival** | 136 / 151 | 128 / 142 | 116 / 133 | 109 / 123 | 116 / 130 | 109 / 126 |

### The encoder's vendor parameters

`MediaCodec.getSupportedVendorParameters()` of `c2.qti.hevc.encoder` on the
A23 (Android 14), as the stream logs it (`adb logcat -s FilmEncoder`):

```
vendor.qti-ext-down-scalar.output-height, .output-width
vendor.qti-ext-enc-adaptive-b-preconditions.value
vendor.qti-ext-enc-b-frame-preconditions.value
vendor.qti-ext-enc-base-layer-pid.value
vendor.qti-ext-enc-bitrate-boost-margin.value
vendor.qti-ext-enc-bitrate-mode.value
vendor.qti-ext-enc-blurinfo.info
vendor.qti-ext-enc-caps-ltr.max-count
vendor.qti-ext-enc-caps-preprocess.max-downscale-factor, .rotation
vendor.qti-ext-enc-caps-temporal-layers.max-b-count, .max-p-count
vendor.qti-ext-enc-caps-vt-driver-version.number
vendor.qti-ext-enc-chroma-qp-offset.final_value, .value
vendor.qti-ext-enc-colorspace-conversion.enable
vendor.qti-ext-enc-content-adaptive-mode.value
vendor.qti-ext-enc-dynamic-frame-rate.frame-rate
vendor.qti-ext-enc-error-correction.resync-marker-spacing-bits
vendor.qti-ext-enc-frame-qp.value
vendor.qti-ext-enc-hier-b-preconditions.value
vendor.qti-ext-enc-info-coded_avgqp.frameQP
vendor.qti-ext-enc-info-dts.timestamp
vendor.qti-ext-enc-info-ltr.counter, .ltr-use-mark
vendor.qti-ext-enc-info-native_recording.value
vendor.qti-ext-enc-initial-qp.qp-b, .qp-b-enable, .qp-i, .qp-i-enable, .qp-p, .qp-p-enable
vendor.qti-ext-enc-linear-color-format.value
vendor.qti-ext-enc-low-latency.enable
vendor.qti-ext-enc-ltr-count.num-ltr-frames
vendor.qti-ext-enc-ltr.mark-frame, .use-frame
vendor.qti-ext-enc-nal-length-bs.num-bytes
vendor.qti-ext-enc-preprocess-mirror.flip
vendor.qti-ext-enc-preprocess-rotate.angle
vendor.qti-ext-enc-qp-range.qp-b-max, .qp-b-min, .qp-i-max, .qp-i-min, .qp-p-max, .qp-p-min
vendor.qti-ext-enc-roiinfo.rect-payload, .rect-payload-ext, .timestamp, .type
vendor.qti-ext-enc-slice.spacing
vendor.qti-ext-enc-timestamp-source-avtimer.enable
vendor.qti-ext-enc-vbvdelay.value
vendor.qti-ext-enc-vp8-refframe.* (six keys)
```

Worth a try later: `vbvdelay` (a smaller rate buffer for steadier frame
sizes), `ltr` (long-term references, for recovery over a lossy transport
without a key frame), `qp-range` and `frame-qp` (a quality floor on a
dark, noisy scene), `roiinfo` (bits where the laser line is).

## Experiment 3: AVC against HEVC (HEVC stays)

`codec` `avc` (`c2.qti.avc.encoder`) against `hevc`, both with the vendor
low-latency mode (and AVC once without it); thermal severe:

| Stage | AVC 1440, no qti | HEVC 1440 | AVC 1440 | AVC 960 | HEVC 960 |
|---|---|---|---|---|---|
| Readout end → encoder output | 72 / 79 | 64 / 72 | 64 / 70 | 47 / 54 | 47 / 54 |
| Written → first byte on the PC | 5 / 8 | 4 / 8 | 4 / 8 | 2 / 7 | 4 / 8 |
| **Exposure start → arrival** | 133 / 145 | 126 / 140 | 125 / 137 | 102 / 122 | 108 / 122 |
| Frame kB (P, key) | 79, 170 | 80, 171 | 81, 124 | 2, 2 | 91, 131 |

The two encoders take the same time; the AVC encoder takes the vendor mode
too, with the same gain. At 960x720 the AVC encoder's VBR sent most frames
as 0.6–2 kB (twice, the second run saved and decoded: a blurred but sound
picture), which flatters its arrival by the shorter transfer; its encoder
time is still HEVC's. No reason to change the default: HEVC stays first,
AVC is there for a host that cannot decode HEVC.

## Experiment 4: intra refresh in place of key frames (dropped)

`key_frame_s` 60 alone, and with `{"intra-refresh-period": N}` (the codec
takes it: it is in its input and output formats), against a key frame a
second; 1440x1080, thermal severe:

| Stage | key frame each 1 s | each 60 s | intra refresh 30 | intra refresh 10 |
|---|---|---|---|---|
| Readout end → encoder output | 66 / 72 | 65 / 73 | 64 / 70 | 65 / 70 |
| First → last byte on the PC, p95 / p99 / max | 15 / 23 / 33 | 15 / 24 / 35 | 16 / 21 / 47 | 15 / 22 / 63 |
| **Exposure start → arrival**, median / p95 / p99 | 126 / 140 / 148 | 127 / 140 / 152 | 125 / 138 / 147 | 126 / 139 / 154 |
| Frame kB: median, p95, max | 76, 97, 167 | 76, 96, 97 | 76, 96, 98 | 76, 96, 97 |

With the vendor low-latency mode a key frame is only about twice a P frame
on this scene (146 kB against 76): it takes 8 ms more to receive and
arrives 10 ms later than the frames around it, once a second, which sits
above the p95. Intra refresh takes those peaks away and leaves every
percentile where it was. Not kept: over TCP nothing is lost that a refresh
would mend. It would matter with a transport that loses packets (UDP, RTP),
and on a lit, textured scene, where a key frame is many times a P frame.

## Experiment 5: the camera session without the full-size JPEG (dropped)

The hosted session has a 4080x3060 JPEG output for the stills next to the
640x480 preview and the encoder. A temporary build (not committed) left the
JPEG out of the session while a stream was open (`dumpsys media.camera`
showed two streams, 640x480 YUV and the 1440x1080 encoder), and tried the
stream's repeating request without the preview's YUV target, with
`TEMPLATE_PREVIEW` in place of `TEMPLATE_RECORD`, and with the image
processor's noise reduction, edge enhancement, aberration correction and
hot pixel correction off. 1440x1080, thermal severe:

| Stage | stills (control) | no JPEG | control | no preview | `TEMPLATE_PREVIEW` | NR, edges off | no JPEG, no preview, NR off |
|---|---|---|---|---|---|---|---|
| Readout end → capture result | 36 / 44 | 36 / 46 | 37 / 46 | 36 / 42 | 35 / 43 | 32 / 41 | 32 / 38 |
| Readout end → encoder output | 65 / 74 | 66 / 73 | 66 / 72 | 66 / 70 | 64 / 70 | 63 / 71 | 63 / 67 |
| **Exposure start → arrival** | 127 / 142 | 127 / 140 | 126 / 140 | 127 / 138 | 124 / 137 | 123 / 140 | 124 / 146 |

The full-size JPEG output costs nothing measurable: the 36 ms from the
readout to the capture result are the image processor's with or without
it, and the rolling-shutter skew stays at 20.1 ms (the sensor mode does not
change). Stills keep working as they do. Turning the image processor's
filters off saves 3–4 ms at the cost of a noisier picture; the template
1–2 ms, within the runs' spread. None kept.

## Experiment 6: a shorter exposure (2026-12-25)

960x720, 20 Mbit/s, 8 s a run, the same dark fabric, thermal moderate; the
ISO at the camera's highest, 3459, for the shorter exposures (the picture is
darker by what the ISO cannot make up):

| Exposure | 30 ms | 10 ms | 5 ms |
|---|---|---|---|
| Exposure + skew | 50 | 30 | 25 |
| Readout end → encoder output | 47 / 54 | 47 / 55 | 47 / 54 |
| **Exposure start → arrival** | 107 / 120 | **84 / 95** | **81 / 92** |

What the exposure loses, the arrival loses; nothing else moves. This is the
largest gain there is and costs light, not code. `POST /lock` with
`{"exposure_ns": n}` fixes the exposure and lets the phone pick the ISO as
bright; `easyscanner-probe` and `easyscanner-host` send it with
`--lock-exposure-ns` (a lock at 8 ms: 87 / 102).

## Experiment 7: the sensor's fast mode (not reachable)

The skew, 20 ms, is the readout of the whole 4080x3060. The A23's camera
service lists four modes for this sensor (`hi5021`, vendor tag
`org.quic.camera2.sensormode.info.SensorModeTable`): 8160x6120 at 10 fps,
4080x3060 at 30, 4080x2296 at 30 and 2032x1148 at 120, whose readout must
fit 8.3 ms. A temporary build (not committed) asked for it in the ways
below; the HAL's log (`FindBestSensorMode`) says what it took:

| Session | Sensor mode the HAL took |
|---|---|
| Regular, no JPEG, `CONTROL_AE_TARGET_FPS_RANGE` 60 or 120 as session parameter and in the requests | 4080x3060 at 30 |
| Regular, the encoder alone at 1280x720, frame duration 1/60 s | 4080x3060 at 30 |
| Vendor session type 0xF040 (Qualcomm's fast shutter) | 4080x3060 at 30 |
| Vendor session type with the mode's index (0x38000) | refused (-38) |
| Constrained high speed, 1280x720 at 120 fps, one or two surfaces, with and without session parameters | logs 2032x1148 at 120, then runs 8160x6120 at 10: 32 ms of skew, 10 fps, 224 ms to arrive |

So the size and the outputs of a session do not change the readout on this
phone, and its advertised 120 fps session does not deliver for this app.
Another phone may: the frame record's `skew_ns` says at once.

## Experiment 8: the bit rate by the picture's size (kept)

At 960x720 the encoder spent the same 20 Mbit/s as at 1440x1080: frames of
75 kB for half the pixels. 8.9 Mbit/s are the bits a pixel 1440x1080 has. 24
runs of 8 s in the order A B B A, a lock at 8 ms, thermal moderate, on a
Wi-Fi with many stalls that night:

| 960x720 | 8.9 Mbit/s | 20 Mbit/s |
|---|---|---|
| P frame, key frame (kB) | 36, 62 | 75, 143 |
| Exposure start → arrival, all frames: median / p95 / p99 | 86 / 124 / 235 | 88 / 151 / 340 |
| Frames later than 150 ms | 3.1 % | 5.1 % |
| Frames missing (runs with any) | 6 (1 of 12) | 32 (4 of 12) |
| Median of the runs' p95 / p99 | 108 / 146 | 112 / 168 |

Kept as the default where the open names no `bitrate`
(`FilmVideo.streamBitrate`), for hosted and phone-led streams. The gain is
modest and the spread between runs is large: the worst run at 8.9 Mbit/s had
a p99 of 566 ms, and of two short series before this one, three pairs put
8.9 Mbit/s far ahead and two pairs put 20 ahead. Stalls of the Wi-Fi hit
both rates. At 1440x1080 9
against 20 Mbit/s (two runs each) gave 128 / 146 against 131 / 162; its
default stays, as less would cost picture.

Two of the encoder's vendor keys, at 960x720, 10 ms and 10 Mbit/s:
`vbvdelay` 33 gave 83 / 95 and `slice.spacing` 10000 84 / 96, the two
controls 85 / 99 and 85 / 102: within the runs' spread, dropped.

## Experiment 9: the room over the picture (2026-12-31)

The hosted screen lays what is scanned over the camera's picture
([HOSTED.md](HOSTED.md#the-room-over-the-picture)). For that the camera's
small picture is copied 30 times a second and not ten: on the preview's
thread, where experiment 1 put it, each plane in one move. Two phones other
than the A23: a Galaxy M31 (Exynos 9611, 1080x2340) and a Galaxy A12
(Helio P35, 720x1600, no gyroscope), both with Android 12, on the battery, on Wi-Fi, a lamp and a
ceiling before the lens. `easyscanner-probe hosted … --lock --max-long-side
1440 --trial FILE`: 1440x1080 HEVC at 30 fps and 20 Mbit/s going up, a room and its
poses coming down.

**What it costs the film.** One stream on each phone with the layer on and off in turns, ten minutes by
30 s on the M31, five by 20 s on the A12, a made-up room of 213 600 dots; 1.5 s about each change left out. ms,
median / p95 / p99:

| | M31, on | off (the page with its preview) | A12, on | off |
|---|---|---|---|---|
| Frames, missing | 8081, 0 | 8108, 0 | 4102, 0 | 3596, 0 |
| Between two frames' `ts_ns`, p1 / median / p99 | 33.28 / 33.33 / 33.37 | 33.28 / 33.33 / 33.37 | 33.06 / 33.07 / 33.07 | 33.06 / 33.07 / 33.07 |
| Readout end → capture result | 32 / 42 / 48 | 33 / 45 / 60 | 25 / 30 / 34 | 24 / 31 / 37 |
| Readout end → encoder output | 33 / 40 / 44 | 33 / 43 / 52 | 48 / 53 / 57 | 47 / 54 / 59 |
| Exposure start → arrival | 95 / 110 / 123 | 95 / 113 / 128 | 110 / 150 / 180 | 110 / 150 / 183 |

Nothing of it reaches the film. The tail is even a little shorter with the
layer: then the page below makes no JPEG of the preview.

**Five minutes at once**, camera, encoder, Wi-Fi and drawing, the room of a recorded walk as it grew to 192 000
dots; medians over the seconds of each second's median / p95, ms:

| | M31 | A12 |
|---|---|---|
| Pictures a second, the least in any second | 30.0, 29 | 29.7, 27 (20 in its first) |
| A picture's drawing, until the chip is done | 18 / 28 | 30 / 34 |
| From a pose's coming to its being drawn | 33 / 48 | 30 / 46 |
| How far a pose was moved on | 100 / 133 | 99 / 165 |
| The camera's picture, how old when drawn | 99 / 112 | 110 / 119 |
| Film frames, missing | 8994, 0 | 9069, 0 |
| Battery, °C; Android's thermal state | 37.2 → 37.5; `none` | 32.7 → 33.4; `none`, `light` after 1 min, `moderate` after 2½ |

- The A12 is at its limit. Begun cool it drew all five minutes; begun warm, at
  `moderate`, it reached `severe` after a minute and a half, the layer went
  away by itself, and the film went on without a hole.
- The M31's column was measured before the layer's edge was softened a second
  time; with that a picture takes 19 / 30 there, over one minute. The A12's
  has it.
- Of a picture's time most is not the dots. With 1000 of them in place of
  40 000 it is still 14 ms on the M31: the phones keep their clocks down
  while there is little to do. On the A12 10 ms go for putting the camera's
  picture onto the chip.
- At first the pieces were packed on the thread that draws: 19 pictures a
  second on the A12. On a thread of their own, and with only as many dots as
  the small picture they are drawn into can show, it is 30.
- **Not measured: the A23**, which streams at `moderate` to `severe` with no
  layer at all.

## Experiment 10: the engine's model on the phone's screen (2026-12-31)

The same screen shows the room as an engine draws it on the PC
([HOSTED.md](HOSTED.md#the-room-over-the-picture)): for each pose that goes to
the phone a picture of 1632x768 (A12: 1680x768) with its cover and its depth
below it, H.264 at 6 Mbit/s at most, comes down while the film goes up. The two phones of
experiment 9, on their batteries, lying on a desk; the way and the room of a recorded
walk (`easyscanner-probe … --trial --view`, `viewer/tape.py`), for decoding and
tracking a fixed 60 ms; the PC a Ryzen 7 9700X with an RTX 5060 Ti.

**On the PC**, from a pose's coming to the drawing program, median / 95 %, ms, over
the ten-second stretches of five minutes: drawn 9 to 12 / 12 to 16, laid out
18 to 22 / 23 to 30, encoded 22 to 28 / 28 to 37. FFmpeg behind two pipes gives a
single picture back in 2 to 4 ms. In those minutes the card was busy 9 %
of the time at the median against 1 % at rest, its encoder 5 %, and held 0.3 GB more. A
net that ran on the same card without a pause worked out 22.0 pictures a second beside it and
22.6 alone (15 and 17 stretches of 5 s in turns), 3 % fewer. Beside a real scan it was not measured.

**On a card that a net keeps busy the film began late**: in three goes some 12, 17 and
23 s after the stream had, and the first pictures were
2 to 3 s old, for they had queued behind the encoder's start. Of what waits only the
newest is encoded now. After that it was tried once: the film began after 3.2 s.

**On the phone**, five minutes, medians over the seconds of each second's median / 95 %, ms:

| | M31 | A12, while the model was shown (84 s) |
|---|---|---|
| Pictures a second, the least in any second | 30.0, 28 | 30.0, 24 |
| Different ones of the engine's among them | 22 | 24 |
| A picture's drawing, until the chip is done | 17 / 27 | 26 / 29 |
| From an engine's picture's coming to its being drawn | 42 / 61 | 57 / 84 |
| From its frame's `POSE`'s coming to that | 67 / 91 | 87 / 119 |
| From the camera's frame to that | 254 / 273 | 265 / 328 |
| Film frames, missing | 8995, 0 | 9069, 0 |
| Battery, °C; Android's thermal state | 33.4 → 34.0; `none` | 31.4 → 32.5; `light` at the start, `moderate` after 40 s, `severe` after 110 |

- The A12 let the model go at `severe`, as it is to, and drew what is missing for the
  rest, 30 a second; the film lost nothing. It had been in use on and off for half an hour before.
- The panel's own delay is not in any of it.
- **The film, model on and off in turns**, three times 40 s each: M31 3579 frames and
  3579, none missing, exposure to arrival 102 / 139 / 175 ms (median / p95 / p99)
  with it, 100 / 135 / 165 without; A12 3612 and 3610, none missing, 107 / 144 / 170
  with, 110 / 148 / 178 without.
- The M31's decoder (`OMX.Exynos.avc.dec`) took 9 ms at the mean, by Android's own count, for a picture of 1296x960.
- **How well it lies.** The M31's screen was filmed for 34 s with the walk's own
  frames and gyroscope in the place of its camera's (a build that is not in the
  repository). Of 57 moments the grey part said which frame of the camera was on the screen,
  and 454 patches of the model were looked for in that frame: 7 px off at the median, 13 at
  75 %, 34 at 95 %, of 1440, wrong finds among them; 1 px on the mean, so it does not
  lag behind.
- At the screen's full 1080x2257 a picture took the M31 39 ms, 23 a second. It is drawn at 720 across
  now, and 540 on a phone that is still too slow: the A12 went from 34 to 27 ms.
- **WSL's relay held every picture back for 46 ms**: it sends the last part of a
  request only when those before are acknowledged, and Linux takes 40 ms for that.
  The host acknowledges at once now: 0.4 ms for 25 kB there and back. The room's
  pieces came the same slow way. The five minutes above were run against a stand-in for the host
  on Windows, without the relay.
- **Not measured: the A23, and any live walk.**

## Also seen

- The hosted node already holds `WIFI_MODE_FULL_LOW_LATENCY`
  (`HostedService`); the network's part is 4–5 ms to the first byte and
  4–5 ms more for an 80 kB frame at the median, 6–14 ms at the p95. The
  p99 of the first byte goes from 10 ms to 120 ms between runs a few
  minutes apart, and one run (main's build at 1440x1080, in the final
  table) had a stall of half a second with 6 frames missing: Wi-Fi, the
  biggest tail there is and not the phone's.
- Thermal moderate to severe moved the encoder's times by no more than the
  runs' spread; a phone off the charger, cooler, was not tried.

## Five minutes on Wi-Fi (2026-12-21, main 126bbf4)

A hosted stream from the probe on Windows, 960x720, the defaults then (HEVC
20 Mbit/s vbr, the vendor's low-latency mode), the phone at thermal severe
from start to end (skin 42–44 °C), on the charger: 8970 frames, none
missing or dropped, `imu_dropped` 0.

| | median | p95 | p99 | max |
|---|---|---|---|---|
| exposure → first byte (ms) | 98.5 | 109.9 | 116.6 | 186.4 |
| exposure → arrival (ms) | 103.8 | 118.4 | 131.9 | 219.7 |

The first byte's p99 stayed at 114–121 ms in every minute (its maximum
140–186 ms); 22 frames arrived later than 150 ms and one later than
200 ms. On the worst frames the phone's part was as always (readout →
encoded p99 57–59 ms each minute) and the Wi-Fi's was not: sent → first
byte up to 95 ms, first → last byte up to 84 ms. So over five minutes the
tail is Wi-Fi stalls of up to ~100 ms, rare, not the half-second ones of
the short runs above, and the phone holds steady. On this dark, noisy
scene (ISO 2702) the frames at 960x720 were larger than at 1440x1080
(92 kB against 74 kB at the median): vbr spends the whole 20 Mbit/s.

## The host's decoder (2026-12-31)

What comes after the arrival. The host's live decoder is an `ffmpeg` child,
FFmpeg 6.1 in WSL (`core/host/src/decode.rs`). A frame came out of it a frame
interval after it was decoded. Where it waited, timed from outside with the
host's own call, medians in ms, the A23's HEVC at 1440x1080:

| | 30 a second | 15 a second |
|---|---|---|
| Unit written → frame decoded and filtered (`showinfo`'s line) | 15 | 17 |
| → its first byte out | **33.4** | **66.8** |
| → its last byte out | 0.7 | 0.8 |

It was the encoder: raw frames go through one too, `rawvideo`, and FFmpeg
runs that on threads of its own unless told otherwise (the `-threads 1` in
front of the input is the decoder's). Its frame threads take a frame, look
whether one is finished, find this one is not, and hand it out when the next
goes in. One goes out for each that comes in, so an encoder that is two or
three frames behind once stays there. With `-threads 1` for the output the
33.4 and 66.8 ms are 0.2.

Two recorded films (a walk through a room, 30 Mbit/s, and a scan on a table,
20 Mbit/s), their units fed at the camera's pace for 20 s, from a unit's going
in to its frame's coming out, ms, median / 95 % / longest. "Loaded": a busy
loop on every one of WSL's 7 threads.

| | one stream, 30 a second | two, 30 | one, 15 | two, 15 |
|---|---|---|---|---|
| Walk, before | 51 / 58 / 73 | 50 / 60 / 94 | 86 / 98 / 105 | 84 / 89 / 126 |
| **Walk, now** | **15 / 22 / 47** | **16 / 39 / 72** | **16 / 27 / 47** | **16 / 20 / 45** |
| Table, before | 47 / 51 / 60 | 49 / 54 / 64 | 81 / 85 / 110 | 82 / 87 / 95 |
| **Table, now** | **13 / 17 / 36** | **14 / 20 / 41** | **15 / 21 / 41** | **14 / 19 / 39** |
| Walk loaded, before | 54 / 259 / 297 | 98 / 480 / 600 | 98 / 115 / 154 | 97 / 115 / 135 |
| **Walk loaded, now** | **18 / 28 / 73** | **30 / 597 / 723** | **20 / 27 / 85** | **38 / 65 / 121** |
| Table loaded, before | 120 / 154 / 220 | 101 / 543 / 785 | 95 / 116 / 167 | 101 / 283 / 380 |
| **Table loaded, now** | **19 / 33 / 73** | **24 / 212 / 301** | **20 / 30 / 69** | **32 / 113 / 283** |

- Processor time is what it was: 16 to 23 ms a frame before, 15 to 21 now.
- The table's 120 ms are the encoder three frames behind for most of the
  stream and to its end. Now no frame waits as the next unit comes, unless the
  decoding itself is behind, and then it catches up.
- What is left is the decoding, on one thread: more of them would each hold a
  frame back. Where the PC is so busy that a frame takes that thread more
  than its 33 ms, units pile up, at most 30, and then are left out to the next
  key frame, as before. Twelve runs of two streams at 30 with every core busy
  and other work beside: units left out in 3 of 6 before and in 2 of 6 now.
- The frames are the same to the last bit: 2160 of the two films, full size
  and scaled, as the replay's, and 2900 of streams with units missing,
  garbled, cut short, swapped, doubled and of another colour range, H.264 and
  HEVC, as before.
- The IMU does not come too late for the frames that now come sooner. As a
  frame arrives, the gyroscope's samples reach 21 ms and more (median 39.5) past
  the end of its readout (385 places in 23 captures).

Again: `cargo run --release -p easyscanner-host --example decode-latency --
<capture> --fps 30 --streams 2`.

## Next things worth trying

1. **A smaller film for the live stream.** The image processor and the
   encoder together take 66 ms at 1440x1080, 46 at 960x720, 40 at 640x480;
   the frame's size also sets its transfer. If the engine can work on
   960x720 (or less) while full-size stills carry the detail (they already
   come on `STILL_REQUEST`), that is 19 ms at once.
2. **Light.** 50 of the 107–126 ms are the 30 ms exposure and the 20 ms
   skew. The skew is the A23's (experiment 7); light (the torch, a brighter
   laser) for a 5–10 ms exposure takes 20–25 ms off (experiment 6). Whether
   the engine still finds the board and the line at such an exposure needs
   a scene with a board.
3. **Encoder vendor keys** from the list above: `qp-range`, `roiinfo`.
4. **Frame-slice output.** The encoder hands out a frame when all of it is
   encoded (17–30 ms after its capture result). MediaCodec has no partial
   output for encoders; `slice.spacing` only cuts the frame inside one
   buffer. Not reachable without a vendor path.
5. **UDP or RTP with intra refresh or long-term references** for the tail,
   not the median: over TCP the network's median is 8–10 ms of the total,
   but a Wi-Fi stall holds every frame behind it (the p99 of the first byte
   reached 120 ms, once 415). A transport that drops a late frame and
   mends the picture with intra refresh or a long-term reference
   (`ltr`) would cap that; measure the p99 over minutes, not 20 s, first.
   In experiment 8 this was the largest cost left: 3–5 % of
   the frames came later than 150 ms, at either bit rate.

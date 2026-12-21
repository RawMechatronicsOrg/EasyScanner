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
  --seconds 20 --max-long-side N [--codec avc] [--encoder-keys JSON]`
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
- **What is not measured here:** the host's decode, its engine and the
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

A hosted stream from the probe on Windows, 960x720, the defaults (HEVC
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

## Next things worth trying

1. **A smaller film for the live stream.** The image processor and the
   encoder together take 66 ms at 1440x1080, 46 at 960x720, 40 at 640x480;
   the frame's size also sets its transfer. If the engine can work on
   960x720 (or less) while full-size stills carry the detail (they already
   come on `STILL_REQUEST`), that is 19 ms at once.
2. **The exposure and the readout.** 50 of the 107–126 ms are the 30 ms
   exposure and the 20 ms skew: light (the torch, a brighter laser) for a
   5–10 ms exposure gains more than anything above. Whether a binned sensor
   mode reads out faster is for the HAL to say; nothing tried here changed
   the reported skew.
3. **Encoder vendor keys** from the list above: `vbvdelay`, `qp-range`,
   `roiinfo`, `slice.spacing`; and the bitrate at 960x720 (10 Mbit/s halves
   the frames and their 4–5 ms transfer).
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

package com.rawmechatronics.easyscanner

import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

/** The arithmetic of filming — size, cut, sidecar join — and the documents a recording writes. */
class FilmVideoTest {
    private val dir: File = Files.createTempDirectory("easyscanner-sweep").toFile()

    @After
    fun tearDown() {
        dir.deleteRecursively()
    }

    // ── the video size ──────────────────────────────────────────────────────

    @Test
    fun theLargestSizeOfTheSensorsAspectThatTheCameraAndTheEncoderBothTake() {
        val offered = listOf(
            8160 to 6120, 4624 to 3468, 4080 to 3060, 4000 to 3000, 3840 to 2160, 2560 to 1920, 1920 to 1440, 1920 to 1080, 640 to 480, 4000 to 3000,
        )
        // the camera delivers 4080x3060 at the rate; the encoder does not take it
        val sizes = FilmVideo.sizes(
            4080, 3060, offered,
            streams = { w, _ -> w <= 4080 },
            encodes = { w, h -> !(w == 4080 && h == 3060) },
        )
        assertEquals(listOf(4000 to 3000, 2560 to 1920, 1920 to 1440, 640 to 480), sizes)
        // nothing above 4096 on the long side, whatever both would take
        val all = FilmVideo.sizes(4080, 3060, offered, { _, _ -> true }, { _, _ -> true })
        assertEquals(4080 to 3060, all.first())
        assertTrue(all.all { maxOf(it.first, it.second) <= 4096 })
        // a 16:9 sensor keeps 16:9
        assertEquals(listOf(3840 to 2160, 1920 to 1080), FilmVideo.sizes(4000, 2250, offered, { _, _ -> true }, { _, _ -> true }))
        assertTrue(FilmVideo.sizes(4080, 3060, offered, { _, _ -> false }, { _, _ -> true }).isEmpty())
    }

    // ── the cut ─────────────────────────────────────────────────────────────

    @Test
    fun aStreamsBitRateFollowsItsPicturesSizeAndNeverPassesTheLargest() {
        assertEquals(20_000_000, FilmVideo.streamBitrate(1440 to 1080, 30))
        assertEquals(8_888_888, FilmVideo.streamBitrate(960 to 720, 30))
        assertEquals(3_950_617, FilmVideo.streamBitrate(640 to 480, 30))
        // half the frames, half the bits
        assertEquals(4_444_444, FilmVideo.streamBitrate(960 to 720, 15))
        // a larger or a faster stream gets no more than before
        assertEquals(20_000_000, FilmVideo.streamBitrate(1920 to 1440, 30))
        assertEquals(20_000_000, FilmVideo.streamBitrate(4080 to 3060, 120))
        assertEquals(20_000_000, FilmVideo.streamBitrate(1440 to 1080, 60))
        assertEquals(1_000_000, FilmVideo.streamBitrate(320 to 240, 1))
    }

    @Test
    fun aChunkIsClosedAtTheFirstKeyFrameAtOrAfterItsLength() {
        val cut = ChunkCutter(5_000_000)
        // a frame duration a little over 1/30 s: 150 frames are just over 5 s
        val frameUs = 33_334L
        val t0 = 218_388_468_934L
        // a key frame every 30 frames, the first one only at the third frame
        val places = (0 until 400).map { i ->
            val pts = t0 + i * frameUs
            val key = i == 2 || (i > 2 && (i - 2) % 30 == 0)
            Triple(i, cut.place(pts, key), cut.chunk)
        }
        // before the first key frame: not filmed
        assertEquals(ChunkCutter.Place.DROP, places[0].second)
        assertEquals(ChunkCutter.Place.DROP, places[1].second)
        assertEquals(ChunkCutter.Place.NEW to 1, places[2].second to places[2].third)
        val news = places.filter { it.second == ChunkCutter.Place.NEW }.map { it.first }
        // 5 s at 30 fps is 150 frames: the cut lands on the key frame 150 frames on, which begins the next chunk
        assertEquals(listOf(2, 152, 302), news)
        assertEquals(3, cut.chunk)
        // every frame from the first key frame on is in exactly one chunk
        assertEquals(398, places.count { it.second != ChunkCutter.Place.DROP })
    }

    @Test
    fun aKeyFrameThatComesLateMakesTheChunkLonger() {
        val cut = ChunkCutter(5_000_000)
        assertEquals(ChunkCutter.Place.NEW, cut.place(0, true))
        assertEquals(ChunkCutter.Place.SAME, cut.place(4_999_999, true))
        assertEquals(ChunkCutter.Place.SAME, cut.place(5_000_000, false))
        assertEquals(ChunkCutter.Place.SAME, cut.place(6_000_000, false))
        assertEquals(ChunkCutter.Place.NEW, cut.place(6_100_000, true))
        assertEquals(2, cut.chunk)
    }

    @Test
    fun aFilmThatPausesBeginsItsNextChunkWithAKeyFrameFromTheResumeOn() {
        val cut = ChunkCutter(5_000_000)
        assertEquals(ChunkCutter.Place.NEW, cut.place(0, true))
        assertEquals(ChunkCutter.Place.SAME, cut.place(33_334, false))
        cut.pause()
        // still in the encoder from before the pause, key frame or not: not filmed
        assertEquals(ChunkCutter.Place.DROP, cut.place(66_668, false))
        assertEquals(ChunkCutter.Place.DROP, cut.place(100_002, true))
        cut.resume(10_000_000)
        // a key frame from before the resume is not the new stretch's
        assertEquals(ChunkCutter.Place.DROP, cut.place(9_999_999, true))
        assertEquals(ChunkCutter.Place.DROP, cut.place(10_000_000, false))
        // the new stretch: its first key frame begins the next chunk, numbered on
        assertEquals(ChunkCutter.Place.NEW, cut.place(10_033_334, true))
        assertEquals(2, cut.chunk)
        assertEquals(ChunkCutter.Place.SAME, cut.place(10_066_668, false))
        // a cutter that is paused from the start films nothing until resumed
        val idle = ChunkCutter(5_000_000).apply { pause() }
        assertEquals(ChunkCutter.Place.DROP, idle.place(0, true))
        idle.resume(Long.MIN_VALUE)
        assertEquals(ChunkCutter.Place.NEW, idle.place(1, true))
    }

    // ── the sidecar ─────────────────────────────────────────────────────────

    private fun result(tsNs: Long, frame: Long) = FilmFrame(tsNs, frame, 4_000_000, 200, 18_400_000, 33_333_333, 2.22f)

    @Test
    fun framesAreJoinedToTheirResultsByTheSensorTimestamp() {
        val join = FilmSidecars()
        val ts = (0 until 6).map { 218_388_468_934_294L + it * 33_333_333L }
        // the results of frames 0..5; the encoder dropped frame 3
        ts.forEachIndexed { i, t -> join.result(result(t, 4711L + i)) }
        for (i in listOf(0, 1, 2)) join.frame(1, ts[i] / 1000)
        assertTrue(join.ready().isEmpty())
        join.closed(1)
        for (i in listOf(4, 5)) join.frame(2, ts[i] / 1000)
        val ready = join.ready()
        assertEquals(1, ready.size)
        assertEquals(1, ready[0].first)
        assertEquals(listOf(4711L, 4712L, 4713L), ready[0].second.map { it.frameNumber })
        assertEquals(ts.take(3), ready[0].second.map { it.tsNs })
        // the chunk still open is not ready; closed, it is, without the frame the encoder dropped
        assertTrue(join.ready().isEmpty())
        join.closed(2)
        assertEquals(listOf(2 to listOf(4715L, 4716L)), join.ready().map { it.first to it.second.map { f -> f.frameNumber } })
        assertEquals(0, join.unmatched)
    }

    @Test
    fun aResultThatComesAfterItsFrameIsWaitedForAndOneThatNeverComesIsListedBare() {
        val join = FilmSidecars(waitUs = 1_000_000)
        val ts = (0 until 4).map { 1_000_000_000_000L + it * 33_333_333L }
        for (t in ts) join.frame(1, t / 1000)
        join.closed(1)
        // no results yet: the sidecar waits
        assertTrue(join.ready().isEmpty())
        // late results; the one of frame 2 is one microsecond off after the rounding
        join.result(result(ts[0], 10))
        join.result(result(ts[1], 11))
        join.result(result(ts[2] + 1000, 12))
        assertTrue(join.ready().isEmpty())
        // a result a good while later: frame 3's will not come any more
        join.result(result(ts[3] + 2_000_000_000L, 99))
        val ready = join.ready().single()
        assertEquals(listOf(10L, 11L, 12L, null), ready.second.map { it.frameNumber })
        val bare = ready.second[3]
        assertEquals(ts[3] / 1000 * 1000, bare.tsNs)
        assertNull(bare.exposureNs)
        assertEquals(1, join.unmatched)
    }

    @Test
    fun theEndFlushesWhatIsMissingAndListsFramesInPresentationOrder() {
        val join = FilmSidecars()
        join.frame(1, 3000)
        join.frame(1, 1000)
        join.frame(1, 2000)
        join.result(result(1_000_000, 1))
        join.closed(1)
        assertTrue(join.ready().isEmpty())
        val out = join.ready(flush = true).single().second
        assertEquals(listOf(1_000_000L, 2_000_000L, 3_000_000L), out.map { it.tsNs })
        assertEquals(listOf(1L, null, null), out.map { it.frameNumber })
    }

    @Test
    fun aFilmOnTheMonotonicClockIsJoinedToItsResultsByTheOffsetAndKeepsTheirTimes() {
        // Android 12, a camera that stamps boot time: the encoder's frames are on the
        // monotonic clock, bootMinusMono earlier, known to a few µs (docs/CAPTURE.md)
        val bootMinusMono = 86_400_123_456_789L
        val join = FilmSidecars(ptsOffsetNs = bootMinusMono, matchUs = 1000)
        val ts = (0 until 4).map { 218_388_468_934_294L + it * 33_333_333L }
        ts.take(3).forEachIndexed { i, t -> join.result(result(t, 20L + i)) }
        // the offset the camera took off differs from the one read by 7 µs
        for (t in ts) join.frame(1, (t - bootMinusMono) / 1000 + 7)
        join.closed(1)
        val out = join.ready(flush = true).single().second
        assertEquals(listOf(20L, 21L, 22L, null), out.map { it.frameNumber })
        // a record's time is its result's, on the camera clock, never the film's
        assertEquals(ts.take(3), out.take(3).map { it.tsNs })
        // a frame without a result is listed at its film time taken back to the camera clock
        assertEquals(((ts[3] - bootMinusMono) / 1000 + 7) * 1000 + bootMinusMono, out[3].tsNs)
        assertEquals(1, join.unmatched)

        // further off than matchUs is another frame's result, not this one's
        val strict = FilmSidecars(ptsOffsetNs = bootMinusMono, matchUs = 1000)
        strict.result(result(ts[0], 1))
        strict.frame(1, (ts[0] - bootMinusMono) / 1000 + 1500)
        strict.closed(1)
        assertEquals(listOf(null), strict.ready(flush = true).single().second.map { it.frameNumber })

        // the defaults are the sensor's own time base, matched to the microsecond as before
        val sensor = FilmSidecars()
        sensor.result(result(ts[0], 1))
        sensor.frame(1, ts[0] / 1000 + 2)
        sensor.closed(1)
        assertEquals(listOf(null), sensor.ready(flush = true).single().second.map { it.frameNumber })
    }

    @Test
    fun theSidecarIsTheContractsDocument() {
        val text = FilmFiles.sidecarJson(
            7, "video_0007.mp4", "video/hevc", 4000 to 3000,
            listOf(result(218_388_468_934_294L, 4711).copy(physicalId = "5"), FilmFrame(218_388_502_267_000L, null, null, null, null, null, null)),
        )
        val o = JSONObject(text)
        assertEquals(7, o.getInt("chunk"))
        assertEquals("video_0007.mp4", o.getString("file"))
        assertEquals("video/hevc", o.getString("codec"))
        assertEquals(listOf(4000, 3000), (0 until 2).map { o.getJSONArray("size").getInt(it) })
        val f = o.getJSONArray("frames")
        assertEquals(2, f.length())
        val a = f.getJSONObject(0)
        assertEquals(218_388_468_934_294L, a.getLong("ts_ns"))
        assertEquals(4711L, a.getLong("frame_number"))
        assertEquals(4_000_000L, a.getLong("exposure_ns"))
        assertEquals(200, a.getInt("iso"))
        assertEquals(18_400_000L, a.getLong("skew_ns"))
        assertEquals(33_333_333L, a.getLong("duration_ns"))
        assertEquals(2.22, a.getDouble("focus_diopters"), 1e-6)
        assertEquals("5", a.getString("physical_id"))
        assertTrue(f.getJSONObject(1).isNull("frame_number"))
        assertTrue(f.getJSONObject(1).isNull("physical_id"))
        // record version 2: the lens of each frame
        assertTrue(f.getJSONObject(1).isNull("focal_length_mm"))
        assertTrue(f.getJSONObject(1).isNull("lens_state"))
        assertTrue(f.getJSONObject(1).isNull("intrinsic"))
    }

    @Test
    fun theSidecarIsByteForByteTheSpecificationsExample() {
        // docs/HOSTED.md, "video_NNNN.json"; a device capture's sidecars are the same (docs/CAPTURE.md, "Film")
        val frame = FilmFrame(
            218_388_412_345_678L, 4411, 4_000_000, 200, 16_500_000, 33_333_333, 2.22f, null, 5.43f, "stationary",
            listOf(3125f, 3125f, 2040f, 1530f, 0f),
        )
        assertEquals(
            "{\"chunk\":1,\"file\":\"video_0001.mp4\",\"codec\":\"video/hevc\",\"size\":[3840,2880],\"frames\":[\n" +
                "{\"ts_ns\":218388412345678,\"frame_number\":4411,\"exposure_ns\":4000000,\"iso\":200,\"skew_ns\":16500000," +
                "\"duration_ns\":33333333,\"focus_diopters\":2.22,\"physical_id\":null,\"focal_length_mm\":5.43," +
                "\"lens_state\":\"stationary\",\"intrinsic\":[3125.0,3125.0,2040.0,1530.0,0.0]}\n" +
                "]}\n",
            FilmFiles.sidecarJson(1, "video_0001.mp4", "video/hevc", 3840 to 2880, listOf(frame)),
        )
    }

    @Test
    fun aStreamsFrameRecordIsTheSidecarsLineForThatFrame() {
        // docs/STREAM.md, "FRAME": a FRAME and a sidecar carry the same text
        val frames = listOf(
            FilmFrame(218_388_412_345_678L, 4411, 4_000_000, 200, 16_500_000, 33_333_333, 2.22f, "5", 5.43f, "stationary", listOf(3125f, 3125f, 2040f, 1530f, 0f)),
            FilmFrame(218_388_445_679_011L, null, null, null, null, null, null),
        )
        val lines = FilmFiles.sidecarJson(1, "video_0001.mp4", "video/hevc", 3840 to 2880, frames).lines()
        assertEquals(frames.map { FilmFiles.frameJson(it) }, listOf(lines[1].removeSuffix(","), lines[2]))
        assertTrue(FilmFiles.frameJson(frames[1]).startsWith("{\"ts_ns\":218388445679011,\"frame_number\":null,"))
    }

    @Test
    fun eachFrameSaysItsFocalLengthLensStateAndIntrinsics() {
        val text = FilmFiles.sidecarJson(
            1, "video_0001.mp4", "video/hevc", 4000 to 3000,
            listOf(
                result(1_000, 1).copy(focalLengthMm = 5.4f, lensState = FilmFiles.lensState(0), intrinsic = listOf(3000.5f, 3001f, 2040f, 1530.25f, 0f)),
                result(2_000, 2).copy(lensState = FilmFiles.lensState(1), intrinsic = listOf(Float.NaN, 1f, 1f, 1f, 0f)),
            ),
        )
        val f = JSONObject(text).getJSONArray("frames")
        val a = f.getJSONObject(0)
        assertEquals(5.4, a.getDouble("focal_length_mm"), 1e-6)
        assertEquals("stationary", a.getString("lens_state"))
        assertEquals(listOf(3000.5, 3001.0, 2040.0, 1530.25, 0.0), (0 until 5).map { a.getJSONArray("intrinsic").getDouble(it) })
        val b = f.getJSONObject(1)
        assertEquals("moving", b.getString("lens_state"))
        // a value that is not a number would not be JSON: the frame says nothing instead
        assertTrue(b.isNull("intrinsic"))
        val odd = JSONObject(FilmFiles.sidecarJson(
            2, "video_0002.mp4", "video/hevc", 4000 to 3000,
            listOf(result(3_000, 3).copy(focusDiopters = Float.NaN, focalLengthMm = Float.POSITIVE_INFINITY)),
        )).getJSONArray("frames").getJSONObject(0)
        assertTrue(odd.isNull("focus_diopters"))
        assertTrue(odd.isNull("focal_length_mm"))
        assertEquals(null, FilmFiles.lensState(null))
        assertEquals(null, FilmFiles.lensState(7))
    }

    @Test
    fun aModeIsOffWithoutTheControlTheResultsWithItAndUnknownWithoutAResult() {
        val dc = FilmFiles.DISTORTION_CORRECTION_MODES
        val vs = FilmFiles.VIDEO_STABILIZATION_MODES
        // no such control: nothing can be on, result or not
        for (available in listOf(null, intArrayOf(), intArrayOf(0))) {
            assertEquals("off", FilmFiles.modeInForce(available, null, dc))
            assertEquals("off", FilmFiles.modeInForce(available, 1, dc))
            assertEquals("off", FilmFiles.modeInForce(available, null, vs))
        }
        // the control is there: the film result's mode
        assertEquals("off", FilmFiles.modeInForce(intArrayOf(0, 1, 2), 0, dc))
        assertEquals("fast", FilmFiles.modeInForce(intArrayOf(0, 1, 2), 1, dc))
        assertEquals("high_quality", FilmFiles.modeInForce(intArrayOf(0, 1, 2), 2, dc))
        assertEquals("off", FilmFiles.modeInForce(intArrayOf(0, 1), 0, vs))
        assertEquals("on", FilmFiles.modeInForce(intArrayOf(0, 1), 1, vs))
        assertEquals("preview_stabilization", FilmFiles.modeInForce(intArrayOf(0, 1, 2), 2, vs))
        // a camera that offers it only on is still read from its result
        assertEquals("on", FilmFiles.modeInForce(intArrayOf(1), 1, vs))
        // the control is there but no result came, or one Android does not define: unknown
        assertNull(FilmFiles.modeInForce(intArrayOf(0, 1, 2), null, dc))
        assertNull(FilmFiles.modeInForce(intArrayOf(0, 1), null, vs))
        assertNull(FilmFiles.modeInForce(intArrayOf(0, 1, 2), 3, dc))
    }

    @Test
    fun theCameraBlockCarriesTheGeometryWithNullForWhatThePhoneDoesNotReport() {
        assertTrue(FilmFiles.cameraJson(video).isNull("geometry"))
        val k = FilmFiles.cameraJson(video.copy(geometry = CameraGeometry(
            calibration = listOf(3000f, 3000f, 2000f, 1500f, 0f), distortion = listOf(0.1f, -0.2f, 0.05f, 0.001f, -0.002f),
            poseRotation = null, poseTranslation = null, poseReference = null,
            pixelArray = 4080 to 3072, preCorrectionActiveArray = listOf(0, 0, 4080, 3072), activeArrayRect = listOf(8, 6, 4072, 3066),
            physicalSizeMm = 5.645f to 4.25f, cropRegion = listOf(8, 6, 4072, 3066), distortionCorrection = "off", videoStabilization = null,
        ))).getJSONObject("geometry")
        val keys = listOf(
            "calibration", "distortion", "pose_rotation", "pose_translation", "pose_reference", "pixel_array",
            "pre_correction_active_array", "active_array_rect", "physical_size_mm", "crop_region", "distortion_correction", "video_stabilization",
        )
        assertEquals(keys.sorted(), k.keys().asSequence().toList().sorted())
        assertEquals(listOf(3000.0, 3000.0, 2000.0, 1500.0, 0.0), (0 until 5).map { k.getJSONArray("calibration").getDouble(it) })
        assertEquals(0.1, k.getJSONArray("distortion").getDouble(0), 0.0)
        for (key in listOf("pose_rotation", "pose_translation", "pose_reference", "video_stabilization")) assertTrue(key, k.isNull(key))
        assertEquals(listOf(4080, 3072), (0 until 2).map { k.getJSONArray("pixel_array").getInt(it) })
        assertEquals(listOf(8, 6, 4072, 3066), (0 until 4).map { k.getJSONArray("active_array_rect").getInt(it) })
        assertEquals(5.645, k.getJSONArray("physical_size_mm").getDouble(0), 0.0)
        assertEquals("off", k.getString("distortion_correction"))
    }

    // ── the files ───────────────────────────────────────────────────────────

    @Test
    fun namesAreNumberedFromOneWithFourToSixDigits() {
        assertEquals("video_0001.mp4", FilmFiles.name("video", 1, "mp4"))
        assertEquals("clock_0132.jsonl", FilmFiles.name("clock", 132, "jsonl"))
        assertEquals("video_12345.json", FilmFiles.name("video", 12345, "json"))
        assertEquals(".video_0001.mp4.part", FilmFiles.partName("video_0001.mp4"))
        // rig_NNNN.jsonl: a clock log an earlier version left, still served
        for (n in listOf("video_0001.mp4", "video_123456.json", "clock_0001.jsonl", "rig_0001.jsonl", "run.json")) assertTrue(n, FilmFiles.FINAL_NAME.matches(n))
        for (n in listOf(".video_0001.mp4.part", "video_001.mp4", "clock_0001.json", ".clock_0001.jsonl.part", "notes.txt")) {
            assertFalse(n, FilmFiles.FINAL_NAME.matches(n))
        }
    }

    @Test
    fun aFileGetsItsNameOnlyWhenComplete() {
        val f = FilmFiles.writeAtomically(dir, "run.json", "{}")
        assertEquals(File(dir, "run.json"), f)
        assertEquals("{}", f.readText())
        assertEquals(listOf("run.json"), dir.list()!!.toList())
    }

    private val video = FilmSpec(
        cameraId = "0", timestampSource = "realtime", activeArray = 4080 to 3060, size = 4000 to 3000, fps = 30, codec = "video/hevc",
        encoder = "c2.qti.hevc.encoder", bitrate = 80_000_000, bitrateMode = "vbr", quality = null, keyFrameIntervalS = 1, chunkS = 5.0,
        sensorOrientation = 90, exposureNs = 4_000_000, iso = 200, focusDiopters = 2.22, ois = false,
    )

    @Test
    fun theCameraBlockSaysHowTheFilmIsMade() {
        val c = FilmFiles.cameraJson(video)
        assertEquals("0", c.getString("camera_id"))
        assertEquals("realtime", c.getString("timestamp_source"))
        assertEquals(4080, c.getJSONArray("active_array").getInt(0))
        assertEquals(3000, c.getJSONArray("video_size").getInt(1))
        assertEquals(30, c.getInt("fps"))
        assertEquals("video/hevc", c.getString("codec"))
        assertEquals(80_000_000, c.getInt("bitrate"))
        assertEquals("vbr", c.getString("bitrate_mode"))
        assertFalse(c.has("quality"))
        assertEquals(1, c.getInt("key_frame_interval_s"))
        assertEquals(5.0, c.getDouble("chunk_s"), 0.0)
        assertEquals(90, c.getInt("sensor_orientation"))
        assertEquals(4_000_000L, c.getLong("exposure_ns"))
        assertEquals(200, c.getInt("iso"))
        assertEquals(2.22, c.getDouble("focus_diopters"), 0.0)
        assertFalse(c.getBoolean("ois"))
        assertEquals(1.0, c.getDouble("zoom"), 0.0)
        assertEquals("sensor_timestamp_us", c.getString("video_pts"))
        // no calibration that holds at the film's focus: null, and with one, the block as it is
        assertTrue(c.isNull("intrinsics"))
        val k = JSONObject().put("fx", 3125.0).put("focus_diopters", 2.2)
        assertEquals(3125.0, FilmFiles.cameraJson(video, k).getJSONObject("intrinsics").getDouble("fx"), 0.0)

        val cq = FilmFiles.cameraJson(video.copy(bitrateMode = "cq", quality = 100))
        assertEquals("cq", cq.getString("bitrate_mode"))
        assertEquals(100, cq.getInt("quality"))
    }

    @Test
    fun runJsonSaysWhatHappened() {
        val o = JSONObject(FilmFiles.runJson("2026-11-18T17:31:02Z", "failed", "the camera: lost", 132, 133, listOf("5", "2")))
        assertEquals(listOf("5", "2"), (0 until 2).map { o.getJSONArray("physical_ids").getString(it) })
        assertEquals(0, JSONObject(FilmFiles.runJson("t", "done", "", 0, 0)).getJSONArray("physical_ids").length())
        // a recording that is not filmed in stretches has no film list
        assertFalse(JSONObject(FilmFiles.runJson("t", "done", "", 0, 0)).has("film"))
        val film = JSONObject(FilmFiles.runJson("t", "done", "", 2, 1, film = listOf(10L to 20L, 30L to 45L))).getJSONArray("film")
        assertEquals(listOf(10L to 20L, 30L to 45L), (0 until 2).map { film.getJSONObject(it).let { f -> f.getLong("t_start_ns") to f.getLong("t_end_ns") } })
        assertEquals("failed", o.getString("outcome"))
        assertEquals("the camera: lost", o.getString("reason"))
        assertEquals(132, o.getInt("video_chunks"))
        assertEquals(133, o.getInt("clock_chunks"))
        assertFalse(o.has("rig_segments"))
        assertFalse(o.has("rings"))
    }
}

package com.rawmechatronics.easyscanner

import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

/**
 * A device capture's own files (`docs/CAPTURE.md`): `capture.json`,
 * `stills.jsonl` and `run.json` against the specification's examples, the
 * folder's name, the clocks read at the open, the calibration snapshot and
 * how a session finds its captures.
 */
class CaptureFilesTest {
    private val dir: File = Files.createTempDirectory("easyscanner-capture").toFile()

    @After
    fun tearDown() {
        dir.deleteRecursively()
    }

    private val record = CaptureRecord(
        writerVersion = "0.7.0+installed.20261221T1200Z", chunkS = 5.0, fps = 30, imuHz = 200,
        film = true, stills = true, engineLog = true, yuv = false, analysisSize = 1280 to 960,
        sessionId = "20261221-130500", notes = emptyList(),
    )
    private val device = CaptureDevice("samsung", "SM-A236B", 34, "0.7.0+installed.20261221T1200Z")
    private val clocks = CaptureClocks("realtime", "sensor", 1_234_567_890_123L)
    private val gyro = ImuSensor(1, "...", "...", 0.0011f, 34.9f, 2500)

    private companion object {
        const val SHA = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    }

    @Test
    fun captureJsonIsTheSpecificationsExampleOneKeyALine() {
        val text = CaptureFiles.captureJson(
            "20261221-130500", "2026-12-21T12:05:00Z", record, device, clocks,
            camera = null, imu = 200 to listOf(gyro), calibration = CaptureFiles.CALIBRATION_FILES, complete = true,
        )
        assertEquals(
            "{\n" +
                "  \"schema\": \"easyscanner.capture.v1\",\n" +
                "  \"capture_id\": \"20261221-130500\",\n" +
                "  \"started_utc\": \"2026-12-21T12:05:00Z\",\n" +
                "  \"record\": {\"mode\":\"device\",\"writer\":{\"app\":\"easyscanner\",\"version\":\"0.7.0+installed.20261221T1200Z\"}," +
                "\"chunk_s\":5,\"fps\":30,\"imu_hz\":200,\"film\":true,\"stills\":true,\"engine_log\":true,\"yuv\":false," +
                "\"analysis_size\":[1280,960],\"rec_id\":null,\"stream_id\":null,\"address\":null,\"session_id\":\"20261221-130500\",\"notes\":[]},\n" +
                "  \"device\": {\"platform\":\"android\",\"manufacturer\":\"samsung\",\"model\":\"SM-A236B\",\"sdk\":34," +
                "\"app_version\":\"0.7.0+installed.20261221T1200Z\"},\n" +
                "  \"clocks\": {\"timestamp_source\":\"realtime\",\"video_timebase\":\"sensor\",\"boot_minus_mono_ns\":1234567890123,\"reference\":null},\n" +
                "  \"camera\": null,\n" +
                "  \"imu\": {\"requested_hz\":200,\"sensors\":[{\"kind\":1,\"name\":\"...\",\"vendor\":\"...\",\"resolution\":0.0011," +
                "\"max_range\":34.9,\"min_delay_us\":2500}]},\n" +
                "  \"calibration\": {\"files\":[\"live_intrinsics.json\",\"laser_plane.json\",\"imu_calib.json\"],\"complete\":true}\n" +
                "}\n",
            text,
        )
    }

    @Test
    fun captureJsonSaysWhatTheCaptureGaveUpAndHasTheCameraBlock() {
        val spec = FilmSpec(
            cameraId = "0", timestampSource = "realtime", activeArray = 4080 to 3060, size = 1280 to 960, fps = 30,
            codec = "video/hevc", encoder = "c2.exynos.hevc.encoder", bitrate = 18_432_000, bitrateMode = "cq", quality = 100,
            keyFrameIntervalS = 1, chunkS = 5.0, sensorOrientation = 90, exposureNs = 0, iso = 0, focusDiopters = 2.5, ois = false,
        )
        // Android 12, a REALTIME camera; auto exposure, the focus locked; the encoder said limited BT.709
        val cam = CaptureFiles.camera(spec, null, monotonic = true, autoExposure = true, focusLocked = true, CaptureFiles.videoColor(2, 1))
        val o = JSONObject(CaptureFiles.captureJson(
            "20261221-130500-2", "2026-12-21T12:05:00Z",
            record.copy(stills = false, engineLog = false, imuHz = 0, notes = listOf("no stills: the camera refused four outputs")),
            CaptureDevice("Google", "Pixel 5", 31, "0.7.0", phoneNumber = 2), clocks.copy(videoTimebase = "monotonic"),
            camera = cam, imu = null, calibration = listOf("live_intrinsics.json"), complete = true,
        ))
        assertEquals("easyscanner.capture.v1", o.getString("schema"))
        assertEquals("20261221-130500-2", o.getString("capture_id"))
        // one phone of several: which one filmed it
        assertEquals(2, o.getJSONObject("device").getInt("phone_number"))
        val r = o.getJSONObject("record")
        assertFalse(r.getBoolean("stills"))
        assertFalse(r.getBoolean("engine_log"))
        assertEquals(0, r.getInt("imu_hz"))
        assertEquals("no stills: the camera refused four outputs", r.getJSONArray("notes").getString(0))
        assertEquals("monotonic", o.getJSONObject("clocks").getString("video_timebase"))
        assertTrue(o.isNull("imu"))
        val c = o.getJSONObject("camera")
        // the camera block keeps every hosted key, with what a device capture may hold in them
        assertEquals("monotonic_us", c.getString("video_pts"))
        assertTrue(c.isNull("exposure_ns"))
        assertTrue(c.isNull("iso"))
        assertEquals(2.5, c.getDouble("focus_diopters"), 0.0)
        assertEquals(5.0, c.getDouble("chunk_s"), 0.0)
        assertEquals(listOf(1280, 960), (0 until 2).map { c.getJSONArray("video_size").getInt(it) })
        assertEquals("limited", c.getJSONObject("video_color").getString("range"))
        assertEquals("bt709", c.getJSONObject("video_color").getString("standard"))

        // the sensor's own time base and a focus left to autofocus
        val sensor = CaptureFiles.camera(spec, null, monotonic = false, autoExposure = false, focusLocked = false, null)
        assertEquals("sensor_timestamp_us", sensor.getString("video_pts"))
        assertEquals(0L, sensor.getLong("exposure_ns"))
        assertTrue(sensor.isNull("focus_diopters"))
        assertFalse(sensor.has("video_color"))
    }

    @Test
    fun aColourTheEncoderDoesNotGiveIsNull() {
        assertEquals("full", CaptureFiles.videoColor(1, 4).getString("range"))
        assertEquals("bt601", CaptureFiles.videoColor(1, 4).getString("standard"))
        assertEquals("bt601", CaptureFiles.videoColor(null, 2).getString("standard"))
        assertEquals("bt2020", CaptureFiles.videoColor(null, 6).getString("standard"))
        assertTrue(CaptureFiles.videoColor(null, null).isNull("range"))
        assertTrue(CaptureFiles.videoColor(3, 9).isNull("standard"))
    }

    @Test
    fun aStillsLineIsTheSpecificationsExample() {
        val line = CaptureFiles.stillLine(CaptureStill(
            // the specification's "9f2c…" is a digest cut short: a whole one here
            n = 1, tsNs = 218_388_412_345_678L, w = 4080, h = 3060, bytes = 3_123_456L, sha256 = SHA,
            exposureNs = 4_000_000L, iso = 200, focusDiopters = 2.22f, physicalId = null,
            paired = "timestamp", sameRequest = true, id = "p0007",
        ))
        assertEquals(
            "{\"n\":1,\"file\":\"still_0001.jpg\",\"ts_ns\":218388412345678,\"w\":4080,\"h\":3060,\"bytes\":3123456," +
                "\"sha256\":\"$SHA\",\"exposure_ns\":4000000,\"iso\":200,\"focus_diopters\":2.22,\"physical_id\":null," +
                "\"paired\":\"timestamp\",\"same_request\":true,\"id\":\"p0007\"}\n",
            line,
        )
        // what the result did not report is null; the app's calibration only where it holds
        val bare = JSONObject(CaptureFiles.stillLine(CaptureStill(
            12, 5L, 4000, 3000, 10L, "ab", null, null, Float.NaN, "2", "timestamp", true, null,
            intrinsics = JSONObject().put("fx", 3125.0),
        )))
        assertEquals("still_0012.jpg", bare.getString("file"))
        for (k in listOf("exposure_ns", "iso", "focus_diopters", "id")) assertTrue(k, bare.isNull(k))
        assertEquals("2", bare.getString("physical_id"))
        assertEquals(3125.0, bare.getJSONObject("intrinsics").getDouble("fx"), 0.0)
        assertFalse(JSONObject(line).has("intrinsics"))
        // a JPEG whose capture result did not come in time is not paired
        val lone = JSONObject(CaptureFiles.stillLine(CaptureStill(3, 7L, 4000, 3000, 1L, "cd", null, null, null, null, null, true, null)))
        assertTrue(lone.isNull("paired"))
        assertTrue(lone.isNull("exposure_ns"))
    }

    @Test
    fun runJsonIsARecordingsWithWhatACaptureAdds() {
        val hosted = FilmFiles.runJson(
            "2026-12-21T12:03:04Z", "done", "", 6, 0, emptyList(), listOf(218_388_400_000_000L to 218_418_400_000_000L),
            imu = Triple(6, 48_231L, 0L),
        )
        val o = JSONObject(CaptureFiles.runJson(hosted, stills = 7, engineFrames = 5400, bootMinusMonoNsEnd = 1_234_567_890_456L, notes = emptyList()))
        // HOSTED.md's example, key for key
        assertEquals("2026-12-21T12:03:04Z", o.getString("ended_utc"))
        assertEquals("done", o.getString("outcome"))
        assertEquals("", o.getString("reason"))
        assertEquals(6, o.getInt("video_chunks"))
        assertEquals(0, o.getInt("clock_chunks"))
        assertEquals(0, o.getJSONArray("physical_ids").length())
        assertEquals(218_388_400_000_000L, o.getJSONArray("film").getJSONObject(0).getLong("t_start_ns"))
        assertEquals(218_418_400_000_000L, o.getJSONArray("film").getJSONObject(0).getLong("t_end_ns"))
        assertEquals(6, o.getInt("imu_chunks"))
        assertEquals(48_231L, o.getLong("imu_samples"))
        assertEquals(0L, o.getLong("imu_dropped"))
        // and CAPTURE.md's additions
        assertEquals(7, o.getInt("stills"))
        assertEquals(5400, o.getInt("engine_frames"))
        assertEquals(1_234_567_890_456L, o.getLong("boot_minus_mono_ns_end"))
        assertFalse(o.has("notes"))
        // without a log there is no engine_frames
        val noLog = JSONObject(CaptureFiles.runJson(FilmFiles.runJson("t", "failed", "the film broke off: x", 0, 0), 0, null, null, listOf("no film: x")))
        assertFalse(noLog.has("engine_frames"))
        assertTrue(noLog.isNull("boot_minus_mono_ns_end"))
        assertEquals("no film: x", noLog.getJSONArray("notes").getString(0))
    }

    @Test
    fun aCaptureIsNamedByItsStampWithASuffixWhenTaken() {
        assertEquals("20261221-130500", CaptureFiles.folder(dir, "20261221-130500").name)
        File(dir, "20261221-130500").mkdirs()
        assertEquals("20261221-130500-2", CaptureFiles.folder(dir, "20261221-130500").name)
        File(dir, "20261221-130500-2").mkdirs()
        assertEquals("20261221-130500-3", CaptureFiles.folder(dir, "20261221-130500").name)
        for (ok in listOf("a", "20261221-130500", "A_b-9")) assertTrue(ok, CaptureFiles.ID.matches(ok))
        for (bad in listOf("", "-a", ".x", "a/b", "x".repeat(81))) assertFalse(bad, CaptureFiles.ID.matches(bad))
    }

    @Test
    fun bootMinusMonoKeepsTheTightestOfThreeBracketedReads() {
        // mono reads: 100,180 (80 apart), 1000,1010 (10 apart), 2000,2050 (50 apart); boot reads: 5200, 6005, 7030
        val mono = ArrayDeque(listOf(100L, 180L, 1000L, 1010L, 2000L, 2050L))
        val boot = ArrayDeque(listOf(5200L, 6005L, 7030L))
        // the tightest bracket is the second: 6005 - (1000 + 5); the others would say 5060 and 5005
        assertEquals(5000L, CaptureFiles.bootMinusMono({ boot.removeFirst() }, { mono.removeFirst() }))
    }

    @Test
    fun theCalibrationIsCopiedAtTheOpenAndWhatChangedByTheClose() {
        val files = File(dir, "files").apply { mkdirs() }
        val capture = File(dir, "capture").apply { mkdirs() }
        File(files, "live_intrinsics.json").writeText("{\"fx\":1}")
        File(files, "imu_calib.json").writeText("{\"offset_ms\":3}")
        File(files, "unrelated.json").writeText("{}")
        assertEquals(listOf("live_intrinsics.json", "imu_calib.json"), CaptureFiles.snapshot(files, capture))
        val snap = File(capture, "calibration")
        assertArrayEquals(File(files, "live_intrinsics.json").readBytes(), File(snap, "live_intrinsics.json").readBytes())
        assertEquals(setOf("live_intrinsics.json", "imu_calib.json"), snap.list()!!.toSet())
        // nothing changed: no close/
        assertEquals(emptyList<String>(), CaptureFiles.changedAtClose(files, capture))
        assertFalse(File(snap, "close").exists())
        // the engine saved a new IMU calibration and fitted a plane during the capture
        File(files, "imu_calib.json").writeText("{\"offset_ms\":4}")
        File(files, "laser_plane.json").writeText("{\"n\":[0,0,1]}")
        assertEquals(listOf("laser_plane.json", "imu_calib.json"), CaptureFiles.changedAtClose(files, capture))
        assertEquals("{\"offset_ms\":4}", File(snap, "close/imu_calib.json").readText())
        assertEquals("{\"offset_ms\":3}", File(snap, "imu_calib.json").readText())
        // a phone without calibrations: no folder at all
        val bare = File(dir, "bare").apply { mkdirs() }
        assertEquals(emptyList<String>(), CaptureFiles.snapshot(File(dir, "none"), bare))
        assertFalse(File(bare, "calibration").exists())
    }

    @Test
    fun engineFramesCountsTheFrameLinesThatAreComplete() {
        assertNull(CaptureFiles.engineFrames(File(dir, "engine.jsonl")))
        val log = File(dir, "engine.jsonl")
        log.writeText(
            "{\"k\":\"open\",\"fresh\":false}\n" +
                "{\"k\":\"cmd\",\"code\":14,\"name\":\"PHOTOS_START\"}\n" +
                "{\"k\":\"frame\",\"ts_ns\":1}\n" +
                "{\"k\":\"frame\",\"ts_ns\":2}\n" +
                "{\"k\":\"close\",\"frames\":2}\n" +
                // the writer died in the middle of a line
                "{\"k\":\"frame\",\"ts",
        )
        assertEquals(2, CaptureFiles.engineFrames(log))
    }

    @Test
    fun aSessionFindsTheCapturesMadeBesideIt() {
        fun capture(name: String, session: String?) = File(dir, name).apply {
            mkdirs()
            File(this, "capture.json").writeText(CaptureFiles.captureJson(
                name, "t", record.copy(sessionId = session), device, clocks, null, null, emptyList(), true,
            ))
        }
        capture("20261221-130500", "20261221-130500")
        capture("20261221-130500-2", "20261221-130501")
        capture("20261221-140000", null)
        // an open that never wrote its capture.json, under the session's own name
        File(dir, "20261221-150000").mkdirs()
        assertEquals(listOf("20261221-130500"), CaptureFiles.forSession(dir, "20261221-130500").map { it.name })
        assertEquals(listOf("20261221-130500-2"), CaptureFiles.forSession(dir, "20261221-130501").map { it.name })
        assertEquals(listOf("20261221-150000"), CaptureFiles.forSession(dir, "20261221-150000").map { it.name })
        assertEquals(emptyList<File>(), CaptureFiles.forSession(dir, "20261221-160000"))
        assertEquals(emptyList<File>(), CaptureFiles.forSession(File(dir, "none"), "x"))
    }

    // ── the IMU: one drain, the engine and the capture's files ──────────────

    /** A source that reuses its arrays from one drain to the next, as [ImuSource] does. */
    private class ReusingImu : HostedImu {
        override val sensors = emptyList<ImuSensor>()
        override val maxHz = 200
        override val dropped = 0L
        override fun bootMinusMonoNs() = 0L
        override fun listen(hz: Int) {}
        override fun stopListening() {}
        val ts = LongArray(8)
        val xyz = FloatArray(24)
        var batches: List<Pair<Int, List<Long>>> = emptyList()

        override fun drain(sink: (kind: Int, n: Int, ts: LongArray, xyz: FloatArray) -> Unit) {
            for ((kind, times) in batches) {
                times.forEachIndexed { i, t ->
                    ts[i] = t
                    xyz[3 * i] = t.toFloat()
                    xyz[3 * i + 1] = kind.toFloat()
                    xyz[3 * i + 2] = -1f
                }
                sink(kind, times.size, ts, xyz)
            }
        }
    }

    private class Seen(val kind: Int, val n: Int, val ts: LongArray, val xyz: FloatArray, val tsCopy: List<Long>)

    @Test
    fun theEngineGetsEveryBatchAsBeforeAndTheCaptureAnIndependentCopy() {
        val imu = ReusingImu()
        val engine = ArrayList<Seen>()
        val fan = ImuFanOut { kind, n, ts, xyz -> engine += Seen(kind, n, ts, xyz, ts.take(n)) }
        val copies = ArrayList<Pair<Int, LongArray>>()
        var drains = 0

        // no capture: the engine alone, as before
        imu.batches = listOf(1 to listOf(10L, 11L), 2 to listOf(12L))
        fan.drain(imu)
        assertEquals(listOf(1 to listOf(10L, 11L), 2 to listOf(12L)), engine.map { it.kind to it.tsCopy })

        fan.tap = object : ImuFanOut.Tap {
            override fun batch(kind: Int, ts: LongArray, xyz: FloatArray) {
                assertEquals(3 * ts.size, xyz.size)
                copies += kind to ts
            }

            override fun drained() {
                drains++
            }
        }
        engine.clear()
        imu.batches = listOf(1 to listOf(20L, 21L, 22L), 2 to listOf(23L, 24L))
        fan.drain(imu)
        imu.batches = listOf(1 to listOf(30L))
        fan.drain(imu)
        // the engine: the source's own arrays, its counts, in its order, as without a capture
        assertEquals(listOf(1 to listOf(20L, 21L, 22L), 2 to listOf(23L, 24L), 1 to listOf(30L)), engine.map { it.kind to it.tsCopy })
        assertTrue(engine.all { it.ts === imu.ts && it.xyz === imu.xyz })
        assertEquals(listOf(3, 2, 1), engine.map { it.n })
        // the capture: exactly the samples, in copies the source's next drain did not overwrite
        assertEquals(listOf(1 to listOf(20L, 21L, 22L), 2 to listOf(23L, 24L), 1 to listOf(30L)), copies.map { it.first to it.second.toList() })
        assertEquals(2, drains)

        fan.tap = null
        imu.batches = listOf(2 to listOf(40L))
        fan.drain(imu)
        assertEquals(3, copies.size)
        assertEquals(2, drains)
        assertEquals(2 to listOf(40L), engine.last().let { it.kind to it.tsCopy })
    }
}

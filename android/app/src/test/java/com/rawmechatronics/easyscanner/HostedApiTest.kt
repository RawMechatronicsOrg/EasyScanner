package com.rawmechatronics.easyscanner

import org.json.JSONArray
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.Socket
import java.net.URL
import java.nio.file.Files
import java.security.MessageDigest
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/**
 * The hosted mode over real HTTP on the loopback interface (`docs/HOSTED.md`),
 * driven by the request sequences a host sends: recognise the phone, lock,
 * shoot, fetch, check and free the stills, the preview and the tilt. The
 * camera is a fake.
 */
class HostedApiTest {
    /** A camera that exposes and delivers when the test lets it. */
    private class FakeCamera : HostedCamera {
        @Volatile var state = "ready"
        @Volatile var profile: HostedProfile? = HostedProfile(10_000_000, 100, 3.0f, "locked", false)
        @Volatile var mode = "locked"
        @Volatile var settled = true
        @Volatile var lockFails: String? = null
        /** Stills expose and deliver by themselves; off, the test calls [expose] and [deliver]. */
        @Volatile var automatic = true
        /** What the sensor reports instead of the profile's exposure. */
        @Volatile var actualExposureNs: Long? = null
        /** What the sensor reports for the focus instead of the profile's. */
        @Volatile var actualFocus: Float? = null
        /** Locks asked of the camera. */
        @Volatile var locks = 0
        @Volatile var failNext: String? = null
        val shots = CopyOnWriteArrayList<Triple<(HostedFrame) -> Unit, (ByteArray, Int, Int) -> Unit, (String) -> Unit>>()
        @Volatile var taken = 0
        @Volatile var frames = 0L
        /** The preview has no new frame: the camera was lost. */
        @Volatile var frozen = false

        override fun state() = HostedCameraState(
            state, mode, settled = mode == "locked" && settled,
            settleIssues = if (mode == "locked" && !settled) listOf("focus") else emptyList(),
            lastError = if (state == "error") "camera device error" else null,
            cameraId = "0", stillSize = 4080 to 3060, profile = profile.takeIf { mode == "locked" },
        )

        override fun capabilities(): JSONObject = JSONObject().put("camera_id", "0").put("sensor_orientation", 90)

        override fun lock(hint: JSONObject): HostedProfile {
            locks++
            lockFails?.let { throw HostedCameraException(it) }
            mode = "locked"
            return profile ?: HostedProfile(8_000_000, 200, 2.5f, "locked", false).also { profile = it }
        }

        override fun profile(patch: JSONObject): HostedProfile {
            val p = profile ?: throw HostedCameraException("no saved profile: lock first")
            val next = p.copy(
                exposureNs = patch.optLong("exposure_ns", p.exposureNs), iso = patch.optInt("iso", p.iso),
                torch = patch.optBoolean("torch", p.torch),
            )
            profile = next
            mode = "locked"
            return next
        }

        override fun unlock() {
            mode = "metering"
        }

        override fun shoot(onExposed: (HostedFrame) -> Unit, onJpeg: (ByteArray, Int, Int) -> Unit, onFailed: (String) -> Unit) {
            taken++
            shots += Triple(onExposed, onJpeg, onFailed)
            if (automatic) {
                val n = shots.size - 1
                Thread {
                    val why = failNext
                    if (why != null) {
                        failNext = null
                        onFailed(why)
                    } else {
                        expose(n)
                        deliver(n)
                    }
                }.start()
            }
        }

        /** How the fake says it paired a JPEG with its capture result. */
        @Volatile var paired: String? = "timestamp"

        override fun shootPaired(onExposed: (HostedFrame) -> Unit, onJpeg: (ByteArray, Int, Int, String?) -> Unit, onFailed: (String) -> Unit) =
            shoot(onExposed, { j, w, h -> onJpeg(j, w, h, paired) }, onFailed)

        fun frameOf(n: Int): HostedFrame {
            val p = profile!!
            return HostedFrame(1_000_000_000L * (n + 1), actualExposureNs ?: p.exposureNs, p.iso, actualFocus ?: p.focusDiopters, null)
        }

        fun jpegOf(n: Int) = byteArrayOf(0xFF.toByte(), 0xD8.toByte()) + "still-$n".toByteArray() + ByteArray(3000) { (it * 7 + n).toByte() } +
            byteArrayOf(0xFF.toByte(), 0xD9.toByte())

        fun expose(n: Int) = shots[n].first(frameOf(n))
        fun deliver(n: Int) = shots[n].second(jpegOf(n), 4080, 3060)

        override fun preview(): Pair<Long, ByteArray>? {
            val n = if (frozen) frames else ++frames
            return n to (byteArrayOf(0xFF.toByte(), 0xD8.toByte()) + "frame-$n".toByteArray() + byteArrayOf(0xFF.toByte(), 0xD9.toByte()))
        }

        override fun tilt(): JSONObject = HostedTilt.json(
            HostedTilt.Reading(floatArrayOf(0.0f, 0.7071f, 0.0f, 0.7071f, 0.1f), 5_000_000_000L, 5_001_000_000L),
            HostedTilt.Reading(floatArrayOf(0.0f, 0.0f, 9.81f), 5_002_000_000L, 5_003_000_000L),
            5_045_000_000L,
        )

        /** The app's calibration, solved at the profile's focus. */
        override fun calibration(): JSONObject = JSONObject().put("fx", 3000.5).put("focus_diopters", 3.0).put("camera_id", "0")
        override fun device(): JSONObject = JSONObject().put("battery_pct", 80).put("charging", true).put("storage_free_bytes", 12_000_000_000L)
    }

    private val camera = FakeCamera()
    private val store: File = Files.createTempDirectory("easyscanner-node").toFile()
    private val calibrationDir: File = Files.createTempDirectory("easyscanner-files").toFile()
    private val node = HostedApi(
        camera, store, appVersion = "0.3.1", settleWaitMs = 1500, previewStallMs = 300, calibrationDir = calibrationDir,
        deviceInfo = { JSONObject().put("manufacturer", "Acme").put("model", "Phone 1").put("sdk_int", 34) },
    )
    private val server = HostedHttpServer(InetAddress.getLoopbackAddress(), 0) { node.handle(it) }
    private val base = "http://127.0.0.1:${server.port}"

    @After
    fun tearDown() {
        node.close()
        server.close()
        store.deleteRecursively()
        calibrationDir.deleteRecursively()
    }

    private class Reply(val code: Int, val bytes: ByteArray, val headers: Map<String, String>) {
        val json: JSONObject get() = JSONObject(String(bytes, Charsets.UTF_8))
        val error: String get() = json.optString("error")
    }

    private fun call(method: String, path: String, body: String? = null, timeoutMs: Int = 20_000): Reply {
        val c = URL(base + path).openConnection() as HttpURLConnection
        c.requestMethod = method
        c.connectTimeout = 2000
        c.readTimeout = timeoutMs
        if (body != null) {
            c.doOutput = true
            c.setRequestProperty("Content-Type", "application/json")
            c.outputStream.use { it.write(body.toByteArray()) }
        }
        val code = c.responseCode
        val bytes = (if (code >= 400) c.errorStream else c.inputStream)?.use { it.readBytes() } ?: ByteArray(0)
        val headers = c.headerFields.filterKeys { it != null }.map { (k, v) -> k.lowercase() to v.joinToString(",") }.toMap()
        return Reply(code, bytes, headers)
    }

    /** A still, as a host asks for it. */
    private fun trigger(id: String, meta: String = "{}") = call("POST", "/shots", """{"id":"$id","meta":$meta,"wait":"exposed"}""")

    /** A still's JPEG, waiting for it. */
    private fun fetch(id: String, waitMs: Int = 30_000) = call("GET", "/shots/$id.jpg?wait_ms=$waitMs", timeoutMs = 60_000)

    private fun sha256(bytes: ByteArray) = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    // ── who answers ─────────────────────────────────────────────────────────

    @Test
    fun aHostRecognisesThePhoneByItsProtocolAndSeesItReadyAndLocked() {
        val s = call("GET", "/status")
        assertEquals(200, s.code)
        assertEquals("easyscanner", s.json.getString("app"))
        assertEquals("easyscanner.hosted", s.json.getString("protocol"))
        assertEquals(1, s.json.getInt("protocol_version"))
        assertEquals("0.3.1", s.json.getString("app_version"))
        // nothing of another app's wire
        for (gone in listOf("vendor", "version", "running")) assertFalse(gone, s.json.has(gone))
        assertEquals("ready", s.json.getString("state"))
        assertEquals("locked", s.json.getString("mode"))
        assertTrue(s.json.getBoolean("settled"))
        // what a host's monitor shows of it
        val j = s.json
        assertEquals("0", j.getString("camera_id"))
        assertEquals("[4080,3060]", j.getJSONArray("still_size").toString())
        val p = j.getJSONObject("profile")
        assertEquals(10_000_000L, p.getLong("exposure_ns"))
        assertEquals(100, p.getInt("iso"))
        assertEquals(3.0, p.getDouble("focus_diopters"), 1e-6)
        assertEquals("locked", p.getString("wb_mode"))
        assertFalse(p.getBoolean("torch"))
        assertEquals(camera.profile!!.fingerprint, j.getString("profile_fingerprint"))
        assertEquals(0, j.getJSONObject("shots").getInt("stored"))
        assertEquals(listOf("exposed", "failed", "queued", "stored", "stored_bytes"), j.getJSONObject("shots").keys().asSequence().toList().sorted())
        assertEquals(80, j.getJSONObject("device").getInt("battery_pct"))
        assertEquals(12_000_000_000L, j.getLong("storage_free_bytes"))
        assertTrue(j.isNull("last_error"))

        val caps = call("GET", "/capabilities").json
        assertEquals(90, caps.getInt("sensor_orientation"))
        assertEquals("0", caps.getString("camera_id"))
        assertFalse(caps.has("vendor"))
        // the app's calibration of this camera, whatever focus it was solved at
        assertEquals(3000.5, caps.getJSONObject("intrinsics").getDouble("fx"), 0.0)
        // this camera has no video side: no recording, and no reason it cannot be timed
        assertTrue(caps.isNull("record"))
        assertTrue(caps.isNull("record_refusal"))
    }

    @Test
    fun statusSaysWhatThePhoneIsNextToItsState() {
        val d = call("GET", "/status").json.getJSONObject("device")
        assertEquals("Acme", d.getString("manufacturer"))
        assertEquals("Phone 1", d.getString("model"))
        assertEquals(34, d.getInt("sdk_int"))
        // what it had stays
        assertEquals(80, d.getInt("battery_pct"))
        assertTrue(d.getBoolean("charging"))
    }

    @Test
    fun aShotRecordSaysHowItsJpegWasPaired() {
        assertEquals(201, trigger("p1").code)
        assertEquals(200, fetch("p1").code)
        assertEquals("timestamp", call("GET", "/shots/p1").json.getString("paired"))
        camera.paired = "order"
        trigger("p2")
        fetch("p2")
        assertEquals("order", call("GET", "/shots/p2").json.getString("paired"))
        // a camera that does not say
        camera.paired = null
        trigger("p3")
        fetch("p3")
        assertTrue(call("GET", "/shots/p3").json.isNull("paired"))
        // before the JPEG is stored there is nothing to say
        camera.automatic = false
        assertTrue(call("POST", "/shots", """{"id":"p4","wait":"none"}""").json.isNull("paired"))
    }

    @Test
    fun theCalibrationFilesAreListedAndFetchedWithTheirHashes() {
        val caps = call("GET", "/capabilities").json.getJSONObject("calibration")
        assertEquals("[\"GET /calibration\",\"GET /calibration/{name}\"]", caps.getJSONArray("routes").toString())
        assertEquals("[\"live_intrinsics.json\",\"laser_plane.json\",\"imu_calib.json\"]", caps.getJSONArray("names").toString())
        // the phone holds none yet
        assertEquals(0, call("GET", "/calibration").bytes.let { JSONArray(String(it)) }.length())
        assertEquals(404, call("GET", "/calibration/live_intrinsics.json").code)

        val intr = """{"fx":3000.5,"camera_id":"0"}""".toByteArray()
        val plane = """{"a":1}""".toByteArray()
        File(calibrationDir, "live_intrinsics.json").writeBytes(intr)
        File(calibrationDir, "laser_plane.json").writeBytes(plane)
        // not a calibration file: never listed, never served
        File(calibrationDir, "settings.json").writeText("{}")
        File(calibrationDir.parentFile, "secret.txt").writeText("x")

        val list = JSONArray(String(call("GET", "/calibration").bytes))
        assertEquals(2, list.length())
        assertEquals("live_intrinsics.json", list.getJSONObject(0).getString("name"))
        assertEquals(intr.size, list.getJSONObject(0).getInt("size"))
        assertEquals(sha256(intr), list.getJSONObject(0).getString("sha256"))
        assertEquals("laser_plane.json", list.getJSONObject(1).getString("name"))

        val got = call("GET", "/calibration/live_intrinsics.json")
        assertEquals(200, got.code)
        assertArrayEquals(intr, got.bytes)
        assertEquals(sha256(intr), got.headers["x-sha256"])
        assertEquals(404, call("GET", "/calibration/imu_calib.json").code)
        for (bad in listOf("settings.json", "..%2Fsecret.txt", "../secret.txt", "%2e%2e/secret.txt", "live_intrinsics.json/x")) {
            assertEquals(bad, 404, call("GET", "/calibration/$bad").code)
        }
        assertEquals(405, call("POST", "/calibration").code)
        assertEquals(405, call("DELETE", "/calibration/live_intrinsics.json").code)
        // read-only: the file is as it was
        assertArrayEquals(intr, File(calibrationDir, "live_intrinsics.json").readBytes())
    }

    @Test
    fun aPhoneThatIsNotReadyOrNotLockedSaysSo() {
        camera.state = "opening"
        assertEquals("opening", call("GET", "/status").json.getString("state"))
        // a 503 records nothing, so the same id may be sent again
        val busy = trigger("s1")
        assertEquals(503, busy.code)
        assertTrue(busy.error, busy.error.contains("opening"))
        assertEquals(404, call("GET", "/shots/s1").code)
        assertEquals(0, camera.taken)

        camera.state = "error"
        val failing = call("GET", "/status").json
        assertEquals("error", failing.getString("state"))
        assertEquals("camera device error", failing.getString("last_error"))

        camera.state = "ready"
        camera.mode = "metering"
        val status = call("GET", "/status").json
        assertEquals("metering", status.getString("mode"))
        assertTrue(status.isNull("profile"))
        // 409: no locked profile, the host has to lock
        assertEquals(409, trigger("s1").code)
        assertEquals(0, camera.taken)

        camera.mode = "locked"
        camera.settled = false
        val unsettled = trigger("s1")
        assertEquals(503, unsettled.code)
        assertTrue(unsettled.error, unsettled.error.contains("not settled: focus"))
        assertEquals("[\"focus\"]", call("GET", "/status").json.getJSONArray("settle_issues").toString())

        // and then the same id goes through
        camera.settled = true
        assertEquals(201, trigger("s1").code)
        assertEquals(1, camera.taken)
    }

    @Test
    fun aShotWaitsAMomentForACameraStillMovingToItsProfile() {
        // right after /profile {"torch": …} the camera is not settled yet: the shot waits for it
        // instead of costing the host one of its attempts
        camera.settled = false
        Thread {
            Thread.sleep(120)
            camera.settled = true
        }.start()
        val shot = trigger("w1")
        assertEquals(201, shot.code)
        assertEquals(1, camera.taken)
    }

    @Test
    fun theSensorsOwnStepsAreNotADeviation() {
        // a camera rounds what it is asked for: 2.5 % off the exposure is the profile; 10 % is not
        camera.actualExposureNs = 10_250_000
        assertEquals(201, trigger("near").code)
        assertEquals(200, fetch("near").code)
        val near = call("GET", "/shots/near").json
        assertTrue(near.toString(), near.getBoolean("verified"))
        assertEquals(0, near.getJSONArray("deviations").length())

        assertTrue(HostedProfile.near(100.0, 102.0, HostedProfile.ISO_TOLERANCE, 1.0))
        assertFalse(HostedProfile.near(100.0, 110.0, HostedProfile.ISO_TOLERANCE, 1.0))
        // the lens reports where it stands: a tenth of a dioptre is the same focus, half of one is not
        assertTrue(HostedProfile.near(0.5, 0.58, HostedProfile.FOCUS_TOLERANCE, HostedProfile.FOCUS_SLACK_DIOPTERS))
        assertFalse(HostedProfile.near(3.0, 3.5, HostedProfile.FOCUS_TOLERANCE, HostedProfile.FOCUS_SLACK_DIOPTERS))
        // what the camera did not report is not held against the still
        assertTrue(HostedProfile.near(100.0, null, 0.0, 0.0))
    }

    @Test
    fun theWhiteBalanceIsPartOfTheProfile() {
        val a = HostedProfile(10_000_000, 100, 3.0f, "manual", false, listOf(2.0f, 1.0f, 1.0f, 1.6f))
        val b = a.copy(wbGains = listOf(1.7f, 1.0f, 1.0f, 2.1f))
        assertFalse(a.fingerprint == b.fingerprint)
        assertEquals(a.fingerprint, a.copy().fingerprint)
        // hosts keep it with their captures: it stays what it always was
        assertEquals("0b1b7cee2937", a.fingerprint)
        assertEquals(4, a.toJson().getJSONArray("wb_gains").length())
        assertTrue(HostedProfile(10_000_000, 100, 3.0f, "auto_locked", false).toJson().isNull("wb_gains"))
    }

    // ── a shot ──────────────────────────────────────────────────────────────

    @Test
    fun aShotIsExposedFetchedCheckedAndFreed() {
        // POST /shots, GET /shots/{id}.jpg, GET /shots/{id}, DELETE /shots/{id}
        val shot = trigger("photo-20261115-101500-1", """{"source":"a host","az":90.0}""")
        assertEquals(201, shot.code)
        assertTrue(shot.json.getString("state") in listOf("exposed", "stored"))
        assertEquals("photo-20261115-101500-1", shot.json.getString("id"))
        assertEquals(90.0, shot.json.getJSONObject("meta").getDouble("az"), 0.0)

        val jpeg = fetch("photo-20261115-101500-1")
        assertEquals(200, jpeg.code)
        assertEquals("image/jpeg", jpeg.headers["content-type"])
        assertArrayEquals(camera.jpegOf(0), jpeg.bytes)
        assertEquals(jpeg.bytes.size.toString(), jpeg.headers["content-length"])
        // the host compares this header with the bytes it got; width and height are in the record
        assertEquals(sha256(jpeg.bytes), jpeg.headers["x-sha256"])
        assertFalse(jpeg.headers.keys.any { it.startsWith("x-shot") })

        // the shot's record
        val record = call("GET", "/shots/photo-20261115-101500-1").json
        assertEquals("stored", record.getString("state"))
        assertTrue(record.isNull("error"))
        assertEquals(camera.profile!!.fingerprint, record.getString("profile_fingerprint"))
        assertTrue(record.getBoolean("verified"))
        assertEquals(0, record.getJSONArray("deviations").length())
        val frame = record.getJSONObject("frame")
        assertEquals(1_000_000_000L, frame.getLong("sensor_timestamp_ns"))
        assertEquals(10_000_000L, frame.getLong("exposure_ns"))
        assertEquals(100, frame.getInt("iso"))
        assertEquals(3.0, frame.getDouble("focus_diopters"), 1e-6)
        assertTrue(frame.isNull("physical_camera_id"))
        assertTrue(record.getJSONObject("latency_ms").getLong("to_stored") >= 0)
        assertEquals(sha256(jpeg.bytes), record.getString("sha256"))
        assertEquals(jpeg.bytes.size.toLong(), record.getLong("bytes"))
        assertEquals(4080, record.getInt("width"))
        assertTrue(record.getLong("created_at_ms") > 0)
        // the app's calibration: it holds at the still's focus
        assertEquals(3000.5, record.getJSONObject("intrinsics").getDouble("fx"), 0.0)
        assertFalse(record.has("easyscanner"))

        assertEquals(1, call("GET", "/status").json.getJSONObject("shots").getInt("stored"))
        assertEquals(1, File(store.path).listFiles()!!.size)

        // freed: 200, and 404 when it is asked again
        val freed = call("DELETE", "/shots/photo-20261115-101500-1")
        assertEquals(200, freed.code)
        assertEquals("photo-20261115-101500-1", freed.json.getString("deleted"))
        assertEquals(404, call("DELETE", "/shots/photo-20261115-101500-1").code)
        assertEquals(404, fetch("photo-20261115-101500-1", waitMs = 0).code)
        assertEquals(0, store.listFiles()!!.size)
        assertEquals(0, call("GET", "/status").json.getJSONObject("shots").getInt("stored"))
    }

    @Test
    fun theShotAnswersAtTheExposureAndTheFetchWaitsForTheFile() {
        // the host moves on as soon as POST /shots returns; the JPEG is pulled later
        camera.automatic = false
        var answered: Reply? = null
        val posting = Thread { answered = trigger("s1") }.apply { start() }
        while (camera.shots.isEmpty()) Thread.sleep(5)
        Thread.sleep(100)
        assertTrue("it waits for the exposure", posting.isAlive)
        assertEquals("queued", call("GET", "/shots/s1").json.getString("state"))

        camera.expose(0)
        posting.join(5000)
        assertEquals(201, answered!!.code)
        assertEquals("exposed", answered!!.json.getString("state"))
        assertEquals(1_000_000_000L, answered!!.json.getJSONObject("frame").getLong("sensor_timestamp_ns"))

        // a fetch before the file is written: not there yet, and not a failure
        // (fetch_shot: only 404 and 409 are final; anything else may be asked again)
        val early = fetch("s1", waitMs = 150)
        assertEquals(504, early.code)
        assertTrue(early.error, early.error.contains("not stored yet"))
        // nor can it be freed while it is on its way
        assertEquals(409, call("DELETE", "/shots/s1").code)

        // a fetch that waits gets it the moment it is written
        var late: Reply? = null
        val fetching = Thread { late = fetch("s1", waitMs = 30_000) }.apply { start() }
        Thread.sleep(150)
        assertTrue(fetching.isAlive)
        camera.deliver(0)
        fetching.join(5000)
        assertEquals(200, late!!.code)
        assertArrayEquals(camera.jpegOf(0), late!!.bytes)
        assertEquals("stored", call("GET", "/shots/s1").json.getString("state"))
    }

    @Test
    fun aKnownIdIsNeverShotTwice() {
        // trigger_shot retried with the same id (a lost answer, "not exposed in time")
        assertEquals(201, trigger("s1").code)
        val again = trigger("s1")
        assertEquals(200, again.code)
        assertTrue(again.json.getString("state") in listOf("exposed", "stored"))
        assertEquals(1, camera.taken)
        assertArrayEquals(camera.jpegOf(0), fetch("s1").bytes)
        // fetching twice is safe too
        assertArrayEquals(camera.jpegOf(0), fetch("s1").bytes)
    }

    @Test
    fun twoShotsAskedForAtOnceAreBothTaken() {
        // _collect_photos pulls one photo while the next pose is already shot
        camera.automatic = false
        val answers = arrayOfNulls<Reply>(2)
        val a = Thread { answers[0] = trigger("pose-1") }.apply { start() }
        while (camera.shots.size < 1) Thread.sleep(5)
        val b = Thread { answers[1] = trigger("pose-2") }.apply { start() }
        while (camera.shots.size < 2) Thread.sleep(5)
        assertEquals(2, call("GET", "/status").json.getJSONObject("shots").getInt("queued"))
        assertEquals(2, call("GET", "/shots?state=queued").let { JSONArray(String(it.bytes)) }.length())

        camera.expose(0)
        a.join(5000)
        camera.expose(1)
        b.join(5000)
        assertEquals(201, answers[0]!!.code)
        assertEquals(201, answers[1]!!.code)
        // delivered out of order: each fetch gets its own still
        camera.deliver(1)
        camera.deliver(0)
        assertArrayEquals(camera.jpegOf(1), fetch("pose-2").bytes)
        assertArrayEquals(camera.jpegOf(0), fetch("pose-1").bytes)
        assertEquals(2_000_000_000L, call("GET", "/shots/pose-2").json.getJSONObject("frame").getLong("sensor_timestamp_ns"))
        assertEquals(2, call("GET", "/shots?state=stored").let { JSONArray(String(it.bytes)) }.length())
    }

    @Test
    fun aShotThatFailsStaysFailedForItsId() {
        camera.failNext = "capture failed: camera device error"
        val shot = trigger("s1")
        // trigger_shot: state "failed" makes it definitive — a retry needs a new id
        assertEquals(500, shot.code)
        assertEquals("failed", shot.json.getString("state"))
        assertTrue(shot.json.getString("error").contains("capture failed"))
        val again = trigger("s1")
        assertEquals(500, again.code)
        assertEquals("failed", again.json.getString("state"))
        assertEquals(1, camera.taken)
        // fetch_shot: 404 and 409 are definitive
        val jpeg = fetch("s1", waitMs = 100)
        assertEquals(409, jpeg.code)
        assertTrue(jpeg.error, jpeg.error.contains("capture failed"))
        assertEquals(1, call("GET", "/status").json.getJSONObject("shots").getInt("failed"))
        // a new id works
        assertEquals(201, trigger("s2").code)
        assertEquals(200, fetch("s2").code)
    }

    @Test
    fun aStillTheSensorShotOtherwiseIsNotVerified() {
        // fetch_shot logs "was not shot as locked" from the record's deviations
        camera.actualExposureNs = 12_000_000
        trigger("s1")
        fetch("s1")
        val record = call("GET", "/shots/s1").json
        assertFalse(record.getBoolean("verified"))
        assertEquals("exposure_ns 10000000 -> 12000000", record.getJSONArray("deviations").getString(0))
        assertEquals(12_000_000L, record.getJSONObject("frame").getLong("exposure_ns"))
    }

    // ── lock, profile, unlock ───────────────────────────────────────────────

    @Test
    fun aLensThatDoesNotMoveIsInTheProfileAndNoStillIsHeldAgainstIt() {
        // the Galaxy S24's ultra-wide: manual exposure, a lens with no focus to set
        val wide = HostedControls("2", manualSensor = true, focusMinDiopters = 0f, isoRange = 48..3200, exposureRangeNs = 60_000L..100_000_000L)
        camera.profile = wide.metered(8_000_000, 200, null, JSONObject(), "manual", false, listOf(2.0f, 1.0f, 1.0f, 1.6f))
        val p = call("GET", "/status").json.getJSONObject("profile")
        assertTrue(p.getBoolean("focus_fixed"))
        assertEquals(0.0, p.getDouble("focus_diopters"), 0.0)
        // whatever number the camera gives for such a lens, the still is the profile's
        camera.actualFocus = 0.37f
        assertEquals(201, trigger("fixed-1").code)
        assertEquals(200, fetch("fixed-1").code)
        val record = call("GET", "/shots/fixed-1").json
        assertTrue(record.getBoolean("verified"))
        assertEquals(0, record.getJSONArray("deviations").length())

        // a lens that moves and stands elsewhere is a deviation, as before
        camera.profile = HostedProfile(8_000_000, 200, 2.5f, "manual", false)
        camera.actualFocus = 3.5f
        assertEquals(201, trigger("moved-1").code)
        assertEquals(200, fetch("moved-1").code)
        val moved = call("GET", "/shots/moved-1").json
        assertFalse(moved.getBoolean("verified"))
        assertEquals("focus_diopters 2.500 -> 3.500", moved.getJSONArray("deviations").getString(0))
    }

    @Test
    fun lockProfileAndUnlockGoThroughToTheCamera() {
        camera.mode = "metering"
        val locked = call("POST", "/lock", "{}")
        assertEquals(200, locked.code)
        assertTrue(locked.json.getBoolean("settled"))
        assertEquals(listOf("mode", "profile", "profile_fingerprint", "settle_ms", "settled"), locked.json.keys().asSequence().toList().sorted())
        assertEquals("locked", call("GET", "/status").json.getString("mode"))

        // the torch: POST /profile {"torch": true}, 200 and "settled"
        val torch = call("POST", "/profile", """{"torch":true}""")
        assertEquals(200, torch.code)
        assertTrue(torch.json.getBoolean("settled"))
        assertTrue(call("GET", "/status").json.getJSONObject("profile").getBoolean("torch"))
        // another profile, another fingerprint
        val before = call("GET", "/status").json.getString("profile_fingerprint")
        call("POST", "/profile", """{"iso":400}""")
        assertFalse(before == call("GET", "/status").json.getString("profile_fingerprint"))
        // a body that is empty re-locks the saved profile
        assertEquals(200, call("POST", "/profile", "").code)

        val unlocked = call("POST", "/unlock", "{}")
        assertEquals(200, unlocked.code)
        assertEquals("metering", call("GET", "/status").json.getString("mode"))
        assertEquals(409, trigger("s1").code)
    }

    @Test
    fun aBadHintOrPatchIsABadRequestAndTheCameraIsNotAsked() {
        camera.mode = "metering"
        for (hint in listOf("""{"iso":100,"exposure_ns":4000000}""", """{"iso":0}""", """{"exposure_ns":-1}""", """{"iso":"high"}""", "[1]")) {
            val r = call("POST", "/lock", hint)
            assertEquals(hint, 400, r.code)
            assertTrue(r.error.isNotEmpty())
        }
        assertEquals(0, camera.locks)
        assertEquals("metering", call("GET", "/status").json.getString("mode"))
        for (patch in listOf("""{"zoom":2}""", """{"torch":"on"}""", """{"iso":-5}""", """{"focus_diopters":"near"}""")) {
            assertEquals(patch, 400, call("POST", "/profile", patch).code)
        }
        assertEquals("metering", call("GET", "/status").json.getString("mode"))
        assertEquals(200, call("POST", "/lock", """{"iso":100}""").code)
        assertEquals(1, camera.locks)
    }

    @Test
    fun aLockThatFailsIsAnErrorAndLeavesThePhoneUnlocked() {
        camera.mode = "metering"
        camera.lockFails = "focus did not settle in 5 s"
        val failed = call("POST", "/lock", "{}")
        // anything but 200 is an error, with the phone's words
        assertEquals(503, failed.code)
        assertEquals("focus did not settle in 5 s", failed.error)
        assertEquals("metering", call("GET", "/status").json.getString("mode"))
        assertEquals(409, trigger("s1").code)
        assertEquals(0, camera.taken)
    }

    // ── preview and tilt ────────────────────────────────────────────────────

    @Test
    fun thePreviewIsAnEndlessStreamOfJpegFrames() {
        // a viewer scans the stream for JPEG start and end markers, whatever lies between
        val c = URL("$base/preview").openConnection() as HttpURLConnection
        c.connectTimeout = 2000
        c.readTimeout = 5000
        assertEquals(200, c.responseCode)
        assertTrue(c.contentType, c.contentType.startsWith("multipart/x-mixed-replace"))
        val input = c.inputStream
        val seen = ArrayList<String>()
        val buf = java.io.ByteArrayOutputStream()
        while (seen.size < 3) {
            val b = input.read()
            assertTrue(b >= 0)
            buf.write(b)
            val bytes = buf.toByteArray()
            val n = bytes.size
            if (n >= 2 && bytes[n - 2] == 0xFF.toByte() && bytes[n - 1] == 0xD9.toByte()) {
                val text = String(bytes, Charsets.ISO_8859_1)
                seen += text.substring(text.lastIndexOf("frame-"), text.length - 2)
                buf.reset()
            }
        }
        input.close()
        assertEquals(3, seen.distinct().size)
        // the node goes on serving after a viewer leaves
        assertEquals(200, call("GET", "/status").code)
    }

    @Test
    fun aPreviewWithNoNewFramesSendsNoneTwiceAndEnds() {
        // the camera was lost: the stream does not repeat its last frame, and does not wait on a viewer for ever
        val c = URL("$base/preview").openConnection() as HttpURLConnection
        c.connectTimeout = 2000
        c.readTimeout = 5000
        assertEquals(200, c.responseCode)
        val input = c.inputStream
        val seen = ArrayList<String>()
        val buf = java.io.ByteArrayOutputStream()
        while (true) {
            val b = input.read()
            if (b < 0) break
            buf.write(b)
            val bytes = buf.toByteArray()
            val n = bytes.size
            if (n >= 2 && bytes[n - 2] == 0xFF.toByte() && bytes[n - 1] == 0xD9.toByte()) {
                val text = String(bytes, Charsets.ISO_8859_1)
                seen += text.substring(text.lastIndexOf("frame-"), text.length - 2)
                buf.reset()
                if (seen.size == 2) camera.frozen = true
            }
        }
        assertTrue(seen.toString(), seen.size >= 2)
        assertEquals(seen.toString(), seen.size, seen.distinct().size)
        assertEquals(200, call("GET", "/status").code)
    }

    @Test
    fun theTiltIsTheLatestReadingsWithTheirTimesAndAges() {
        val t = call("GET", "/tilt").json
        val rot = t.getJSONObject("rotation")
        // scalar first
        assertEquals(listOf(0.7071, 0.0, 0.7071, 0.0), (0 until 4).map { rot.getJSONArray("q_wxyz").getDouble(it) })
        assertEquals(0.1, rot.getDouble("heading_accuracy_rad"), 1e-9)
        assertEquals(5_000_000_000L, rot.getLong("t_ns"))
        assertEquals(44L, rot.getLong("age_ms"))
        val g = t.getJSONObject("gravity")
        assertEquals(listOf(0.0, 0.0, 9.81), (0 until 3).map { g.getJSONArray("xyz").getDouble(it) })
        assertEquals("accelerometer", g.getString("source"))
        assertEquals(5_002_000_000L, g.getLong("t_ns"))
        assertEquals(42L, g.getLong("age_ms"))
    }

    @Test
    fun aTiltReadingThatIsNotThereIsNullAndAMissingScalarIsWorkedOut() {
        // no sensor, or no reading yet
        val none = HostedTilt.json(null, null, 0)
        assertTrue(none.isNull("rotation"))
        assertTrue(none.isNull("gravity"))
        // three values: w from the unit length; Android's -1, or no fifth value: no heading accuracy
        val three = HostedTilt.json(HostedTilt.Reading(floatArrayOf(0.6f, 0f, 0f), 1, 1), null, 1).getJSONObject("rotation")
        assertEquals(0.8, three.getJSONArray("q_wxyz").getDouble(0), 1e-6)
        assertTrue(three.isNull("heading_accuracy_rad"))
        val unknown = HostedTilt.json(HostedTilt.Reading(floatArrayOf(0f, 0f, 0f, 1f, -1f), 1, 1), null, 1).getJSONObject("rotation")
        assertTrue(unknown.isNull("heading_accuracy_rad"))
    }

    @Test
    fun theCalibrationIsTheAppsFileForThisCameraAndHoldsAtItsFocus() {
        val file = """{"fx":1001.2,"fy":1000.8,"cx":639.1,"cy":480.3,"width":1280,"height":960,"dist":[0.08,-0.2,0.0,0.0,0.15],""" +
            """"rms_px":0.31,"focus_diopters":2.22,"calibrated":true,"camera_id":"0","note":"anything else"}"""
        val k = HostedCalibration.block(file, "0")!!
        assertEquals(HostedCalibration.KEYS.sorted(), k.keys().asSequence().toList().sorted())
        assertEquals(1280, k.getInt("width"))
        // another camera's, or not JSON: none
        assertNull(HostedCalibration.block(file, "2"))
        assertNull(HostedCalibration.block("{", "0"))
        // what the core could not solve is null in the file and absent in the block
        val unknown = HostedCalibration.block("""{"fx":1.0,"rms_px":null,"focus_diopters":null,"dist":null}""", "0")!!
        assertFalse(unknown.has("rms_px"))
        assertFalse(unknown.has("focus_diopters"))
        assertTrue(unknown.has("dist"))
        // a file from before the id was kept is this camera's
        assertEquals("0", HostedCalibration.block("""{"fx":1.0}""", "0")!!.getString("camera_id"))
        // within a tenth of a diopter of its focus, not further, and not without a focus
        assertEquals(k, HostedCalibration.at(k, 2.3))
        assertNull(HostedCalibration.at(k, 2.4))
        assertNull(HostedCalibration.at(k, null))
        assertNull(HostedCalibration.at(HostedCalibration.block("""{"fx":1.0}""", "0"), 0.0))
    }

    @Test
    fun aStillAtAnotherFocusThanTheCalibrationsHasNoIntrinsics() {
        camera.actualFocus = 2.5f
        assertEquals(201, trigger("far").code)
        assertEquals(200, fetch("far").code)
        assertFalse(call("GET", "/shots/far").json.has("intrinsics"))
    }

    // ── the wire ────────────────────────────────────────────────────────────

    @Test
    fun oneConnectionCarriesManyRequests() {
        // a host keeps one connection open for all its requests
        Socket(InetAddress.getLoopbackAddress(), server.port).use { socket ->
            socket.soTimeout = 5000
            val out = socket.getOutputStream()
            val input = socket.getInputStream()
            fun exchange(request: String): String {
                out.write(request.toByteArray())
                out.flush()
                val head = StringBuilder()
                while (!head.endsWith("\r\n\r\n")) head.append(input.read().toChar())
                val length = Regex("Content-Length: (\\d+)").find(head)!!.groupValues[1].toInt()
                val body = ByteArray(length)
                var got = 0
                while (got < length) got += input.read(body, got, length - got)
                return head.toString() + String(body)
            }
            val body = """{"id":"k1","meta":{},"wait":"exposed"}"""
            val shot = exchange("POST /shots HTTP/1.1\r\nHost: phone\r\nContent-Type: application/json\r\nContent-Length: ${body.length}\r\n\r\n$body")
            assertTrue(shot, shot.startsWith("HTTP/1.1 201"))
            assertTrue(shot, shot.contains("Connection: keep-alive"))
            val status = exchange("GET /status HTTP/1.1\r\nHost: phone\r\n\r\n")
            assertTrue(status, status.startsWith("HTTP/1.1 200") && status.contains("\"protocol\":\"easyscanner.hosted\""))
            val jpeg = exchange("GET /shots/k1.jpg?wait_ms=30000 HTTP/1.1\r\nHost: phone\r\n\r\n")
            assertTrue(jpeg.substringBefore("\r\n\r\n"), jpeg.contains("X-Sha256: "))
            val gone = exchange("DELETE /shots/k1 HTTP/1.1\r\nHost: phone\r\n\r\n")
            assertTrue(gone, gone.startsWith("HTTP/1.1 200"))
        }
    }

    /** One request on a connection of its own, and everything the node answers until it closes it. */
    private fun raw(port: Int, request: String): String = Socket(InetAddress.getLoopbackAddress(), port).use { socket ->
        socket.soTimeout = 5000
        socket.getOutputStream().apply {
            write(request.toByteArray())
            flush()
        }
        String(socket.getInputStream().readBytes(), Charsets.ISO_8859_1)
    }

    @Test
    fun aHeadIsItsGetWithoutTheBody() {
        val both = raw(
            server.port,
            "HEAD /status HTTP/1.1\r\nHost: phone\r\n\r\nGET /healthz HTTP/1.1\r\nHost: phone\r\nConnection: close\r\n\r\n",
        )
        assertTrue(both, both.startsWith("HTTP/1.1 200"))
        val first = both.substringBefore("\r\n\r\n")
        assertTrue(first, Regex("Content-Length: (\\d+)").find(first)!!.groupValues[1].toInt() > 100)
        // no body: what follows the head is the next answer
        val rest = both.substringAfter("\r\n\r\n")
        assertTrue(rest, rest.startsWith("HTTP/1.1 200"))
        assertTrue(rest, rest.endsWith("ok"))
    }

    @Test
    fun aLengthThatIsNotANumberIsRefusedNotReadAsTheNextRequest() {
        val answer = raw(server.port, "POST /shots HTTP/1.1\r\nHost: phone\r\nContent-Length: abc\r\n\r\nGET /status HTTP/1.1\r\n\r\n")
        assertTrue(answer, answer.startsWith("HTTP/1.1 400"))
        assertTrue(answer, answer.contains("Content-Length"))
        assertFalse(answer, answer.contains("easyscanner.hosted"))
        assertEquals(0, camera.taken)
    }

    @Test
    fun noMoreConnectionsThanTheNodeAllowsAndTheRestAreToldSo() {
        HostedHttpServer(InetAddress.getLoopbackAddress(), 0, maxConnections = 2) { node.handle(it) }.use { small ->
            val held = (1..2).map { Socket(InetAddress.getLoopbackAddress(), small.port) }
            try {
                // both are being served
                for (s in held) {
                    s.soTimeout = 5000
                    s.getOutputStream().write("GET /healthz HTTP/1.1\r\nHost: phone\r\n\r\n".toByteArray())
                    val head = StringBuilder()
                    while (!head.endsWith("\r\n\r\nok")) head.append(s.getInputStream().read().toChar())
                }
                val third = raw(small.port, "GET /healthz HTTP/1.1\r\nHost: phone\r\n\r\n")
                assertTrue(third, third.startsWith("HTTP/1.1 503"))
                assertTrue(third, third.contains("too many connections"))
                // one leaves: there is room again
                held[0].close()
                var again = ""
                val giveUp = System.nanoTime() + 5_000_000_000L
                while (System.nanoTime() < giveUp) {
                    again = try {
                        raw(small.port, "GET /healthz HTTP/1.1\r\nHost: phone\r\nConnection: close\r\n\r\n")
                    } catch (e: java.io.IOException) {
                        e.toString()
                    }
                    if (again.startsWith("HTTP/1.1 200")) break
                    Thread.sleep(20)
                }
                assertTrue(again, again.startsWith("HTTP/1.1 200"))
            } finally {
                held.forEach { it.close() }
            }
        }
    }

    @Test
    fun aPreviewNobodyReadsGivesItsConnectionBack() {
        HostedHttpServer(InetAddress.getLoopbackAddress(), 0, maxConnections = 1, streamWriteTimeoutMs = 300) { node.handle(it) }.use { one ->
            Socket(InetAddress.getLoopbackAddress(), one.port).use { viewer ->
                // asks for the preview and never reads a byte of it: the stream soon stands in a write
                viewer.getOutputStream().write("GET /preview HTTP/1.1\r\nHost: phone\r\n\r\n".toByteArray())
                viewer.getOutputStream().flush()
                val full = try {
                    raw(one.port, "GET /healthz HTTP/1.1\r\nHost: phone\r\nConnection: close\r\n\r\n")
                } catch (e: java.io.IOException) {
                    e.toString()
                }
                // the one place is taken
                assertFalse(full, full.startsWith("HTTP/1.1 200"))
                var again = ""
                val giveUp = System.nanoTime() + 8_000_000_000L
                while (System.nanoTime() < giveUp) {
                    again = try {
                        raw(one.port, "GET /healthz HTTP/1.1\r\nHost: phone\r\nConnection: close\r\n\r\n")
                    } catch (e: java.io.IOException) {
                        e.toString()
                    }
                    if (again.startsWith("HTTP/1.1 200")) break
                    Thread.sleep(50)
                }
                assertTrue(again, again.startsWith("HTTP/1.1 200"))
            }
        }
    }

    @Test
    fun aRequestSentAByteNowAndThenDoesNotHoldAConnection() {
        HostedHttpServer(InetAddress.getLoopbackAddress(), 0, requestTimeoutMs = 300) { node.handle(it) }.use { quick ->
            Socket(InetAddress.getLoopbackAddress(), quick.port).use { socket ->
                socket.soTimeout = 200
                val out = socket.getOutputStream()
                val started = System.nanoTime()
                var closedAfterMs = -1L
                // a byte about every 200 ms: each arrives within the read timeout, the request never ends
                for (c in "GET /status-that-never-ends-".repeat(4)) {
                    try {
                        out.write(c.code)
                        out.flush()
                        if (socket.getInputStream().read() < 0) {
                            closedAfterMs = (System.nanoTime() - started) / 1_000_000
                            break
                        }
                    } catch (_: java.net.SocketTimeoutException) {
                        // nothing to read yet: still open
                    } catch (_: java.io.IOException) {
                        closedAfterMs = (System.nanoTime() - started) / 1_000_000
                        break
                    }
                }
                assertTrue("closed after $closedAfterMs ms", closedAfterMs in 0..3000)
            }
        }
    }

    @Test
    fun whatIsNotInTheContractIsRefusedPlainly() {
        assertEquals(400, call("POST", "/shots", """{"id":"has space","wait":"exposed"}""").code)
        assertEquals(400, call("POST", "/shots", """{"id":"../../etc","wait":"exposed"}""").code)
        assertEquals(400, call("POST", "/shots", """{"id":"-leading","wait":"exposed"}""").code)
        assertEquals(400, call("POST", "/shots", """{"id":"s1","timeout_ms":999999}""").code)
        assertEquals(400, call("POST", "/shots", "not json").code)
        assertEquals(400, call("POST", "/shots", """{"id":"s1","wait":"later"}""").code)
        assertEquals(0, camera.taken)
        val missing = call("GET", "/photo.jpg")
        assertEquals(404, missing.code)
        assertTrue(missing.error.isNotEmpty())
        // the routes of the wire before version 1 are gone, without aliases
        for (old in listOf("/video", "/sensors.json")) assertEquals(old, 404, call("GET", old).code)
        assertEquals(405, call("POST", "/tilt", "{}").code)
        assertEquals(405, call("POST", "/status", "{}").code)
        assertEquals(404, call("GET", "/shots/nobody").code)
        assertEquals(404, call("GET", "/shots/nobody.jpg?wait_ms=50").code)
        assertTrue(store.listFiles()!!.isEmpty())
    }

    @Test
    fun aShotNotExposedInTimeSaysSoAndTheSameIdWaitsOn() {
        // not exposed in time: the record so far, and the same id asked again waits on
        camera.automatic = false
        val slow = call("POST", "/shots", """{"id":"s1","meta":{},"wait":"exposed","timeout_ms":150}""")
        assertEquals(504, slow.code)
        assertEquals("queued", slow.json.getString("state"))
        camera.expose(0)
        val again = trigger("s1")
        assertEquals(200, again.code)
        assertEquals("exposed", again.json.getString("state"))
        assertEquals(1, camera.taken)
    }

    @Test
    fun aShotMayBeAskedForWithoutWaitingOrWithoutAName() {
        camera.automatic = false
        val asked = call("POST", "/shots", """{"id":"s1","wait":"none"}""")
        assertEquals(202, asked.code)
        assertEquals("queued", asked.json.getString("state"))
        camera.automatic = true
        // no id: the node names it, and the default is to wait for the exposure
        val named = call("POST", "/shots", "{}")
        assertEquals(201, named.code)
        assertTrue(named.json.getString("id"), named.json.getString("id").startsWith("s"))
        assertEquals(200, fetch(named.json.getString("id")).code)
        assertEquals("ok", String(call("GET", "/healthz").bytes))
    }

    @Test
    fun stoppingTheNodeFreesEveryStillAndEndsEveryWait() {
        camera.automatic = false
        assertEquals(202, call("POST", "/shots", """{"id":"s0","wait":"none"}""").code)
        assertNotNull(call("GET", "/shots/s0").json)
        camera.automatic = true
        assertEquals(201, trigger("s1").code)
        assertEquals(200, fetch("s1").code)
        assertEquals(1, store.listFiles()!!.size)
        val waiting = CountDownLatch(1)
        var late: Reply? = null
        Thread {
            late = fetch("s0", waitMs = 30_000)
            waiting.countDown()
        }.start()
        Thread.sleep(150)
        node.close()
        assertTrue(waiting.await(5, TimeUnit.SECONDS))
        assertTrue(late!!.code in listOf(404, 504))
        assertEquals(0, store.listFiles()!!.size)
        assertNull(camera.shots.getOrNull(5))
    }
}

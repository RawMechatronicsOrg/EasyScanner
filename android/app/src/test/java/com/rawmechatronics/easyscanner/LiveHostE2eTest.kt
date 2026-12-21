package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.FrameResult.Ev
import com.rawmechatronics.easyscanner.FrameResult.H
import org.json.JSONArray
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.net.InetAddress
import java.net.ServerSocket
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

/**
 * The app's own stream code against the PC's own host, end to end, both
 * ways of connecting (`docs/STREAM.md`): the phone's side is the app's
 * Kotlin ([RemoteEngine], [StreamSession], [StreamClient] phone-led;
 * [HostedApi], [HostedStreamer], [HostedStream] hosted), the PC's side the
 * `easyscanner-host` program running its engine. Only what runs on a phone
 * alone is not the app's: the camera, its capture results, the hardware
 * encoder and the sensors are a film the host crate's example
 * `live-e2e-film` renders with the engine's synthetic camera (the board
 * from known poses, then a block on it swept by the laser) and encodes with
 * libx264, played at 30 frames a second ([FilmCamera]).
 *
 * Checked, each way: the connection and both `HELLO`s, the commands and
 * their answers, the results that come back (how many, how old, their poses
 * against the truth), the status lines, the stills the engine asks for, the
 * calibrations it saves, the end; then the capture the host wrote (every
 * frame sent, every IMU sample, every still) and that `easyscanner-host
 * replay` of it is the live run: every frame's events and check as logged,
 * the same laser plane, the same cloud, the same poses.
 *
 * Skipped without the host and the film (`EASYSCANNER_E2E_HOST`,
 * `EASYSCANNER_E2E_FILM`, [E2eSetup]); `android/tools/live-e2e.ps1` builds
 * both in WSL and runs it. Each test writes what it measured to
 * `report.json` beside its captures.
 */
class LiveHostE2eTest {
    private val toClose = CopyOnWriteArrayList<AutoCloseable>()

    @After
    fun tearDown() {
        for (c in toClose.reversed()) {
            try {
                c.close()
            } catch (_: Exception) {
            }
        }
    }

    private fun need(): Pair<E2eSetup, E2eFilm> {
        val (s, why) = E2eSetup.load()
        assumeTrue(why, s != null)
        return s!! to E2eFilm(s.film)
    }

    private fun until(what: String, timeoutMs: Long, test: () -> Boolean) {
        val end = System.nanoTime() + timeoutMs * 1_000_000L
        while (!test()) {
            if (System.nanoTime() > end) throw AssertionError("not within $timeoutMs ms: $what")
            Thread.sleep(10)
        }
    }

    /** One result as the screen got it: its frame, how old it was then (ns), its header. */
    private class Got(val tsNs: Long, val ageNs: Long, val header: FloatArray) {
        val events get() = header[H.EVENTS].toInt()
    }

    /** The scan screen: the results, the status lines and the still requests its engine hands it. */
    private class Screen(private val clock: () -> Long) : FrameProcessor.Listener {
        val got = CopyOnWriteArrayList<Got>()
        /** Every event the results carried. */
        @Volatile var events = 0
        val messages = AtomicInteger()
        @Volatile var lastMessages: String? = null
        val stillsAsked = CopyOnWriteArrayList<String>()
        val errors = CopyOnWriteArrayList<String>()
        @Volatile var onStill: ((String) -> Unit)? = null
        @Volatile var onDrawn: ((FrameResult) -> Unit)? = null

        override fun onResult(r: FrameResult) {
            got += Got(r.timestampNs, clock() - r.timestampNs, r.data.copyOf(H.LEN))
            events = events or r.events()
            // the overlay draws it at once: how old it was then goes into STATUS
            onDrawn?.invoke(r)
        }

        override fun onMessages(json: String) {
            messages.incrementAndGet()
            lastMessages = json
        }

        override fun onPhotoDue() {}

        override fun onStillAsked(tag: String) {
            stillsAsked += tag
            onStill?.invoke(tag)
        }

        override fun onError(msg: String) {
            errors += msg
        }

        /** The first result whose events have [ev]; null for none. */
        fun first(ev: Int): Got? = got.firstOrNull { it.events and ev != 0 }
    }

    /** The commands the screen sent and their answers, which come on the main thread. */
    private class Commands(private val engine: RemoteEngine) {
        class Sent(val cmd: Cmd, val arg: String?) {
            private val answer = LinkedBlockingQueue<String>()
            @Volatile var text: String? = null
                private set

            fun answered(a: String) {
                text = a
                answer.put(a)
            }

            fun await(timeoutS: Long = 15): String = text ?: answer.poll(timeoutS, TimeUnit.SECONDS) ?: throw AssertionError("no answer to $cmd within $timeoutS s")
        }

        val sent = CopyOnWriteArrayList<Sent>()

        fun send(cmd: Cmd, arg: String? = null): Sent = Sent(cmd, arg).also { s ->
            sent += s
            engine.command(cmd, arg) { s.answered(it) }
        }
    }

    // ── phone-led ───────────────────────────────────────────────────────────

    /**
     * The scan screen with its engine on the PC: the phone connects to
     * `easyscanner-host serve`, configures the engine and leads it as the
     * guided flow does (the camera calibration checked, the laser plane,
     * then a scan with photos, exported and closed), the film streaming
     * all the while; the screen's `END` ends the stream.
     */
    @Test
    fun phoneLedTheScanScreensEngineRunsOnTheRealHost() {
        val (setup, film) = need()
        val out = setup.dir("phone-led")
        val host = setup.host("serve", "--out", out, "--bind", setup.serveBind, "--port", "0", "--once", "--seconds", "240", "--no-stdin")
        toClose += host
        val port = host.line("listening ").trim().toInt()

        val clock = E2eCamera.clock()
        val main = Executors.newSingleThreadExecutor { r -> Thread(r, "main").apply { isDaemon = true } }
        toClose += AutoCloseable { main.shutdownNow() }
        val screen = Screen(clock)
        val imu = FakeImu()
        val kept = ConcurrentHashMap<String, String>()
        val engine = RemoteEngine(
            screen, { main.execute(it) }, imu, keep = { n, c -> kept[n] = c?.toString() ?: "null" },
            device = { JSONObject().put("battery_pct", 80).put("charging", true).put("thermal", "none") },
        )
        val camera = FilmCamera(film, clock, engine, imu)
        screen.onDrawn = { engine.drawn(it) }
        // the camera takes the still with its next frame; its JPEG comes a little later, on the still thread
        screen.onStill = { tag ->
            camera.captureStill({ f ->
                Thread {
                    Thread.sleep(E2eCamera.JPEG_MS)
                    engine.still(Still(E2eCamera.jpeg(f.tsNs), f.tsNs, E2eCamera.STILL_W, E2eCamera.STILL_H, f, tag, "timestamp"))
                }.apply { isDaemon = true }.start()
            }, { why -> engine.stillFailed(tag, why) })
        }
        // the screen configures its engine as the camera opens, before the stream is set up
        engine.configure(appConfig(film, imu))
        val streamId = StreamProtocol.newStreamId()
        val video = RemoteEngine.Video(
            clock, film.fps, film.codec, monotonicOffsetNs = null, keyFrame = { camera.keyFramesAsked.incrementAndGet() },
            bootMinusMono = { E2eCamera.BOOT_MINUS_MONO_NS }, failure = { null },
        )
        val session = engine.open(streamId, { StreamProtocol.phoneHello(streamId, VERSION, RemoteEngine.ACCEPTS, phoneHello(film, imu)) }, video)
        toClose += AutoCloseable { session.abandon("the test ended") }
        StreamClient(session, setup.pcAddress, port).start()
        until("connected to the host (${setup.pcAddress}:$port)", 20_000) { engine.link is RemoteEngine.Link.Connected }
        val hostEngine = (engine.link as RemoteEngine.Link.Connected).engine
        assertEquals("the host runs an engine of this header", H.LEN, hostEngine?.getInt("frame_out_header"))

        // the guided flow: the camera calibration the phone holds is checked, then the laser plane, then the scan
        val commands = Commands(engine)
        camera.play()
        commands.send(Cmd.CALIB_CHECK)
        until("the camera check or the scan's frames", 60_000) { screen.events and (Ev.INTRINSICS_VERIFIED or Ev.INTRINSICS_SAVED) != 0 || camera.next >= film.scanFrom }
        if (screen.events and (Ev.INTRINSICS_VERIFIED or Ev.INTRINSICS_SAVED) != 0) commands.send(Cmd.PLANE_START)
        until("the laser plane or the scan's frames", 60_000) { screen.events and Ev.PLANE_SAVED != 0 || camera.next >= film.scanFrom }
        // the user sets the block down and starts the scan: a new session with photos
        until("the block on the board", 60_000) { camera.next >= film.scanFrom }
        if (screen.got.lastOrNull()?.header?.get(H.PLANE_ACTIVE)?.let { it > 0.5f } == true) commands.send(Cmd.PLANE_STOP)
        val photos = JSONObject().put("dir", "$PHONE_FILES/sessions/20261221-120500").put("session_id", "20261221-120500")
            .put("started_utc", "2026-12-21T12:05:00Z").put("serial", 1).put("photos", true).put("fresh", true)
        val opened = commands.send(Cmd.PHOTOS_START, photos.toString()).await()
        if (opened.startsWith("photos on")) commands.send(Cmd.SCAN_START)
        assertTrue("the film played to its end", camera.over.await(60, TimeUnit.SECONDS))
        // paused, exported, finished: the PC closes the session
        commands.send(Cmd.SCAN_STOP)
        val export = "$PHONE_FILES/exports/live-e2e.ply"
        commands.send(Cmd.EXPORT_PLY, export)
        commands.send(Cmd.PHOTOS_STOP)
        for (c in commands.sent) c.await()
        Thread.sleep(500)
        val counters = session.counters()
        val released = CountDownLatch(1)
        engine.release { released.countDown() }
        assertTrue("the stream closed", released.await(15, TimeUnit.SECONDS))
        val exit = host.finish(180, File(out, "host.log"))
        val text = host.stdout
        assertEquals("easyscanner-host serve exited\n$text\n${host.stderr}", 0, exit)
        assertTrue(text, text.contains("ended: end (${RemoteEngine.END_REASON}); outcome done; 1 connection(s)"))
        assertTrue(engine.link.toString(), engine.link is RemoteEngine.Link.Closed)
        assertTrue("the screen heard no error: ${screen.errors}", screen.errors.isEmpty())

        val report = JSONObject().put("mode", "phone-led").put("host", text.trim())
        val sent = counters.getLong("frames_sent")
        report.put("phone", counters)
        // every command answered; the session opened, and the paths the phone gave come back as its own
        val answers = JSONArray(commands.sent.map { JSONObject().put("cmd", it.cmd.name).put("arg", it.arg ?: JSONObject.NULL).put("answer", it.text) })
        report.put("commands", answers)
        val refused = commands.sent.filter { it.text!!.startsWith("refused") }
        assertTrue("refused: ${refused.map { "${it.cmd} ${it.text}" }}", refused.isEmpty())
        assertTrue(opened, opened.startsWith("photos on"))
        val exported = commands.sent.first { it.cmd == Cmd.EXPORT_PLY }.text!!
        assertTrue(exported, exported.contains(export))
        // the guided flow's events, made on the phone from what the host never drops
        val verified = screen.first(Ev.INTRINSICS_VERIFIED or Ev.INTRINSICS_SAVED)
        val planeSaved = screen.first(Ev.PLANE_SAVED)
        report.put("camera_checked_at_frame", verified?.let { camera.frameAt(it.tsNs) } ?: JSONObject.NULL)
        report.put("plane_saved_at_frame", planeSaved?.let { camera.frameAt(it.tsNs) } ?: JSONObject.NULL)
        assertTrue("the camera calibration held its check", verified != null)
        assertTrue("the laser plane was saved before the block came", planeSaved != null && camera.frameAt(planeSaved.tsNs)!! < film.scanFrom)
        assertTrue("the plane kept in the phone's files: ${kept.keys}", kept["laser_plane.json"]?.startsWith("{") == true)
        assertTrue("the engine's status lines", screen.messages.get() > 0)
        assertTrue("the engine asked for photos", camera.stills.isNotEmpty())
        assertEquals("a still for every request, or why not", screen.stillsAsked.size, camera.stills.size + camera.stillsFailed.get())
        report.put("stills", JSONObject().put("asked", screen.stillsAsked.size).put("taken", camera.stills.size).put("failed", camera.stillsFailed.get()))

        val capture = E2eCapture.of(out)
        report.put("capture", capture.dir.name)
        checkResults(report, film, camera, screen.got, sent)
        checkCapture(report, capture, camera, sent, streamId, "end", imuSent = camera.imuSamples.get())
        assertEquals("every still in the capture", camera.stills.toList(), capture.stills)
        checkReplay(report, setup, film, capture, screen.got)
        report.put("kept", JSONArray(kept.keys.sorted()))
        File(out, "report.json").writeText(report.toString(2) + "\n")
        println(summary(report))
    }

    // ── hosted ──────────────────────────────────────────────────────────────

    /**
     * The PC leads: the app's hosted node (its HTTP API and its stream side)
     * listens, `easyscanner-host live` locks the camera, takes the phone's
     * calibration (`GET /calibration`), opens the stream, connects to the
     * port the answer names and runs its script (the camera calibration
     * checked, the plane, the scan with photos) until it ends the stream;
     * the node closes it as `/stream/close` would.
     */
    @Test
    fun hostedTheRealHostLeadsTheAppsNode() {
        val (setup, film) = need()
        val out = setup.dir("hosted")
        val files = setup.dir("hosted-phone-files")
        // the calibration the app holds, as its calibration screen wrote it
        File(files, "live_intrinsics.json").writeText(film.intrinsics.toString(2) + "\n")
        val imu = FakeImu()
        val video = FilmStreamVideo(film, imu)
        val node = HostedApi(
            FilmHostedCamera(video, imu, film.intrinsics), setup.dir("hosted-shots"), VERSION,
            streamPort = 0, streamSocket = { ServerSocket(it, 4, InetAddress.getByName(setup.phoneAddress)) },
            calibrationDir = files, deviceInfo = { JSONObject().put("manufacturer", "JVM").put("model", "live-e2e").put("sdk_int", 34) },
        )
        toClose += AutoCloseable { node.close() }
        val http = HostedHttpServer(InetAddress.getByName(setup.phoneAddress), 0) { node.handle(it) }
        toClose += http
        // the hosted screen draws each result over its picture as it comes
        val got = CopyOnWriteArrayList<Got>()
        node.streamScreen.onResult = {
            node.streamScreen.results.latest()?.let { r ->
                got += Got(r.timestampNs, video.clock() - r.timestampNs, r.data.copyOf(H.LEN))
                node.streamScreen.drawn(r)
            }
        }
        // the whole film, then a little more: the host ends the stream
        val seconds = film.frames.size / film.fps + 3
        val host = setup.host(
            "live", "http://${setup.phoneAddress}:${http.port}", "--out", out, "--lock", "--photos", "--calibration",
            "--seconds", seconds, "--no-stdin",
        )
        toClose += host
        val exit = host.finish(seconds + 180L, File(out, "host.log"))
        val text = host.stdout
        assertEquals("easyscanner-host live exited\n$text\n${host.stderr}", 0, exit)
        assertTrue(text, text.contains("ended: host (done); outcome done; 1 connection(s)"))
        val script = text.lines().firstOrNull { it.trimStart().startsWith("script:") } ?: throw AssertionError("no script line\n$text")
        assertTrue(text, script.contains("calib done at frame") && script.contains("plane done at frame") && script.contains("scan from frame"))
        val closed = JSONObject(text.lines().first { it.trimStart().startsWith("/stream/close: ") }.trim().removePrefix("/stream/close: "))
        assertEquals("closed", closed.getString("state"))
        assertEquals("the host ended the stream: done", closed.getString("reason"))
        // the node is the stills' again
        val status = node.handle(HostedRequest("GET", "/status", emptyMap(), emptyMap(), ByteArray(0))) as HostedResponse.Bytes
        assertTrue(JSONObject(String(status.body)).isNull("stream"))
        assertEquals(listOf(true, false), video.feeds.toList())
        val camera = video.camera!!

        val report = JSONObject().put("mode", "hosted").put("host", text.trim()).put("phone", closed)
        val sent = closed.getLong("frames_sent")
        assertTrue("the plane the PC's engine saved, kept as the open asked: ${video.kept.keys}", video.kept["laser_plane.json"]?.startsWith("{") == true)
        assertTrue("the script's scan took photos", camera.stills.isNotEmpty())
        // STATUS counts the failed ones too
        assertEquals("every still went", (camera.stills.size + camera.stillsFailed.get()).toLong(), closed.getLong("stills_sent"))
        report.put("stills", JSONObject().put("taken", camera.stills.size).put("failed", camera.stillsFailed.get()))
        assertTrue("the engine's status lines on the screen", node.streamScreen.messages != null)
        assertTrue("the host's status on the screen", node.streamScreen.hostStatus != null)
        assertTrue("the cloud on the screen", node.streamScreen.cloudCount > 0)

        val capture = E2eCapture.of(out)
        report.put("capture", capture.dir.name)
        checkResults(report, film, camera, got, sent)
        checkCapture(report, capture, camera, sent, capture.meta.getJSONObject("record").getString("stream_id"), "host", imuSent = null)
        assertEquals("every still in the capture", camera.stills.toList(), capture.stills)
        // calibration/ as the phone holds it, byte for byte
        assertArrayEquals(File(files, "live_intrinsics.json").readBytes(), File(capture.dir, "calibration/live_intrinsics.json").readBytes())
        checkReplay(report, setup, film, capture, got)
        report.put("kept", JSONArray(video.kept.keys.sorted()))
        File(out, "report.json").writeText(report.toString(2) + "\n")
        println(summary(report))
    }

    // ── the checks both ways share ──────────────────────────────────────────

    /**
     * The results the phone got: most frames' (one for each frame the
     * host's engine took), each of a frame the phone sent, with the header
     * of this app's engine; how old they were when they came; the poses
     * against the truth.
     */
    private fun checkResults(report: JSONObject, film: E2eFilm, camera: FilmCamera, got: List<Got>, sent: Long) {
        val (median, p95) = E2eChecks.spread(got.map { it.ageNs / 1e6 })
        var board = 0
        var within = 0
        var sum2 = 0.0
        for (g in got) {
            val i = camera.frameAt(g.tsNs) ?: throw AssertionError("a result of a frame never sent: ${g.tsNs}")
            if (g.header[H.DETECTED] != 1f) continue
            val c = film.frames[i].cameraMm
            val e = Math.sqrt((0..2).sumOf { k -> (g.header[H.CAM_X + k] - c[k]).let { it * it } })
            board++
            if (e < 1.5 && g.header[H.REPROJ_RMS] < 0.5f) within++
            sum2 += e * e
        }
        val rms = Math.sqrt(sum2 / maxOf(board, 1))
        report.put("frames_given", camera.givenTimes.size).put("frames_sent", sent).put("results", got.size)
            .put("result_age_ms", JSONObject().put("median", round(median)).put("p95", round(p95)))
            .put("poses", JSONObject().put("with_board", board).put("within_1_5mm_0_5px", round(within.toDouble() / maxOf(board, 1)))
                .put("rms_mm", round(rms)))
            .put("key_frames_asked_of_the_camera", camera.keyFramesAsked.get())
        assertTrue("$sent of ${camera.givenTimes.size} frames sent", sent >= camera.givenTimes.size * 0.9)
        assertTrue("${got.size} results for $sent frames", got.size > sent / 2)
        assertTrue("results ${median.toInt()} ms old (median), ${p95.toInt()} ms (p95)", median < 500 && p95 < 1500)
        assertTrue("poses: $board with the board, rms $rms mm, $within within", board > 100 && within >= 0.95 * board && rms < 0.75)
    }

    /** The capture the host wrote: everything the phone sent, in a capture that is whole. */
    private fun checkCapture(report: JSONObject, capture: E2eCapture, camera: FilmCamera, sent: Long, streamId: String, end: String, imuSent: Long?) {
        val record = capture.meta.getJSONObject("record")
        assertEquals("stream", record.getString("mode"))
        assertEquals(streamId, record.getString("stream_id"))
        assertEquals("sensor", capture.meta.getJSONObject("clocks").getString("video_timebase"))
        assertEquals(E2eCamera.BOOT_MINUS_MONO_NS, capture.meta.getJSONObject("clocks").getLong("boot_minus_mono_ns"))
        assertEquals(capture.run.toString(), "done", capture.run.getString("outcome"))
        assertEquals(end, capture.stream.getString("end"))
        assertEquals(1, capture.stream.getInt("connections"))
        // the film's records are the frames the phone sent, in order
        assertEquals(sent.toInt(), capture.records.size)
        assertTrue("records of frames given to the encoder", camera.givenTimes.containsAll(capture.records))
        assertEquals(capture.records.sorted(), capture.records)
        // nothing was lost and every frame decoded: the host had no reason to ask the phone for a key frame
        assertEquals("frames undecodable", 0, capture.stream.getInt("frames_undecodable"))
        assertEquals("key frames the host asked for, with nothing lost: ${capture.stream}", 0, capture.stream.getInt("key_frames_asked"))
        val samples = capture.run.getLong("imu_samples")
        if (imuSent != null) {
            // what the last tick drained after the END went nowhere
            assertTrue("$samples IMU samples written of $imuSent", samples in (imuSent - 40)..imuSent)
        }
        assertTrue("$samples IMU samples", samples > 0)
        assertTrue("clock exchanges", capture.exchanges >= 20)
        report.put("capture_stream", capture.stream).put("imu_samples", samples).put("clock_exchanges", capture.exchanges)
            .put("frames_logged", capture.framesLogged)
        assertTrue("the engine processed ${capture.framesLogged} of $sent frames", capture.framesLogged >= sent / 2)
    }

    /**
     * `easyscanner-host replay` of the capture is the live run: every frame
     * the engine took, with its events and check as logged; the same laser
     * plane and cloud; and the poses the phone was sent are the replay's.
     */
    private fun checkReplay(report: JSONObject, setup: E2eSetup, film: E2eFilm, capture: E2eCapture, got: List<Got>) {
        val out = File(capture.dir.parentFile, "replay")
        out.deleteRecursively()
        val replay = setup.host("replay", capture.dir, "--out", out)
        toClose += replay
        val code = replay.finish(300, File(capture.dir.parentFile, "replay.log"))
        val summary = replay.stdout
        assertEquals("easyscanner-host replay exited\n$summary\n${replay.stderr}", 0, code)
        val n = capture.framesLogged
        assertTrue(summary, summary.contains("fresh, $n frames logged): $n processed (0 raw, $n film), 0 in no file"))
        val (events, check, answers) = E2eChecks.asLogged(summary)
        report.put("replay", JSONObject().put("summary", summary.trim()).put("events_as_logged", "${events.first}/${events.second}")
            .put("check_as_logged", "${check.first}/${check.second}").put("answers_as_logged", "${answers.first}/${answers.second}"))
        assertEquals(summary, n to n, events)
        assertEquals(summary, n to n, check)
        assertEquals(summary, answers.second, answers.first)
        val livePlane = File(capture.engine, "laser_plane.json")
        assertArrayEquals("the same plane", livePlane.readBytes(), File(out, "engine/laser_plane.json").readBytes())
        val liveSession = capture.session(capture.engine) ?: throw AssertionError("no session in ${capture.engine}")
        val replaySession = capture.session(out) ?: throw AssertionError("no session in $out")
        val livePly = File(liveSession, "laser.ply")
        assertArrayEquals("the same cloud", livePly.readBytes(), File(replaySession, "laser.ply").readBytes())
        // the poses the phone got are the replay's
        val replayed = E2eChecks.replayed(File(out, "results.jsonl"))
        var compared = 0
        var worst = 0.0
        for (g in got) {
            val r = replayed[g.tsNs] ?: continue
            for (k in 0..2) worst = maxOf(worst, Math.abs(r[k] - g.header[H.CAM_X + k]))
            compared++
        }
        report.getJSONObject("replay").put("poses_compared", compared).put("pose_worst_mm", worst)
        assertTrue("$compared poses compared", compared > 100)
        assertTrue("the replay's poses are the live run's: $worst mm apart at worst", worst < 0.0015)

        // and the truth: the plane, the cloud
        val (deg, mm) = E2eChecks.planeError(JSONObject(livePlane.readText()), film)
        val (points, zWorst, outside) = E2eChecks.cloudError(livePly, film)
        report.put("plane", JSONObject().put("deg", round(deg, 3)).put("mm", round(mm, 3)))
            .put("cloud", JSONObject().put("points", points).put("height_worst_mm", round(zWorst)).put("off_the_top", round(outside, 4)))
        assertTrue("plane $deg° $mm mm off", deg < 0.5 && mm < 1.5)
        assertTrue("cloud: $points points, height worst $zWorst mm, $outside off the top", points >= 1000 && zWorst < 1.5 && outside < 0.01)
    }

    private fun round(x: Double, digits: Int = 2): Double = if (x.isNaN()) x else Math.round(x * Math.pow(10.0, digits.toDouble())) / Math.pow(10.0, digits.toDouble())

    private fun summary(r: JSONObject): String {
        val age = r.getJSONObject("result_age_ms")
        val replay = r.getJSONObject("replay")
        return String.format(
            Locale.ROOT,
            "live e2e %s: %d frames given, %d sent, %d results (age median %.1f ms, p95 %.1f ms); poses %s; plane %s; cloud %s; replay events %s, check %s, answers %s, poses %d compared (worst %.6f mm)",
            r.getString("mode"), r.getInt("frames_given"), r.getLong("frames_sent"), r.getInt("results"), age.getDouble("median"), age.getDouble("p95"),
            r.getJSONObject("poses"), r.getJSONObject("plane"), r.getJSONObject("cloud"),
            replay.getString("events_as_logged"), replay.getString("check_as_logged"), replay.getString("answers_as_logged"),
            replay.getInt("poses_compared"), replay.getDouble("pose_worst_mm"),
        )
    }

    companion object {
        const val VERSION = "0.7.0+live-e2e"
        /** The app's files on a phone: where the screen's sessions and exports go. */
        const val PHONE_FILES = "/storage/emulated/0/Android/data/com.rawmechatronics.easyscanner/files"

        /**
         * The phone's `HELLO` beyond its first keys, as [PhoneLed] makes it for
         * a camera of the film's size that stamps `realtime`, films on
         * autoexposure and autofocus, and holds the film's calibration.
         */
        internal fun phoneHello(film: E2eFilm, imu: FakeImu): JSONObject {
            val spec = FilmSpec(
                film.cameraId, "realtime", film.width to film.height, film.width to film.height, film.fps, film.codec, E2eCamera.ENCODER,
                20_000_000, FilmFiles.MODE_VBR, null, 1, 0.0, 90, 0L, 0, 0.0, false,
            )
            val camera = CaptureFiles.camera(spec, null, monotonic = false, autoExposure = true, focusLocked = false, videoColor = null)
                .put("chunk_s", JSONObject.NULL)
            val imuHeader = JSONObject(ImuFiles.header(1, ImuSource.REQUESTED_HZ, "realtime", E2eCamera.BOOT_MINUS_MONO_NS, imu.sensors, 0)).apply {
                remove("chunk")
                remove("dropped")
            }
            return JSONObject()
                .put("device", JSONObject().put("platform", "android").put("manufacturer", "JVM").put("model", "live-e2e").put("sdk", 34).put("app_version", VERSION))
                .put("video", JSONObject().put("encoder", E2eCamera.ENCODER).put("prepend_header_requested", true).put("low_latency", true))
                .put("clocks", JSONObject().put("timestamp_source", "realtime").put("video_timebase", "sensor").put("boot_minus_mono_ns", E2eCamera.BOOT_MINUS_MONO_NS))
                .put("camera", camera)
                .put("imu", imuHeader)
                .put("engine_camera", JSONObject().put("id", film.cameraId).put("timestamp_source", "realtime"))
                .put("calibration", JSONObject().put("live_intrinsics.json", film.intrinsics))
        }

        /**
         * The scan screen's `CONFIG`: what [AppSettings.nativeConfig] makes of
         * the app's default settings ([AppSettings.load]) for a camera that
         * stamps `realtime`, with the board the film shows (8 x 8, 36 mm
         * squares, 26.64 mm markers, 5x5_100: the engine's own default).
         * Built here key by key: `nativeConfig` reads `SystemClock`, which
         * the JVM's `android.jar` does not run.
         */
        internal fun appConfig(film: E2eFilm, imu: FakeImu): String = JSONObject()
            .put("board", JSONObject().put("squares_x", 8).put("squares_y", 8).put("square_mm", 36.0).put("marker_mm", 26.64).put("dict", 5))
            .put("laser", JSONObject().put("enabled", true).put("color", "red").put("thresh", 12).put("min_sat", 40).put("without_board", true))
            .put("volume", JSONObject().put("height_mm", 0.0).put("margin_mm", 20.0))
            .put("detector", JSONObject().put("aruco3", false).put("roi_tracking", true))
            .put("markers", JSONObject().put("enabled", false))
            .put("draw", JSONObject().put("grid", true).put("axes", true).put("corners", true).put("volume", true).put("cloud", true))
            .put("camera", JSONObject().put("id", film.cameraId).put("timestamp_source", "realtime"))
            .put(
                "imu",
                JSONObject().put("enabled", true).put("smooth", false).put("record", true).put("boot_minus_mono_ns", E2eCamera.BOOT_MINUS_MONO_NS)
                    .put("requested_hz", ImuSource.REQUESTED_HZ)
                    .put("sensors", JSONArray(imu.sensors.map { s ->
                        JSONObject().put("kind", s.kind).put("name", s.name).put("vendor", s.vendor).put("version", 1)
                            .put("resolution", s.resolution.toDouble()).put("max_range", s.maxRange.toDouble()).put("min_delay_us", s.minDelayUs)
                    })),
            )
            .put(
                "keyframes",
                JSONObject().put("interval_s", 5.0).put("move_mm", 50.0).put("turn_deg", 10.0).put("max_speed_mm_s", 40.0).put("max_turn_deg_s", 8.0),
            )
            .put(
                "gate",
                JSONObject().put("enabled", true).put("min_corners", 12).put("max_reproj_px", 1.2).put("min_margin", 3.0).put("max_speed_mm_s", 50.0)
                    .put("max_turn_deg_s", 10.0).put("max_jump_mm", 3.0).put("recover_frames", 5).put("min_incidence_deg", 15.0)
                    .put("min_mass", 100.0).put("min_range_mm", 120.0).put("max_range_mm", 600.0),
            )
            .put("calib_views", 64)
            .put("plane_views", 10)
            .toString()
    }
}

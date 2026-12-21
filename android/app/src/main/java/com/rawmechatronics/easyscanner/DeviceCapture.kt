package com.rawmechatronics.easyscanner

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraMetadata
import android.media.MediaFormat
import android.os.Build
import android.os.SystemClock
import android.util.Log
import android.util.Size
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.security.MessageDigest
import java.util.Date
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.TimeUnit

/**
 * A device capture (`docs/CAPTURE.md`, mode `device`): while a scan session
 * is open with Settings → Keep raw data on, what the phone's sensors gave,
 * kept raw beside it in `files/captures/<capture_id>/`, for a replay of the
 * scan on a computer:
 *
 * - the analysis stream filmed in chunks, each with a sidecar of its frames'
 *   capture results ([CaptureFilm], [FilmEncoder]: a hosted recording's film);
 * - every IMU batch the engine got, in `imu_NNNN.bin` ([ImuFanOut], [ImuChunks]);
 * - the photo keyframes' JPEGs as `still_NNNN.jpg`, a line each in `stills.jsonl`;
 * - the calibration files the engine started from, in `calibration/`;
 * - the engine's own log of its inputs, `engine.jsonl` (LOG_OPEN, LOG_CLOSE).
 *
 * `capture.json` is written once the film has its first frame (or has none),
 * `run.json` at the close. A film the camera refuses, stills that give way
 * to the film and an engine without the log are said in `record.notes`; the
 * scan itself goes on as it would without a capture.
 *
 * Opened and closed on the main thread; the files are written on the
 * capture's own thread, in the order they were handed over.
 */
class DeviceCapture private constructor(
    val dir: File,
    private val session: File,
    private val files: File,
    private val camera: CameraController,
    private val info: CameraInfo,
    private val chars: CameraCharacteristics,
    private val settings: AppSettings,
    /** The analysis stream's size at the open: the film's, and the size the governor holds. */
    val analysis: Size,
    private val imu: ImuSource?,
    private val stillsAsked: Boolean,
    private val version: String,
) {
    private val io = Executors.newSingleThreadExecutor { r -> Thread(r, "es-capture").apply { isDaemon = true } }
    private val startedUtc = FilmFiles.utc(Date())
    private val bootMinusMono = CaptureFiles.bootMinusMono({ SystemClock.elapsedRealtimeNanos() }, { System.nanoTime() })
    private val timestampSource = FilmFiles.timestampSource(info.timestampRealtime)
    /** Before Android 13 a REALTIME camera hands an encoder the monotonic clock (docs/CAPTURE.md, "Android 12"). */
    private val monotonic = Build.VERSION.SDK_INT < 33 && info.timestampRealtime
    private val notes = CopyOnWriteArrayList<String>()
    /** Set up on the capture's thread, before anything else there reads it. */
    @Volatile private var film: CaptureFilm? = null
    private var setup: FilmEncoder.Setup? = null
    /** The app's calibration of this camera, read at the open. */
    private var intrinsics: JSONObject? = null
    private var calibration: List<String> = emptyList()
    private val droppedAtOpen = imu?.dropped ?: 0L

    // on the capture's thread
    private var imuFiles: ImuChunks? = null
    private var imuError: String? = null
    private var stills = 0
    private var headerWritten = false

    @Volatile private var logAnswer: String? = null
    private val logOpened = CountDownLatch(1)
    @Volatile private var stillsGone: String? = null
    @Volatile private var closing = false
    private val closed = CountDownLatch(1)

    private val fps get() = settings.targetFps
    private val autoExposure get() = !(settings.manualExposure && info.manualSensor)
    /** The film's focus: the locked one, 0 on a lens that does not move, null while autofocus runs. */
    private val focus: Double? get() = when {
        !info.manualFocus -> 0.0
        settings.manualFocus -> settings.focusDiopters.coerceIn(0f, info.maxDiopters).toDouble()
        else -> null
    }

    /** The IMU batches the engine gets, copied into the capture's files on its thread. */
    private val tap = object : ImuFanOut.Tap {
        override fun batch(kind: Int, ts: LongArray, xyz: FloatArray) {
            onIo {
                val c = imuFiles ?: return@onIo
                if (imuError != null) return@onIo
                try {
                    c.add(kind, ts.size, ts, xyz)
                } catch (e: Exception) {
                    imuFailed("the IMU file cannot be written: ${e.message ?: e.javaClass.simpleName}")
                }
            }
        }

        override fun drained() {
            onIo {
                if (imuError != null) return@onIo
                try {
                    imuFiles?.drained()
                } catch (e: Exception) {
                    imuFailed("the IMU file cannot be written: ${e.message ?: e.javaClass.simpleName}")
                }
            }
        }
    }

    /**
     * On the main thread, ahead of the session's own commands and of the
     * stills it asks the camera for: the IMU copies and the engine's log
     * begin, and the camera holds its rebuild for the film, which the
     * capture's thread sets up (the encoder takes a while; the screen does
     * not wait for it).
     */
    private fun start(processor: FrameProcessor, stillSizesAsked: Boolean) {
        if (imu != null) {
            imuFiles = ImuChunks(dir, (CHUNK_S * 1e9).toLong(), { n ->
                ImuFiles.header(n, ImuSource.REQUESTED_HZ, timestampSource, bootMinusMono, imu.sensors, imu.dropped - droppedAtOpen)
            })
        }
        camera.stillResultsWanted = stillSizesAsked
        camera.expectFilm()
        onIo {
            try {
                // a full disk or a refused rename here is a note, never the end of the app
                calibration = try {
                    CaptureFiles.snapshot(files, dir)
                } catch (e: Exception) {
                    notes += "the calibration was not copied: ${e.message ?: e.javaClass.simpleName}"
                    emptyList()
                }
                intrinsics = try {
                    File(files, CaptureFiles.CALIBRATION_FILES[0]).takeIf { it.isFile }?.let { HostedCalibration.block(it.readText(), info.id) }
                } catch (e: Exception) {
                    null
                }
                try {
                    startFilm()
                } catch (e: Exception) {
                    notes += "no film: ${e.message ?: e.javaClass.simpleName}"
                }
            } finally {
                // null: no film, and the stills' rebuild goes ahead without it
                camera.setFilm(film)
            }
        }
        val arg = JSONObject().put("path", File(dir, CaptureFiles.ENGINE_LOG).absolutePath).put("app_version", version)
        processor.openLog(arg.toString(), tap.takeIf { imu != null }) { answer ->
            logAnswer = answer
            logOpened.countDown()
        }
        onIo { writeHeaderWhenReady() }
    }

    /** The encoder at the analysis stream's size, or a note why there is no film. */
    private fun startFilm() {
        val size = analysis.width to analysis.height
        val choice = try {
            FilmEncoder.choose(chars, fps, size)
        } catch (e: Exception) {
            null
        }
        if (choice == null) {
            notes += "no film: no encoder on this phone takes ${size.first}x${size.second} at $fps fps"
            return
        }
        val encoder = FilmEncoder()
        try {
            // constant quality where the encoder has it, else half a bit a pixel (docs/CAPTURE.md, "Lossy video")
            val bitrate = (size.first.toLong() * size.second * fps / 2).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
            val s = encoder.start(choice, size, fps, bitrate, FilmFiles.MODE_CQ)
            encoder.begin(
                dir, CHUNK_S, closed = {},
                ptsOffsetNs = if (monotonic) bootMinusMono else 0L,
                matchUs = if (monotonic) MONOTONIC_MATCH_US else 1L,
            )
            setup = s
            val boot = { SystemClock.elapsedRealtimeNanos() }
            val mono = { System.nanoTime() }
            film = CaptureFilm(
                encoder, s.surface, info.id, size.first, size.second,
                ptsClock = if (monotonic || !info.timestampRealtime) mono else boot,
                cameraClock = if (info.timestampRealtime) boot else mono,
                monotonicOffsetNs = if (monotonic) bootMinusMono else null,
            )
        } catch (e: Exception) {
            encoder.quit()
            notes += "no film: the encoder cannot be set up for ${size.first}x${size.second}: ${e.message ?: e.javaClass.simpleName}"
        }
    }

    /**
     * `capture.json`, once the film has its first frame (its format and a
     * capture result of its session are known then), the camera has refused
     * it, or [HEADER_WAIT_MS] have passed; and once the engine has answered
     * LOG_OPEN.
     */
    private fun writeHeaderWhenReady() {
        val until = System.nanoTime() + HEADER_WAIT_MS * 1_000_000L
        while (!closing && System.nanoTime() < until) {
            val f = film ?: break
            if (f.refusal != null || f.encoder.frames > 0 || f.encoder.failure != null) break
            Thread.sleep(20)
        }
        logOpened.await(maxOf(0L, until - System.nanoTime()) / 1_000_000L, TimeUnit.MILLISECONDS)
        writeHeader()
    }

    private fun writeHeader() {
        if (headerWritten) return
        val f = film?.takeIf { it.refusal == null && it.encoder.failure == null }
        film?.refusal?.let { notes += "no film: $it" }
        film?.stillsRefused?.let { notes += "no stills: $it" }
        stillsGone?.takeIf { film?.stillsRefused == null }?.let { notes += "no stills: $it" }
        val answer = logAnswer
        val engineLog = answer == "ok" || File(dir, CaptureFiles.ENGINE_LOG).exists()
        if (!engineLog) notes += if (answer == null) "no engine log: the engine did not answer LOG_OPEN" else "no engine log: the engine answered \"$answer\""
        val record = CaptureRecord(
            writerVersion = version, chunkS = CHUNK_S, fps = fps,
            imuHz = if (imuFiles != null) ImuSource.REQUESTED_HZ else 0,
            film = f != null, stills = stillsAsked && film?.stillsRefused == null && stillsGone == null,
            engineLog = engineLog, yuv = false, analysisSize = analysis.width to analysis.height,
            sessionId = session.name, notes = notes.toList(),
        )
        val text = CaptureFiles.captureJson(
            dir.name, startedUtc, record,
            CaptureDevice(Build.MANUFACTURER, Build.MODEL, Build.VERSION.SDK_INT, version),
            CaptureClocks(timestampSource, f?.let { if (monotonic) "monotonic" else "sensor" }, bootMinusMono),
            camera = f?.let(::cameraBlock), imu = imu?.takeIf { imuFiles != null }?.let { ImuSource.REQUESTED_HZ to it.sensors },
            calibration = calibration, complete = true,
        )
        try {
            FilmFiles.writeAtomically(dir, CaptureFiles.CAPTURE_JSON, text)
        } catch (e: IOException) {
            Log.w(TAG, "capture.json not written", e)
        }
        headerWritten = true
    }

    /** The camera block: how the film is made ([CaptureFiles.camera]). */
    private fun cameraBlock(f: CaptureFilm): JSONObject {
        val s = setup!!
        val active = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
        val ois = (chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION) ?: IntArray(0))
            .any { it == CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON }
        val spec = FilmSpec(
            cameraId = info.id, timestampSource = timestampSource,
            activeArray = (active?.width() ?: 0) to (active?.height() ?: 0),
            size = s.size, fps = fps, codec = s.codec, encoder = s.encoder, bitrate = s.bitrate,
            bitrateMode = s.bitrateMode, quality = s.quality, keyFrameIntervalS = FilmEncoder.KEY_FRAME_INTERVAL_S,
            chunkS = CHUNK_S, sensorOrientation = info.sensorOrientation,
            exposureNs = if (autoExposure) 0L else (settings.exposureUs * 1000L).let { e -> info.exposureRangeNs?.clamp(e) ?: e },
            iso = if (autoExposure) 0 else info.isoRange?.clamp(settings.iso) ?: settings.iso,
            focusDiopters = focus ?: 0.0,
            // on unless the camera can switch it off, where the camera has it at all
            ois = !info.hasOisOff && ois,
            geometry = cameraGeometry(chars, f.latest),
        )
        val color = f.encoder.outputFormat?.let { fmt ->
            fun int(key: String) = if (fmt.containsKey(key)) fmt.getInteger(key) else null
            CaptureFiles.videoColor(int(MediaFormat.KEY_COLOR_RANGE), int(MediaFormat.KEY_COLOR_STANDARD))
        }
        return CaptureFiles.camera(spec, HostedCalibration.at(intrinsics, focus), monotonic, autoExposure, focus != null, color)
    }

    /** A photo keyframe's JPEG (the still thread): `still_NNNN.jpg` and its line, on the capture's thread. */
    fun still(s: Still) {
        if (closing) return
        onIo {
            val n = stills + 1
            val r = s.result
            val still = CaptureStill(
                n = n, tsNs = s.timestampNs, w = s.width, h = s.height, bytes = s.jpeg.size.toLong(),
                sha256 = MessageDigest.getInstance("SHA-256").digest(s.jpeg).joinToString("") { "%02x".format(it) },
                exposureNs = r?.exposureNs, iso = r?.iso, focusDiopters = r?.focusDiopters, physicalId = r?.physicalId,
                // the JPEG carries its exposure's timestamp, as its result does; no result in time: not paired
                paired = if (r != null) "timestamp" else null, sameRequest = true, id = null,
                intrinsics = HostedCalibration.at(intrinsics, r?.focusDiopters?.toDouble()),
            )
            try {
                val part = File(dir, FilmFiles.partName(still.file))
                part.writeBytes(s.jpeg)
                FilmFiles.publish(part, still.file)
                // the line goes after its file has its name: a line always has its file
                FileOutputStream(File(dir, CaptureFiles.STILLS), true).use { it.write(CaptureFiles.stillLine(still).toByteArray(Charsets.UTF_8)) }
                stills = n
            } catch (e: IOException) {
                notes += "still $n not written: ${e.message}"
                File(dir, still.file).delete()
            }
        }
    }

    /** The scan session takes no more photos (the camera can give no still stream). */
    fun stillsGone(why: String) {
        if (stillsGone == null) stillsGone = why
    }

    /**
     * The capture closes, after what was posted to the engine before this
     * (the session's PHOTOS_STOP): the engine's log closes, the film leaves
     * the camera's session and gets its last chunk, the IMU its last file,
     * and `run.json` is written. [discard]: the session came to nothing, and
     * the capture goes with it. A session the engine deleted because nothing
     * was captured takes its capture along too.
     */
    fun close(processor: FrameProcessor, discard: Boolean = false) {
        if (closing) return
        closing = true
        camera.stillResultsWanted = false
        // posted by the processing thread once the IMU copies have stopped: after every batch it handed over,
        // and on the capture's thread after the film was set up and handed to the camera
        processor.closeLog { answer ->
            if (!onIo { finish(answer, discard) }) finish(answer, discard)
        }
    }

    private fun finish(logClose: String?, discard: Boolean) {
        try {
            if (!headerWritten) writeHeader()
            var outcome = "done"
            var reason = ""
            fun failed(why: String) {
                if (outcome != "failed") {
                    outcome = "failed"
                    reason = why
                }
            }
            val f = film
            if (f != null) {
                // out of the camera's session first: then nothing more is written into the encoder
                val detached = CountDownLatch(1)
                camera.dropFilm(f) { detached.countDown() }
                detached.await(DETACH_WAIT_MS, TimeUnit.MILLISECONDS)
                // an encoder given no frame may never answer its end: there is nothing to finish
                if (f.encoder.frames > 0) {
                    try {
                        f.encoder.end()
                    } catch (e: FilmException) {
                        failed("the film could not be closed: ${e.message}")
                    }
                }
                f.encoder.failure?.let { failed("the film broke off: $it") }
                f.refusal?.takeIf { "no film: $it" !in notes }?.let { notes += "no more film: $it" }
                f.encoder.quit()
            }
            // stills lost after capture.json was written
            (f?.stillsRefused ?: stillsGone)?.takeIf { "no stills: $it" !in notes }?.let { notes += "no more stills: $it" }
            if (imuError == null) {
                try {
                    imuFiles?.close()
                } catch (e: Exception) {
                    imuFailed("the IMU file cannot be written: ${e.message ?: e.javaClass.simpleName}")
                }
            }
            imuError?.let { failed(it) }
            if (logClose != null && logClose != "ok") notes += "LOG_CLOSE answered \"$logClose\""
            try {
                CaptureFiles.changedAtClose(files, dir)
            } catch (e: IOException) {
                notes += "the calibration at the close was not copied: ${e.message}"
            }
            val clock = f?.cameraClock ?: { if (info.timestampRealtime) SystemClock.elapsedRealtimeNanos() else System.nanoTime() }
            val hosted = FilmFiles.runJson(
                FilmFiles.utc(Date()), outcome, reason, f?.encoder?.chunks ?: 0, 0, f?.encoder?.physicalIds ?: emptyList(),
                film = f?.stretches?.map { it[0] to (if (it[1] == CaptureFilm.OPEN) clock() else it[1]) },
                imu = imuFiles?.let { Triple(it.chunks, it.samples, (imu?.dropped ?: 0L) - droppedAtOpen) },
            )
            val run = CaptureFiles.runJson(
                hosted, stills, CaptureFiles.engineFrames(File(dir, CaptureFiles.ENGINE_LOG)),
                CaptureFiles.bootMinusMono({ SystemClock.elapsedRealtimeNanos() }, { System.nanoTime() }), notes.toList(),
            )
            FilmFiles.writeAtomically(dir, FilmFiles.RUN_JSON, run)
        } catch (e: Exception) {
            Log.w(TAG, "capture ${dir.name} not closed cleanly", e)
        } finally {
            if (discard || !session.exists()) dir.deleteRecursively()
            closed.countDown()
            live.remove(session.name, this)
            io.shutdown()
        }
    }

    private fun imuFailed(why: String) {
        if (imuError == null) imuError = why
        imuFiles?.abandon()
    }

    /**
     * [block] on the capture's thread; false once that is gone. Whatever it
     * throws is logged and noted: on Android an uncaught throw on any thread
     * ends the app, and the scan with it.
     */
    private fun onIo(block: () -> Unit): Boolean = try {
        io.execute {
            try {
                block()
            } catch (e: Throwable) {
                Log.e(TAG, "capture ${dir.name}: a write failed", e)
                notes += "a write failed: ${e.message ?: e.javaClass.simpleName}"
            }
        }
        true
    } catch (e: RejectedExecutionException) {
        false
    }

    companion object {
        private const val TAG = "EasyScanner"
        /** The film's, the IMU files' chunk length, s. */
        const val CHUNK_S = 5.0
        /** How long `capture.json` waits for the film's first frame. */
        private const val HEADER_WAIT_MS = 3000L
        private const val DETACH_WAIT_MS = 5000L
        /** A monotonic film's frame and its result, once the offset is taken off, are this close (the offset is read to a few µs). */
        private const val MONOTONIC_MATCH_US = 1000L

        /** The captures of this process not yet closed, by the scan session they are beside. */
        private val live = ConcurrentHashMap<String, DeviceCapture>()

        /**
         * A capture beside scan session [session] (its directory, just
         * opened), in `<external files>/captures/`. [imu]: the sensors when
         * they run, else null; [stills]: the session asks for photo
         * keyframes. Null, with nothing left behind, when the folder cannot
         * be made.
         */
        fun open(
            ctx: Context, session: File, camera: CameraController, processor: FrameProcessor, info: CameraInfo,
            chars: CameraCharacteristics, settings: AppSettings, analysis: Size, imu: ImuSource?, stills: Boolean,
        ): DeviceCapture? {
            val root = CaptureFiles.rootFor(session) ?: return null
            val dir = CaptureFiles.folder(root, session.name)
            if (!dir.mkdirs()) return null
            val c = DeviceCapture(
                dir, session, ctx.filesDir, camera, info, chars, settings, analysis,
                imu?.takeIf { it.sensors.isNotEmpty() }, stills, installedVersion(ctx),
            )
            live[session.name] = c
            try {
                c.start(processor, stills)
            } catch (e: Exception) {
                Log.w(TAG, "capture ${dir.name} not opened", e)
                c.close(processor, discard = true)
                return null
            }
            return c
        }

        /** Waits up to [ms] for the capture beside session [sessionId], if one is closing in this process, to be closed. */
        fun awaitClosed(sessionId: String, ms: Long) {
            live[sessionId]?.takeIf { it.closing }?.closed?.await(ms, TimeUnit.MILLISECONDS)
        }

        /** A capture beside session [sessionId] is still being written: its session is open. */
        fun isOpen(sessionId: String) = live[sessionId]?.closing == false

        /** A capture beside session [sessionId] is open or still closing: its files are not all there yet. */
        fun isLive(sessionId: String) = live.containsKey(sessionId)
    }
}

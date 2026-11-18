package com.rawmechatronics.easyscanner

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Rect
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraAccessException
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.ColorSpaceTransform
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.RggbChannelVector
import android.hardware.camera2.params.SessionConfiguration
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat
import android.media.MediaMuxer
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Size
import android.view.Surface
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executor
import java.util.concurrent.TimeUnit
import kotlin.math.abs

/**
 * The camera of a laser sweep: one Camera2 session on the sweep's fixed
 * profile — exposure time, sensitivity and focus by hand, the white balance
 * frozen while filming, optical and video stabilisation off, no zoom — with a
 * small preview and, while filming, a `MediaCodec` encoder's input surface.
 * The encoder's output is cut into self-contained MP4 chunks ([ChunkCutter])
 * by `MediaMuxer`, and every chunk gets its sidecar: the capture result of
 * each of its frames, joined by the sensor timestamp ([SweepSidecars]).
 *
 * The encoder keeps each frame's sensor timestamp as its presentation time;
 * from Android 13 the camera would hand an encoder surface monotonic time
 * stamps instead, so its output is asked for the sensor's own time base
 * explicitly ([OutputConfiguration.TIMESTAMP_BASE_SENSOR]).
 *
 * Before a sweep the camera shows the preview on its profile, so the laser
 * line and the exposure can be judged ([open], [apply]). A sweep then
 * [prepare]s the encoder (and the session that feeds it), [record]s and
 * [finish]es; after it the preview goes on alone.
 *
 * Camera callbacks run on this class's camera thread, the encoder's on its
 * codec thread; [prepare], [record] and [finish] are called from the sweep's
 * thread and wait for them.
 */
class SweepRecorder(context: Context, val cameraId: String) : SweepCamera {
    private val mgr = context.getSystemService(CameraManager::class.java)
    private val chars = mgr.getCameraCharacteristics(cameraId)
    private val info = CameraInfo.query(mgr, cameraId, 30, 0)
    private val active = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)!!
    /** What can be set by hand on this camera, and what it does not take. */
    val controls = NodeControls(
        cameraId, info.manualSensor, info.maxDiopters,
        info.isoRange?.let { it.lower..it.upper }, info.exposureRangeNs?.let { it.lower..it.upper }, NodeCameras.focusFixed(chars),
    )
    private val realtime = chars.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) == CameraMetadata.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME
    override val clock: () -> Long = if (realtime) ({ SystemClock.elapsedRealtimeNanos() }) else ({ System.nanoTime() })
    private val manualWb = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
        ?.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_POST_PROCESSING) == true
    private val oisModes = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION) ?: IntArray(0)
    /** A camera of several lenses behind one id: the phone may switch among them, and its results say which one took a frame. */
    private val logical = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
        ?.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA) == true
    private val zoomRatio = Build.VERSION.SDK_INT >= 30 && chars.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE) != null
    val sensorOrientation = info.sensorOrientation

    /** The preview: the smallest size of the sensor's aspect at least [PREVIEW_WIDTH] wide. */
    val previewSize: Size = info.textureSizes
        .filter { abs(it.width.toDouble() / it.height - active.width().toDouble() / active.height()) < 0.005 * active.width() / active.height() }
        .filter { it.width >= PREVIEW_WIDTH }.minByOrNull { it.width } ?: info.previewSize

    private val thread = HandlerThread("sweep-camera").apply { start() }
    private val handler = Handler(thread.looper)
    private val executor = Executor { if (!handler.post(it)) it.run() }
    private val codecThread = HandlerThread("sweep-codec").apply { start() }
    private val codecHandler = Handler(codecThread.looper)

    // ── on the camera thread ───────────────────────────────────────────────
    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var preview: Surface? = null
    /** The encoder's surface is fed: the frames go into the film. */
    private var filming = false
    /** The white balance frozen for the film, where the camera takes it by hand; else [awbLocked]. */
    private var wb: Pair<RggbChannelVector, ColorSpaceTransform>? = null
    private var awbLocked = false

    @Volatile private var profile = SweepSettings()
    @Volatile private var latest: TotalCaptureResult? = null
    /** `opening`, `preview`, `error` or `closed`. */
    @Volatile var state = "closed"
        private set
    /** Why the camera is not showing anything. */
    @Volatile var problem: String? = null
        private set

    // ── on the codec thread ────────────────────────────────────────────────
    @Volatile private var codec: MediaCodec? = null
    @Volatile private var encoderSurface: Surface? = null
    private var spec: SweepVideoSpec? = null
    private var outFormat: MediaFormat? = null
    private var cutter = ChunkCutter(5_000_000L)
    @Volatile private var sidecars = SweepSidecars()
    private var muxer: MediaMuxer? = null
    private var track = -1
    private var part: File? = null
    private var sweepDir: File? = null
    private var onClosed: (File) -> Unit = {}
    /** Frames go into the film: between [record] and the end of [finish]. */
    private var muxing = false
    @Volatile private var firstFrame = CountDownLatch(1)
    @Volatile private var ended = CountDownLatch(1)

    @Volatile override var failure: String? = null
        private set
    @Volatile override var frames = 0
        private set
    @Volatile override var chunks = 0
        private set
    /** Frames listed in a sidecar without a capture result. */
    val unmatched get() = sidecars.unmatched

    /** The physical lenses the film's frames came from, as first seen; written on the camera thread. */
    private val physical = java.util.concurrent.CopyOnWriteArrayList<String>()
    override val physicalIds: List<String> get() = physical.toList()

    /** What the camera reports for the latest frame: exposure (ns), ISO, focus (dpt). */
    fun reported(): Triple<Long?, Int?, Float?>? = latest?.let {
        Triple(it.get(CaptureResult.SENSOR_EXPOSURE_TIME), it.get(CaptureResult.SENSOR_SENSITIVITY), it.get(CaptureResult.LENS_FOCUS_DISTANCE))
    }

    // ── preview ─────────────────────────────────────────────────────────────

    /** Opens the camera and shows [texture] on [s]'s profile. */
    @SuppressLint("MissingPermission") // the screen asked for the camera before
    fun open(texture: SurfaceTexture, s: SweepSettings) = handler.post {
        profile = s
        texture.setDefaultBufferSize(previewSize.width, previewSize.height)
        preview = Surface(texture)
        state = "opening"
        problem = controls.refusal()
        try {
            mgr.openCamera(cameraId, executor, object : CameraDevice.StateCallback() {
                override fun onOpened(d: CameraDevice) {
                    if (state == "closed") {
                        d.close()
                        return
                    }
                    device = d
                    previewSession()
                }

                override fun onDisconnected(d: CameraDevice) {
                    d.close()
                    lost(d, "the camera was taken by another app")
                }

                override fun onError(d: CameraDevice, error: Int) {
                    d.close()
                    lost(d, "camera device error $error")
                }
            })
        } catch (e: CameraAccessException) {
            fail("the camera cannot be opened: ${e.message}")
        } catch (e: SecurityException) {
            fail("no camera permission")
        }
    }

    /** A new profile for the preview; while filming the profile stays as it was. */
    fun apply(s: SweepSettings) = handler.post {
        if (filming) return@post
        profile = s
        session?.let { repeat(it) }
    }

    private fun fail(why: String) {
        state = "error"
        problem = why
    }

    /** The device is gone: a film under way breaks off. On the camera thread. */
    private fun lost(d: CameraDevice, why: String) {
        if (device !== d) return
        device = null
        session = null
        latest = null
        if (filming) failure = failure ?: why
        if (state != "closed") fail(why)
    }

    private fun previewSession() {
        val d = device ?: return
        val p = preview ?: return
        session(d, listOf(OutputConfiguration(p)), onReady = { s ->
            session = s
            repeat(s)
            if (state == "opening") state = "preview"
        }, onFailed = { fail("the camera refused the preview") })
    }

    private fun session(d: CameraDevice, outputs: List<OutputConfiguration>, onReady: (CameraCaptureSession) -> Unit, onFailed: () -> Unit) {
        try {
            d.createCaptureSession(SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outputs, executor,
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(s: CameraCaptureSession) {
                        if (device !== d) {
                            s.close()
                            return
                        }
                        onReady(s)
                    }

                    override fun onConfigureFailed(s: CameraCaptureSession) {
                        if (device === d) onFailed()
                    }
                }))
        } catch (e: CameraAccessException) {
            onFailed()
        } catch (e: IllegalStateException) {
            onFailed()
        } catch (e: IllegalArgumentException) {
            onFailed()
        }
    }

    /** The profile on a request: everything by hand, nothing that moves or crops the picture. */
    private fun configure(b: CaptureRequest.Builder) {
        val p = profile
        b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
        b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
        b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, controls.clampExposure(p.exposureNs))
        b.set(CaptureRequest.SENSOR_SENSITIVITY, controls.clampIso(p.iso))
        b.set(CaptureRequest.SENSOR_FRAME_DURATION, 1_000_000_000L / p.fps)
        b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
        // a lens that does not move has no distance to be set to
        if (!controls.focusFixed) b.set(CaptureRequest.LENS_FOCUS_DISTANCE, p.focusDiopters.toFloat().coerceIn(0f, info.maxDiopters))
        if (info.hasOisOff) b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF)
        if (info.hasStabilizationOff) b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
        // as the app's own camera has it: the lens's geometry, which the intrinsics describe
        if (info.hasDistortionOff) b.set(CaptureRequest.DISTORTION_CORRECTION_MODE, CameraMetadata.DISTORTION_CORRECTION_MODE_OFF)
        // the whole active array: zoom 1.0
        if (zoomRatio) b.set(CaptureRequest.CONTROL_ZOOM_RATIO, 1.0f)
        else b.set(CaptureRequest.SCALER_CROP_REGION, Rect(0, 0, active.width(), active.height()))
        b.set(CaptureRequest.FLASH_MODE, CameraMetadata.FLASH_MODE_OFF)
        val balance = wb
        if (balance != null) {
            b.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_OFF)
            b.set(CaptureRequest.COLOR_CORRECTION_MODE, CameraMetadata.COLOR_CORRECTION_MODE_TRANSFORM_MATRIX)
            b.set(CaptureRequest.COLOR_CORRECTION_GAINS, balance.first)
            b.set(CaptureRequest.COLOR_CORRECTION_TRANSFORM, balance.second)
        } else {
            b.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO)
            b.set(CaptureRequest.CONTROL_AWB_LOCK, awbLocked)
        }
    }

    /** (Re)starts the repeating request: the preview, and the encoder while filming. On the camera thread. */
    private fun repeat(s: CameraCaptureSession) {
        val d = device ?: return
        val p = preview ?: return
        try {
            val b = d.createCaptureRequest(CameraDevice.TEMPLATE_RECORD)
            b.addTarget(p)
            val enc = encoderSurface
            if (filming && enc != null) {
                b.addTarget(enc)
                b.setTag(FILM)
            }
            configure(b)
            s.setRepeatingRequest(b.build(), results, handler)
        } catch (e: CameraAccessException) {
            if (filming) failure = failure ?: "the camera stopped: ${e.message}"
            fail("the camera stopped: ${e.message}")
        } catch (e: IllegalStateException) {
            if (filming) failure = failure ?: "the camera session is gone"
            fail("the camera session is gone")
        }
    }

    private val results = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(s: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
            latest = result
            if (request.tag !== FILM) return
            val ts = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: return
            val lens = if (logical) result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID) else null
            if (lens != null && lens !in physical) physical += lens
            sidecars.result(
                SweepFrame(
                    tsNs = ts,
                    frameNumber = result.frameNumber,
                    exposureNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME),
                    iso = result.get(CaptureResult.SENSOR_SENSITIVITY),
                    skewNs = result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW),
                    durationNs = result.get(CaptureResult.SENSOR_FRAME_DURATION),
                    focusDiopters = controls.focus(result.get(CaptureResult.LENS_FOCUS_DISTANCE)),
                    physicalId = lens,
                )
            )
        }
    }

    // ── the encoder ─────────────────────────────────────────────────────────

    private class Encoder(
        val info: MediaCodecInfo, val mime: String, val sizes: List<Pair<Int, Int>>, val video: MediaCodecInfo.VideoCapabilities,
    ) {
        /** The rate control modes; a video encoder has them, and one that does not say is taken as having none. */
        val modes: MediaCodecInfo.EncoderCapabilities? = info.getCapabilitiesForType(mime).encoderCapabilities

        fun has(mode: Int) = modes?.isBitrateModeSupported(mode) == true
        val cq get() = has(MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CQ)
    }

    /**
     * The encoder and the sizes to film at, for [fps]: HEVC where an encoder
     * takes a size of the sensor's aspect at that rate, else H.264; hardware
     * encoders first. Null when none does.
     */
    private fun encoder(fps: Int): Encoder? {
        val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: return null
        val offered = map.getOutputSizes(MediaCodec::class.java)?.map { it.width to it.height } ?: return null
        val frameNs = 1e9 / fps
        val streams = { w: Int, h: Int -> map.getOutputMinFrameDuration(MediaCodec::class.java, Size(w, h)) <= frameNs * 1.02 }
        val all = MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos.filter { it.isEncoder }
        for (mime in listOf(MediaFormat.MIMETYPE_VIDEO_HEVC, MediaFormat.MIMETYPE_VIDEO_AVC)) {
            val candidates = all.filter { ci -> ci.supportedTypes.any { it.equals(mime, ignoreCase = true) } }
                .sortedBy { if (it.isHardwareAccelerated) 0 else 1 }
            for (ci in candidates) {
                val video = try {
                    ci.getCapabilitiesForType(mime).videoCapabilities
                } catch (e: IllegalArgumentException) {
                    continue
                } ?: continue
                val sizes = SweepVideo.sizes(
                    active.width(), active.height(), offered, streams,
                    encodes = { w, h -> video.areSizeAndRateSupported(w, h, fps.toDouble()) },
                )
                if (sizes.isNotEmpty()) return Encoder(ci, mime, sizes, video)
            }
        }
        return null
    }

    /** The encoder this phone would film at [fps] has a constant-quality mode. */
    fun cqAvailable(fps: Int): Boolean = try {
        encoder(fps)?.cq == true
    } catch (e: Exception) {
        false
    }

    /** The size and codec a sweep at [fps] would be filmed at, for the screen; null when none. */
    fun planned(fps: Int): Pair<String, Pair<Int, Int>>? = try {
        encoder(fps)?.let { it.mime to it.sizes.first() }
    } catch (e: Exception) {
        null
    }

    private val codecCallback = object : MediaCodec.Callback() {
        override fun onInputBufferAvailable(c: MediaCodec, index: Int) {}

        override fun onOutputFormatChanged(c: MediaCodec, format: MediaFormat) {
            if (c === codec) outFormat = format
        }

        override fun onOutputBufferAvailable(c: MediaCodec, index: Int, info: MediaCodec.BufferInfo) {
            if (c !== codec) return
            try {
                val config = info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0
                if (muxing && !config && info.size > 0) {
                    val key = info.flags and MediaCodec.BUFFER_FLAG_KEY_FRAME != 0
                    when (cutter.place(info.presentationTimeUs, key)) {
                        ChunkCutter.Place.DROP -> Unit
                        ChunkCutter.Place.NEW -> {
                            closeChunk()
                            openChunk(cutter.chunk)
                            sample(c, index, info)
                        }
                        ChunkCutter.Place.SAME -> sample(c, index, info)
                    }
                }
                c.releaseOutputBuffer(index, false)
                if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) {
                    endFilm()
                    ended.countDown()
                }
                writeSidecars(flush = false)
            } catch (e: Exception) {
                broke("the film could not be written: ${e.message ?: e.javaClass.simpleName}")
            }
        }

        override fun onError(c: MediaCodec, e: MediaCodec.CodecException) {
            if (c === codec) broke("the encoder failed: ${e.diagnosticInfo}")
        }
    }

    private fun sample(c: MediaCodec, index: Int, info: MediaCodec.BufferInfo) {
        val m = muxer ?: return
        val buf = c.getOutputBuffer(index) ?: return
        // the end of the stream is the encoder's to say, not the chunk's
        val one = MediaCodec.BufferInfo().apply { set(info.offset, info.size, info.presentationTimeUs, info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM.inv()) }
        m.writeSampleData(track, buf, one)
        sidecars.frame(cutter.chunk, info.presentationTimeUs)
        frames++
        firstFrame.countDown()
    }

    private fun openChunk(n: Int) {
        val dir = sweepDir!!
        val format = outFormat ?: throw IllegalStateException("the encoder gave no format before its first frame")
        val f = File(dir, SweepFiles.partName(SweepFiles.name(VIDEO, n, "mp4")))
        val m = MediaMuxer(f.path, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
        // the sensor's own rows and columns, as the stills: the sidecar's rows are the sensor's
        m.setOrientationHint(0)
        track = m.addTrack(format)
        m.start()
        muxer = m
        part = f
    }

    /** The chunk under way gets its final name. On the codec thread. */
    private fun closeChunk() {
        val m = muxer ?: return
        val f = part!!
        val n = cutter.chunk
        muxer = null
        part = null
        try {
            m.stop()
        } catch (e: Exception) {
            // a chunk the muxer cannot finish is no chunk
            f.delete()
            throw e
        } finally {
            m.release()
        }
        val done = SweepFiles.publish(f, SweepFiles.name(VIDEO, n, "mp4"))
        chunks++
        sidecars.closed(n)
        onClosed(done)
    }

    private fun writeSidecars(flush: Boolean) {
        val dir = sweepDir ?: return
        val v = spec ?: return
        for ((n, list) in sidecars.ready(flush)) {
            val name = SweepFiles.name(VIDEO, n, "json")
            onClosed(SweepFiles.writeAtomically(dir, name, SweepFiles.sidecarJson(n, SweepFiles.name(VIDEO, n, "mp4"), v.codec, v.size, list)))
        }
    }

    /** The film is over: the last chunk closed, every sidecar written. On the codec thread. */
    private fun endFilm() {
        if (!muxing) return
        muxing = false
        closeChunk()
        writeSidecars(flush = true)
    }

    /**
     * The encoder or the muxer failed: the film ends here. What the chunk
     * under way holds is kept when the muxer can still close it. On the codec
     * thread.
     */
    private fun broke(why: String) {
        failure = failure ?: why
        if (muxing) {
            muxing = false
            try {
                closeChunk()
            } catch (e: Exception) {
                part?.delete()
                muxer = null
                part = null
            }
            try {
                writeSidecars(flush = true)
            } catch (e: Exception) {
                // the sidecar of a chunk that is not there says nothing
            }
        }
        firstFrame.countDown()
        ended.countDown()
    }

    /** Runs [block] on [h]'s thread and waits for it. */
    private fun <T> on(h: Handler, block: () -> T): T {
        var out: Result<T>? = null
        val done = CountDownLatch(1)
        if (!h.post {
                out = runCatching(block)
                done.countDown()
            }) throw SweepException("the camera is closed")
        if (!done.await(WAIT_MS, TimeUnit.MILLISECONDS)) throw SweepException("the camera's thread does not answer")
        return out!!.getOrThrow()
    }

    // ── SweepCamera ─────────────────────────────────────────────────────────

    override fun prepare(s: SweepSettings): SweepVideoSpec {
        controls.refusal()?.let { throw SweepException(it) }
        failure = null
        val enc = encoder(s.fps) ?: throw SweepException("no encoder on this phone takes a video of the sensor's aspect at ${s.fps} fps")
        var why = "the camera refused every video size"
        for (size in enc.sizes) {
            val made = try {
                start(enc, size, s)
            } catch (e: Exception) {
                why = "the encoder cannot be set up for ${size.first}x${size.second}: ${e.message}"
                continue
            }
            // the session: the encoder's surface next to the preview, the film not yet fed
            val configured = CountDownLatch(1)
            var ok = false
            try {
                on(handler) {
                    profile = s
                    val d = device ?: throw SweepException(problem ?: "the camera is not open")
                    val p = preview ?: throw SweepException("no preview")
                    val e = OutputConfiguration(made.second)
                    // the encoder's frames carry the sensor timestamp, as the capture results do
                    if (Build.VERSION.SDK_INT >= 33) e.setTimestampBase(OutputConfiguration.TIMESTAMP_BASE_SENSOR)
                    session(d, listOf(e, OutputConfiguration(p)), onReady = { session ->
                        this.session = session
                        repeat(session)
                        ok = true
                        configured.countDown()
                    }, onFailed = { configured.countDown() })
                }
            } catch (e: Exception) {
                release()
                throw e
            }
            configured.await(WAIT_MS, TimeUnit.MILLISECONDS)
            if (ok) return made.first
            why = "the camera refused a ${size.first}x${size.second} video next to the preview"
            release()
            on(handler) { previewSession() }
        }
        throw SweepException(why)
    }

    /** Configures and starts the encoder for [size]: what the film will be, and the surface it takes its frames from. */
    private fun start(enc: Encoder, size: Pair<Int, Int>, s: SweepSettings): Pair<SweepVideoSpec, Surface> {
        val bitrate = enc.video.bitrateRange.clamp(s.bitrate)
        val f = MediaFormat.createVideoFormat(enc.mime, size.first, size.second)
        f.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
        f.setInteger(MediaFormat.KEY_FRAME_RATE, s.fps)
        f.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, KEY_FRAME_INTERVAL_S)
        // no B-frames: the MP4's order is the order the frames were exposed in
        f.setInteger(MediaFormat.KEY_MAX_B_FRAMES, 0)
        f.setInteger(MediaFormat.KEY_BIT_RATE, bitrate)
        var quality: Int? = null
        val mode = when {
            s.bitrateMode == SweepSettings.MODE_CQ && enc.cq -> {
                f.setInteger(MediaFormat.KEY_BITRATE_MODE, MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CQ)
                // the best the encoder offers: the frame is dark but for the line, and the line is the point
                quality = enc.modes!!.qualityRange.upper
                f.setInteger(MediaFormat.KEY_QUALITY, quality)
                "cq"
            }
            enc.has(MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_VBR) -> {
                f.setInteger(MediaFormat.KEY_BITRATE_MODE, MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_VBR)
                "vbr"
            }
            enc.has(MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CBR) -> {
                f.setInteger(MediaFormat.KEY_BITRATE_MODE, MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CBR)
                "cbr"
            }
            else -> "encoder_default"
        }
        val spec = SweepVideoSpec(
            cameraId = cameraId,
            timestampSource = SweepFiles.timestampSource(realtime),
            activeArray = active.width() to active.height(),
            size = size,
            fps = s.fps,
            codec = enc.mime,
            encoder = enc.info.name,
            bitrate = bitrate,
            bitrateMode = mode,
            quality = quality,
            keyFrameIntervalS = KEY_FRAME_INTERVAL_S,
            chunkS = s.chunkS,
            sensorOrientation = sensorOrientation,
            exposureNs = controls.clampExposure(s.exposureNs),
            iso = controls.clampIso(s.iso),
            focusDiopters = if (controls.focusFixed) 0.0 else s.focusDiopters.coerceIn(0.0, info.maxDiopters.toDouble()),
            // on unless the camera can switch it off, where the camera has it at all
            ois = !info.hasOisOff && oisModes.any { it == CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON },
        )
        return on(codecHandler) {
            val c = MediaCodec.createByCodecName(enc.info.name)
            try {
                c.setCallback(codecCallback, codecHandler)
                c.configure(f, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
                val surface = c.createInputSurface()
                c.start()
                codec = c
                encoderSurface = surface
                this.spec = spec
                outFormat = null
                spec to surface
            } catch (e: Exception) {
                c.release()
                throw e
            }
        }
    }

    override fun record(dir: File, closed: (File) -> Unit) {
        val latch = CountDownLatch(1)
        on(codecHandler) {
            if (codec == null) throw SweepException("the encoder is not set up")
            sweepDir = dir
            onClosed = closed
            cutter = ChunkCutter((profile.chunkS * 1e6).toLong())
            sidecars = SweepSidecars()
            physical.clear()
            frames = 0
            chunks = 0
            firstFrame = latch
            ended = CountDownLatch(1)
            muxing = true
        }
        on(handler) {
            val s = session ?: throw SweepException(problem ?: "the camera is not open")
            // the white balance as it stands, frozen for the film
            val r = latest
            val gains = r?.get(CaptureResult.COLOR_CORRECTION_GAINS)
            val transform = r?.get(CaptureResult.COLOR_CORRECTION_TRANSFORM)
            if (manualWb && gains != null && transform != null) wb = gains to transform else awbLocked = true
            filming = true
            repeat(s)
        }
        if (!latch.await(FIRST_FRAME_MS, TimeUnit.MILLISECONDS)) {
            throw SweepException("no frame reached the encoder within ${FIRST_FRAME_MS / 1000} s")
        }
        failure?.let { throw SweepException(it) }
    }

    override fun finish() {
        // no more frames for the film; the preview goes on
        try {
            on(handler) {
                filming = false
                wb = null
                awbLocked = false
                session?.let { repeat(it) }
            }
        } catch (e: SweepException) {
            // the camera is gone: the film ends all the same
        }
        // the encoder finishes what it has; after the camera was lost too, the frames before are good
        val c = codec
        if (c != null) {
            try {
                c.signalEndOfInputStream()
                ended.await(WAIT_MS, TimeUnit.MILLISECONDS)
            } catch (e: IllegalStateException) {
                // the encoder is in an error state: what it gave is closed below
            }
        }
        // an end that never came: the chunk under way is closed as it is
        on(codecHandler) {
            try {
                endFilm()
            } catch (e: Exception) {
                broke("the last chunk could not be closed: ${e.message}")
            }
        }
        // a session without the encoder's surface before the encoder goes
        try {
            on(handler) { previewSession() }
        } catch (e: SweepException) {
        }
        release()
        failure?.let { throw SweepException(it) }
    }

    /** The encoder goes. */
    private fun release() {
        try {
            on(codecHandler) {
                val c = codec
                codec = null
                try {
                    c?.stop()
                } catch (e: Exception) {
                }
                c?.release()
                encoderSurface?.release()
                encoderSurface = null
            }
        } catch (e: SweepException) {
        }
    }

    /** Closes the camera and the encoder; nothing runs on their threads after this. */
    fun close() {
        handler.post {
            state = "closed"
            filming = false
            try {
                session?.close()
                device?.close()
            } catch (e: Exception) {
            }
            session = null
            device = null
            preview?.release()
            preview = null
            thread.quitSafely()
        }
        codecHandler.post {
            muxing = false
            try {
                muxer?.release()
            } catch (e: Exception) {
            }
            muxer = null
            val c = codec
            codec = null
            try {
                c?.stop()
            } catch (e: Exception) {
            }
            c?.release()
            encoderSurface?.release()
            encoderSurface = null
            codecThread.quitSafely()
        }
    }

    private companion object {
        const val PREVIEW_WIDTH = 640
        const val KEY_FRAME_INTERVAL_S = 1
        const val VIDEO = "video"
        const val WAIT_MS = 10_000L
        const val FIRST_FRAME_MS = 5_000L
        /** The tag of the requests whose frames go into the film. */
        val FILM = Any()
    }
}

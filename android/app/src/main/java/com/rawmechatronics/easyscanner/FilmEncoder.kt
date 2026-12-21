package com.rawmechatronics.easyscanner

import android.graphics.Rect
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureResult
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat
import android.media.MediaMuxer
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.util.Size
import android.view.Surface
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/** Why a film cannot go on, in words for the screen and for `run.json`. */
class FilmException(message: String, cause: Throwable? = null) : Exception(message, cause)

/**
 * A frame's sidecar record from its capture result: every value the
 * result's, null where it reported nothing; null without a
 * `SENSOR_TIMESTAMP`. [logical]: the camera is a logical one of several
 * lenses, whose results name the lens. [focus] turns the lens distance into
 * what the film reports (a fixed lens: 0). The hosted recording's and the
 * device capture's films both record their frames so.
 */
fun filmFrame(result: CaptureResult, logical: Boolean, focus: (Float?) -> Float?): FilmFrame? {
    val ts = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: return null
    return FilmFrame(
        tsNs = ts,
        frameNumber = result.frameNumber,
        exposureNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME),
        iso = result.get(CaptureResult.SENSOR_SENSITIVITY),
        skewNs = result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW),
        durationNs = result.get(CaptureResult.SENSOR_FRAME_DURATION),
        focusDiopters = focus(result.get(CaptureResult.LENS_FOCUS_DISTANCE)),
        physicalId = if (logical) result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID) else null,
        focalLengthMm = result.get(CaptureResult.LENS_FOCAL_LENGTH),
        lensState = FilmFiles.lensState(result.get(CaptureResult.LENS_STATE)),
        intrinsic = result.get(CaptureResult.LENS_INTRINSIC_CALIBRATION)?.toList(),
    )
}

/**
 * The camera's geometry as the phone reports it, for a camera block: the
 * characteristics', and where they lack a value, [r]'s, a capture result of
 * the session the film is part of; that result also gives the crop and the
 * modes in force. Without a result what only a result gives is null.
 */
fun cameraGeometry(chars: CameraCharacteristics, r: CaptureResult?): CameraGeometry {
    fun floats(key: CameraCharacteristics.Key<FloatArray>, res: CaptureResult.Key<FloatArray>) =
        (chars.get(key) ?: r?.get(res))?.toList()
    fun rect(v: Rect?) = v?.let { listOf(it.left, it.top, it.right, it.bottom) }
    val pixels = chars.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
    val physical = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
    return CameraGeometry(
        calibration = floats(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION, CaptureResult.LENS_INTRINSIC_CALIBRATION),
        distortion = floats(CameraCharacteristics.LENS_DISTORTION, CaptureResult.LENS_DISTORTION),
        poseRotation = floats(CameraCharacteristics.LENS_POSE_ROTATION, CaptureResult.LENS_POSE_ROTATION),
        poseTranslation = floats(CameraCharacteristics.LENS_POSE_TRANSLATION, CaptureResult.LENS_POSE_TRANSLATION),
        poseReference = when (chars.get(CameraCharacteristics.LENS_POSE_REFERENCE)) {
            CameraMetadata.LENS_POSE_REFERENCE_PRIMARY_CAMERA -> "primary_camera"
            CameraMetadata.LENS_POSE_REFERENCE_GYROSCOPE -> "gyroscope"
            // LENS_POSE_REFERENCE_UNDEFINED, Android 11
            2 -> "undefined"
            // LENS_POSE_REFERENCE_AUTOMOTIVE, Android 14
            3 -> "automotive"
            else -> null
        },
        pixelArray = pixels?.let { it.width to it.height },
        preCorrectionActiveArray = rect(chars.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE)),
        activeArrayRect = rect(chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)),
        physicalSizeMm = physical?.let { it.width to it.height },
        cropRegion = rect(r?.get(CaptureResult.SCALER_CROP_REGION)),
        distortionCorrection = FilmFiles.modeInForce(
            chars.get(CameraCharacteristics.DISTORTION_CORRECTION_AVAILABLE_MODES),
            r?.get(CaptureResult.DISTORTION_CORRECTION_MODE), FilmFiles.DISTORTION_CORRECTION_MODES,
        ),
        videoStabilization = FilmFiles.modeInForce(
            chars.get(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES),
            r?.get(CaptureResult.CONTROL_VIDEO_STABILIZATION_MODE), FilmFiles.VIDEO_STABILIZATION_MODES,
        ),
    )
}

/**
 * A recording's film, from the camera's frames to MP4 chunks and their
 * sidecars (`docs/HOSTED.md`, "Film format"): a `MediaCodec` encoder whose
 * input surface the camera feeds, its output cut into self-contained chunks
 * by `MediaMuxer` ([ChunkCutter]), each chunk with the capture results of its
 * frames ([FilmSidecars]). Used by the hosted mode's recording
 * ([HostedCamera2]) and by a device capture ([DeviceCapture]).
 *
 * One encoder per film. The film may [pause] and [resume]: the chunk under
 * way is closed, and the next begins with a key frame asked for at the
 * resume; the chunks are numbered through the whole film. The encoder keeps
 * each frame's sensor timestamp as its presentation time, so the camera's
 * output for it must be on the sensor's time base
 * (`OutputConfiguration.TIMESTAMP_BASE_SENSOR` from Android 13). A device
 * capture on Android 12 films on the monotonic clock instead, and gives
 * [begin] the offset that joins the two (`docs/CAPTURE.md`, "Android 12").
 *
 * The camera's thread hands each frame's capture result to [result];
 * everything else runs on the encoder's own thread, and [start], [begin],
 * [resume], [pause], [end] and [release] wait for it.
 *
 * A live stream ([stream], `docs/STREAM.md`) uses the encoder without
 * chunks: each output goes to the stream's sink as it comes, Annex B with its
 * key flag, and so does the codec configuration; the encoder is set up for
 * it ([Live]) with the parameter sets in front of every key frame, realtime
 * priority and, where the codec has it, low latency, and gives a sync frame
 * when asked ([requestSyncFrame]).
 */
class FilmEncoder {
    /** An encoder and the sizes it can film at for a camera. */
    class Choice(val info: MediaCodecInfo, val mime: String, val sizes: List<Pair<Int, Int>>, val video: MediaCodecInfo.VideoCapabilities) {
        /** The rate control modes; a video encoder has them, and one that does not say is taken as having none. */
        val modes: MediaCodecInfo.EncoderCapabilities? = info.getCapabilitiesForType(mime).encoderCapabilities

        fun has(mode: Int) = modes?.isBitrateModeSupported(mode) == true
        val cq get() = has(MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CQ)
    }

    /** What [start] set the encoder up as, and the surface it takes its frames from. */
    class Setup(
        val surface: Surface, val size: Pair<Int, Int>, val codec: String, val encoder: String,
        val bitrate: Int, val bitrateMode: String, val quality: Int?,
        /** `KEY_PREPEND_HEADER_TO_SYNC_FRAMES` was given (a stream). */
        val prependHeader: Boolean = false,
        /** `KEY_LOW_LATENCY` was given (a stream, on a codec that has the feature), or the vendor's own low-latency mode was taken. */
        val lowLatency: Boolean = false,
    )

    /**
     * What a stream asks of the encoder beyond a recording: its key frame
     * interval, low latency where the codec has it, and for experiments
     * [extra] keys set last (null takes a key away).
     */
    class Live(val keyFrameS: Int, val lowLatency: Boolean, val extra: Map<String, Int?> = emptyMap())

    private val thread = HandlerThread("sweep-codec").apply { start() }
    private val handler = Handler(thread.looper)

    @Volatile private var codec: MediaCodec? = null
    @Volatile private var setup: Setup? = null
    @Volatile private var outFormat: MediaFormat? = null
    private var cutter = ChunkCutter(5_000_000L)
    @Volatile private var sidecars = FilmSidecars()
    private val physical = CopyOnWriteArrayList<String>()
    private var muxer: MediaMuxer? = null
    private var track = -1
    private var part: File? = null
    /**
     * The number of the chunk [part] holds. Not [ChunkCutter.chunk]: when a
     * key frame starts a new chunk the cutter has already moved on to the new
     * number while the old chunk is still being closed — closing under the
     * cutter's number published every chunk one number late, lost each film
     * stretch's first number, overwrote a finished file at every pause and
     * stalled the sidecars for good (seen on the first rig scan, 2026-11-19).
     */
    private var partN = 0
    private var dir: File? = null
    private var onClosed: (File) -> Unit = {}
    /** A film is under way: between [begin] and the end. */
    @Volatile private var muxing = false
    @Volatile private var firstFrame = CountDownLatch(1)
    @Volatile private var ended = CountDownLatch(1)
    /** A stream's sink: every output goes to it, in place of the chunks. */
    @Volatile private var live: StreamVideoSink? = null

    /** Why the film broke off: the encoder or the muxer failed. */
    @Volatile var failure: String? = null
        private set
    @Volatile var frames = 0
        private set
    @Volatile var chunks = 0
        private set
    /** The physical lenses the film's frames came from, as first seen. */
    val physicalIds: List<String> get() = physical.toList()
    /** Frames listed in a sidecar without a capture result. */
    val unmatched get() = sidecars.unmatched
    /** The surface the camera feeds, while the encoder is set up. */
    val surface: Surface? get() = setup?.surface
    /** The format the encoder said it writes, once it has said it (before its first frame). */
    val outputFormat: MediaFormat? get() = outFormat

    /**
     * Configures and starts the encoder for [size] from [choice]: what the
     * film will be, and its surface. [live]: for a stream rather than a
     * recording.
     */
    fun start(choice: Choice, size: Pair<Int, Int>, fps: Int, bitrate: Int, bitrateMode: String, live: Live? = null): Setup {
        val rate = choice.video.bitrateRange.clamp(bitrate)
        val f = MediaFormat.createVideoFormat(choice.mime, size.first, size.second)
        f.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
        f.setInteger(MediaFormat.KEY_FRAME_RATE, fps)
        f.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, live?.keyFrameS ?: KEY_FRAME_INTERVAL_S)
        var lowLatency = false
        if (live != null) {
            // a host that joins, or loses frames, decodes from the next key frame without waiting for a CODEC_CONFIG
            f.setInteger(MediaFormat.KEY_PREPEND_HEADER_TO_SYNC_FRAMES, 1)
            // realtime: the codec keeps up with the frames rather than saving power
            f.setInteger(MediaFormat.KEY_PRIORITY, 0)
            // clocked for four times the frame rate, each frame is encoded sooner: on the A23 (c2.qti.hevc) 25 ms less at 1440x1080, 10 ms at 960x720
            f.setInteger(MediaFormat.KEY_OPERATING_RATE, 4 * fps)
            if (live.lowLatency && Build.VERSION.SDK_INT >= 30 &&
                choice.info.getCapabilitiesForType(choice.mime).isFeatureSupported(MediaCodecInfo.CodecCapabilities.FEATURE_LowLatency)
            ) {
                f.setInteger(MediaFormat.KEY_LOW_LATENCY, 1)
                lowLatency = true
            }
            // Qualcomm's own low-latency mode, which its encoders take without FEATURE_LowLatency:
            // on the A23 (c2.qti.hevc, c2.qti.avc) each frame 6–8 ms sooner at 960x720 and 1440x1080 (docs/LATENCY.md)
            if (live.lowLatency && choice.info.name.startsWith("c2.qti.")) f.setInteger(QTI_LOW_LATENCY, 1)
        }
        // no B-frames: the MP4's order is the order the frames were exposed in
        f.setInteger(MediaFormat.KEY_MAX_B_FRAMES, 0)
        f.setInteger(MediaFormat.KEY_BIT_RATE, rate)
        var quality: Int? = null
        val mode = when {
            bitrateMode == FilmFiles.MODE_CQ && choice.cq -> {
                f.setInteger(MediaFormat.KEY_BITRATE_MODE, MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CQ)
                // the best the encoder offers: the frame is dark but for the line, and the line is the point
                quality = choice.modes!!.qualityRange.upper
                f.setInteger(MediaFormat.KEY_QUALITY, quality)
                "cq"
            }
            choice.has(MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_VBR) -> {
                f.setInteger(MediaFormat.KEY_BITRATE_MODE, MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_VBR)
                "vbr"
            }
            choice.has(MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CBR) -> {
                f.setInteger(MediaFormat.KEY_BITRATE_MODE, MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CBR)
                "cbr"
            }
            else -> "encoder_default"
        }
        live?.extra?.forEach { (k, v) -> if (v == null) f.removeKey(k) else f.setInteger(k, v) }
        release()
        return on {
            val c = MediaCodec.createByCodecName(choice.info.name)
            try {
                c.setCallback(callback, handler)
                c.configure(f, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
                if (live != null) {
                    // what was asked, what the codec took, and the vendor's own keys it offers
                    Log.i(TAG, "stream encoder ${choice.info.name}: asked $f; input ${c.inputFormat}; output ${c.outputFormat}")
                    if (Build.VERSION.SDK_INT >= 31) Log.i(TAG, "vendor parameters of ${choice.info.name}: ${c.supportedVendorParameters}")
                    // the vendor's low-latency mode counts where the codec says it took it (c2.qti lists it in its input format)
                    val took = { m: MediaFormat -> m.containsKey(QTI_LOW_LATENCY) && m.getInteger(QTI_LOW_LATENCY) == 1 }
                    if (f.containsKey(QTI_LOW_LATENCY) && runCatching { took(c.inputFormat) || took(c.outputFormat) }.getOrDefault(false)) lowLatency = true
                }
                val surface = c.createInputSurface()
                c.start()
                codec = c
                outFormat = null
                failure = null
                Setup(surface, size, choice.mime, choice.info.name, rate, mode, quality, prependHeader = live != null, lowLatency = lowLatency).also { setup = it }
            } catch (e: Exception) {
                c.release()
                throw e
            }
        }
    }

    /**
     * A film into [dir] begins, paused: nothing is filmed until [resume].
     * [closed] hears every file that got its final name. [ptsOffsetNs] and
     * [matchUs]: how the presentation times are joined to the capture results
     * ([FilmSidecars]); the defaults are the sensor's own time base.
     */
    fun begin(dir: File, chunkS: Double, closed: (File) -> Unit, ptsOffsetNs: Long = 0L, matchUs: Long = 1L) = on {
        if (codec == null) throw FilmException("the encoder is not set up")
        this.dir = dir
        onClosed = closed
        cutter = ChunkCutter((chunkS * 1e6).toLong()).apply { pause() }
        sidecars = FilmSidecars(ptsOffsetNs = ptsOffsetNs, matchUs = matchUs)
        physical.clear()
        frames = 0
        chunks = 0
        ended = CountDownLatch(1)
        muxing = true
    }

    /**
     * The film goes on with the frames exposed from [fromUs] on (sensor time,
     * microseconds), in a new chunk that begins with a key frame asked for
     * now. Returns what is counted down when its first frame is in the film.
     */
    fun resume(fromUs: Long): CountDownLatch = on {
        val latch = CountDownLatch(1)
        firstFrame = latch
        cutter.resume(fromUs)
        try {
            codec?.setParameters(Bundle().apply { putInt(MediaCodec.PARAMETER_KEY_REQUEST_SYNC_FRAME, 0) })
        } catch (e: IllegalStateException) {
            // the encoder failed: what it has said so is in [failure]
        }
        if (failure != null) latch.countDown()
        latch
    }

    /**
     * A stream begins: from now on each output goes to [sink] as it comes
     * (Annex B, with its key flag), and so does the codec configuration, in
     * place of the chunks.
     */
    fun stream(sink: StreamVideoSink) = on {
        if (codec == null) throw FilmException("the encoder is not set up")
        muxing = false
        live = sink
    }

    /** The stream is over: the outputs go nowhere. */
    fun unstream() = on { live = null }

    /**
     * Asks the encoder for a sync frame next. Returns at once and may be
     * called from any thread: a stream asks from the encoder's own when its
     * queue dropped frames.
     */
    fun requestSyncFrame() {
        try {
            codec?.setParameters(Bundle().apply { putInt(MediaCodec.PARAMETER_KEY_REQUEST_SYNC_FRAME, 0) })
        } catch (e: IllegalStateException) {
            // the encoder failed or went: what it has said so is in [failure]
        }
    }

    /** The film stops: the chunk under way gets its final name, and frames still in the encoder are not filmed. */
    fun pause() = on {
        cutter.pause()
        try {
            closeChunk()
            writeSidecars(flush = false)
        } catch (e: Exception) {
            broke("the chunk could not be closed: ${e.message ?: e.javaClass.simpleName}")
        }
    }

    /** A frame's capture result, from the camera's thread. */
    fun result(f: FilmFrame) {
        f.physicalId?.let { if (it !in physical) physical += it }
        val s = sidecars
        s.result(f)
        // a complete chunk may have waited for just this one
        if (s.waiting()) handler.post { if (sidecars === s) writeSidecarsSafely() }
    }

    /** The film is over: the encoder finishes what it holds, the last chunk and every sidecar get their final names. */
    fun end() {
        val c = codec
        if (c != null && muxing) {
            try {
                c.signalEndOfInputStream()
                ended.await(WAIT_MS, TimeUnit.MILLISECONDS)
            } catch (e: IllegalStateException) {
                // the encoder is in an error state: what it gave is closed below
            }
        }
        // an end that never came: the chunk under way is closed as it is
        on {
            try {
                endFilm()
            } catch (e: Exception) {
                broke("the last chunk could not be closed: ${e.message ?: e.javaClass.simpleName}")
            }
        }
    }

    /** The encoder and its surface go; a film still under way is not closed (see [end]). */
    fun release() {
        try {
            on {
                live = null
                val c = codec
                codec = null
                try {
                    c?.stop()
                } catch (e: Exception) {
                }
                c?.release()
                setup?.surface?.release()
                setup = null
            }
        } catch (e: FilmException) {
        }
    }

    /** Releases everything; nothing runs on the encoder's thread after this. */
    fun quit() {
        handler.post {
            muxing = false
            live = null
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
            setup?.surface?.release()
            setup = null
            thread.quitSafely()
        }
    }

    // ── on the encoder's thread ─────────────────────────────────────────────

    private val callback = object : MediaCodec.Callback() {
        override fun onInputBufferAvailable(c: MediaCodec, index: Int) {}

        override fun onOutputFormatChanged(c: MediaCodec, format: MediaFormat) {
            if (c !== codec) return
            outFormat = format
            val s = live ?: return
            try {
                csd(format)?.let { s.codecConfig(it) }
            } catch (e: Exception) {
                broke("the codec configuration could not be sent: ${e.message ?: e.javaClass.simpleName}")
            }
        }

        override fun onOutputBufferAvailable(c: MediaCodec, index: Int, info: MediaCodec.BufferInfo) {
            if (c !== codec) return
            val s = live
            if (s != null) {
                streamed(s, c, index, info)
                return
            }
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

    /** A stream's output: to [s] as it is, and the buffer back to the encoder at once. */
    private fun streamed(s: StreamVideoSink, c: MediaCodec, index: Int, info: MediaCodec.BufferInfo) {
        try {
            val buf = if (info.size > 0) c.getOutputBuffer(index) else null
            if (buf != null) {
                buf.limit(info.offset + info.size)
                buf.position(info.offset)
                if (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) {
                    s.codecConfig(ByteArray(info.size).also { buf.get(it) })
                } else {
                    s.output(info.presentationTimeUs, info.flags and MediaCodec.BUFFER_FLAG_KEY_FRAME != 0, buf)
                }
            }
        } catch (e: Exception) {
            broke("the stream's frame could not be sent: ${e.message ?: e.javaClass.simpleName}")
        } finally {
            try {
                c.releaseOutputBuffer(index, false)
            } catch (e: IllegalStateException) {
                // the encoder failed or went
            }
        }
    }

    /** The codec configuration of [format], Annex B as the encoder gives it: `csd-0`, then `csd-1` (AVC's PPS) where there is one. */
    private fun csd(format: MediaFormat): ByteArray? {
        val out = ByteArrayOutputStream()
        for (key in listOf("csd-0", "csd-1", "csd-2")) {
            if (!format.containsKey(key)) continue
            val b = format.getByteBuffer(key)?.duplicate() ?: continue
            val bytes = ByteArray(b.remaining())
            b.get(bytes)
            out.write(bytes)
        }
        return out.toByteArray().takeIf { it.isNotEmpty() }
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
        val d = dir!!
        val format = outFormat ?: throw IllegalStateException("the encoder gave no format before its first frame")
        val f = File(d, FilmFiles.partName(FilmFiles.name(VIDEO, n, "mp4")))
        val m = MediaMuxer(f.path, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
        // the sensor's own rows and columns, as the stills: the sidecar's rows are the sensor's
        m.setOrientationHint(0)
        track = m.addTrack(format)
        m.start()
        muxer = m
        part = f
        partN = n
    }

    /** The chunk under way gets its final name. */
    private fun closeChunk() {
        val m = muxer ?: return
        val f = part!!
        val n = partN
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
        val done = FilmFiles.publish(f, FilmFiles.name(VIDEO, n, "mp4"))
        chunks++
        sidecars.closed(n)
        onClosed(done)
    }

    private fun writeSidecars(flush: Boolean) {
        val d = dir ?: return
        val s = setup ?: return
        for ((n, list) in sidecars.ready(flush)) {
            val name = FilmFiles.name(VIDEO, n, "json")
            onClosed(FilmFiles.writeAtomically(d, name, FilmFiles.sidecarJson(n, FilmFiles.name(VIDEO, n, "mp4"), s.codec, s.size, list)))
        }
    }

    private fun writeSidecarsSafely() {
        try {
            writeSidecars(flush = false)
        } catch (e: Exception) {
            broke("a sidecar could not be written: ${e.message ?: e.javaClass.simpleName}")
        }
    }

    /** The film is over: the last chunk closed, every sidecar written. */
    private fun endFilm() {
        if (!muxing) return
        muxing = false
        closeChunk()
        writeSidecars(flush = true)
    }

    /** The encoder or the muxer failed: the film ends here. What the chunk under way holds is kept when the muxer can still close it. */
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

    /** Runs [block] on the encoder's thread and waits for it. */
    private fun <T> on(block: () -> T): T {
        var out: Result<T>? = null
        val done = CountDownLatch(1)
        if (!handler.post {
                out = runCatching(block)
                done.countDown()
            }) throw FilmException("the encoder is closed")
        if (!done.await(WAIT_MS, TimeUnit.MILLISECONDS)) throw FilmException("the encoder's thread does not answer")
        return out!!.getOrThrow()
    }

    companion object {
        const val KEY_FRAME_INTERVAL_S = 1
        private const val TAG = "FilmEncoder"
        /** The low-latency mode of Qualcomm's Codec2 encoders (`MediaCodec.getSupportedVendorParameters`). */
        private const val QTI_LOW_LATENCY = "vendor.qti-ext-enc-low-latency.enable"
        private const val VIDEO = "video"
        private const val WAIT_MS = 10_000L

        /**
         * The encoder and the sizes to film the camera of [chars] at, for
         * [fps]: HEVC where an encoder takes a size of the sensor's aspect at
         * that rate, else H.264; hardware encoders first. Null when none does.
         * [only]: that size alone (a device capture films at the analysis
         * stream's size). [maxLongSide]: no size longer than this (a stream's
         * `max_long_side`). [mimes]: the codecs to try, in order.
         */
        fun choose(
            chars: CameraCharacteristics, fps: Int, only: Pair<Int, Int>? = null, maxLongSide: Int = FilmVideo.MAX_LONG_SIDE,
            mimes: List<String> = listOf(MediaFormat.MIMETYPE_VIDEO_HEVC, MediaFormat.MIMETYPE_VIDEO_AVC),
        ): Choice? {
            val active = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) ?: return null
            val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: return null
            val offered = map.getOutputSizes(MediaCodec::class.java)?.map { it.width to it.height }
                ?.filter { only == null || it == only } ?: return null
            val frameNs = 1e9 / fps
            val streams = { w: Int, h: Int -> map.getOutputMinFrameDuration(MediaCodec::class.java, Size(w, h)) <= frameNs * 1.02 }
            val all = MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos.filter { it.isEncoder }
            for (mime in mimes) {
                val candidates = all.filter { ci -> ci.supportedTypes.any { it.equals(mime, ignoreCase = true) } }
                    .sortedBy { if (it.isHardwareAccelerated) 0 else 1 }
                for (ci in candidates) {
                    val video = try {
                        ci.getCapabilitiesForType(mime).videoCapabilities
                    } catch (e: IllegalArgumentException) {
                        continue
                    } ?: continue
                    val sizes = FilmVideo.sizes(
                        active.width(), active.height(), offered, streams,
                        encodes = { w, h -> video.areSizeAndRateSupported(w, h, fps.toDouble()) },
                        maxLongSide = maxLongSide,
                    )
                    if (sizes.isNotEmpty()) return Choice(ci, mime, sizes, video)
                }
            }
            return null
        }
    }
}

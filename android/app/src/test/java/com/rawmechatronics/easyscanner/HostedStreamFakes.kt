package com.rawmechatronics.easyscanner

import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicInteger

/*
 * Fakes of the hosted camera's stream side for the JVM tests of the stream
 * (HostedStreamTest, StreamCrossTest): a camera and an encoder that make the
 * frames a test asks for, or a thread of their own while they are fed.
 */

/**
 * The stream side: each [frame] is one camera frame as Camera2 and the
 * encoder give it, its capture result and its encoder output (a key frame
 * with its VPS in front, as `KEY_PREPEND_HEADER_TO_SYNC_FRAMES` makes it),
 * on [videoTimebase]. A still asked for is taken with the next frame.
 */
internal class FakeStreamVideo(
    override val videoTimebase: String = HostedStreamer.SENSOR,
    private val bootMinusMono: Long = 1_234_567_890_123L,
) : HostedStreamVideo {
    private val origin = System.nanoTime()
    /** A camera clock on CLOCK_BOOTTIME: far from the monotonic one. */
    override val clock: () -> Long = { System.nanoTime() - origin + 218_000_000_000_000L }
    @Volatile override var failure: String? = null
    override val device = CaptureDevice("TestMaker", "Phone-1", 34, null, phoneNumber = 3)

    @Volatile var sink: StreamVideoSink? = null
    @Volatile var opened: StreamFilm? = null
    @Volatile var openFails: String? = null
    @Volatile var feeding = false
    val feeds = CopyOnWriteArrayList<Boolean>()
    /** Key frames asked of the encoder. */
    val keyFrames = AtomicInteger()
    @Volatile private var keyNext = true
    val closes = AtomicInteger()
    /** The calibrations the host's engine sent: name to content, `null` for a deletion. */
    val kept = ConcurrentHashMap<String, String>()
    /** The times of every frame made. */
    val made = CopyOnWriteArrayList<Long>()
    /** The IMU the frames bring samples to, two each. */
    @Volatile var imu: FakeImu? = null
    /** While fed, a thread makes a frame this often; 0: only the test's [frame]. */
    @Volatile var autoMs = 0L
    /** The next still fails with this. */
    @Volatile var stillFails: String? = null
    /** The next still's JPEG comes before its frame's output: the stream must hold it until the FRAME has gone. */
    @Volatile var jpegFirst = false
    private class Still(val onExposed: (HostedFrame) -> Unit, val onJpeg: (ByteArray, Int, Int, String) -> Unit, val onFailed: (String) -> Unit)
    private val stills = ArrayList<Still>()
    private var n = 0

    /** Stills asked for and not taken yet. */
    val stillsAsked: Int get() = synchronized(stills) { stills.size }
    @Volatile private var producer: Thread? = null

    override fun bootMinusMonoNs() = bootMinusMono

    /** What the encoder's output format says, once it has one. */
    @Volatile var color: JSONObject? = null

    override fun color() = color

    override fun open(film: StreamFilm, sink: StreamVideoSink): StreamVideoSpec {
        openFails?.let { throw HostedCameraException(it) }
        opened = film
        this.sink = sink
        val spec = FilmSpec(
            "0", "realtime", 4080 to 3060, 1920 to 1440, film.fps, "video/hevc", "fake.hevc.encoder",
            film.bitrate ?: FilmVideo.streamBitrate(1920 to 1440, film.fps), film.bitrateMode, null,
            film.keyFrameS, 0.0, 90, film.exposureNs ?: 10_000_000, film.iso ?: 100, 3.0, false,
        )
        val engine = JSONObject().put("id", "0")
            .put("guess", JSONObject().put("fx", 3125.0).put("fy", 3125.0).put("cx", 2040.0).put("cy", 1530.0).put("width", 4080.0).put("height", 3060.0))
            .put("focus_diopters", 3.0).put("timestamp_source", "realtime")
        return StreamVideoSpec(spec, prependHeaderRequested = true, lowLatency = false, engineCamera = engine)
    }

    override fun feed(on: Boolean) {
        feeds += on
        feeding = on
        if (on && autoMs > 0 && producer == null) {
            producer = Thread {
                while (feeding) {
                    frame()
                    Thread.sleep(autoMs)
                }
                producer = null
            }.apply { isDaemon = true; start() }
        }
    }

    override fun keyFrame() {
        keyFrames.incrementAndGet()
        keyNext = true
    }

    override fun still(onExposed: (HostedFrame) -> Unit, onJpeg: (ByteArray, Int, Int, String) -> Unit, onFailed: (String) -> Unit) {
        stillFails?.let {
            stillFails = null
            Thread { onFailed(it) }.start()
            return
        }
        synchronized(stills) { stills += Still(onExposed, onJpeg, onFailed) }
    }

    override fun close() {
        closes.incrementAndGet()
        feeding = false
        sink = null
    }

    override fun calibrationFiles(): JSONObject = JSONObject()
        .put("live_intrinsics.json", JSONObject().put("fx", 1001.2).put("camera_id", "0"))

    override fun keepCalibration(name: String, content: JSONObject?) {
        kept[name] = content?.toString() ?: "null"
    }

    /**
     * One frame: its result, then its output ([outputFirst]: the other way
     * round), and the stills asked for since the last. [key] null: a key frame
     * when one was asked for. [bytes]: the access unit's length. [at]: its
     * time, else now. Its time.
     */
    @Synchronized
    fun frame(key: Boolean? = null, outputFirst: Boolean = false, bytes: Int = 16, at: Long? = null): Long {
        val s = sink ?: return -1
        val i = n++
        val k = key ?: keyNext
        if (k) keyNext = false
        val ts = at ?: clock()
        made += ts
        if (i == 0) s.codecConfig(CONFIG)
        val result = FilmFrame(ts, 1000L + i, 4_000_000, 200, 16_500_000, 33_333_333, 3.0f, null, 5.4f, "stationary")
        val pts = if (videoTimebase == HostedStreamer.MONOTONIC) (ts - bootMinusMono) / 1000 else ts / 1000
        val au = ByteArray(maxOf(bytes, 16))
        val head = if (k) byteArrayOf(0, 0, 0, 1, 0x40, 1, 0x0C, 0, 0, 0, 1, 0x26, 1) else byteArrayOf(0, 0, 0, 1, 0x02, 1)
        head.copyInto(au)
        au[au.size - 1] = i.toByte()
        val taken = synchronized(stills) { stills.toList().also { stills.clear() } }
        val frame = HostedFrame(ts, 4_000_000, 200, 3.0f, null)
        fun deliver() {
            for (st in taken) {
                st.onExposed(frame)
                st.onJpeg(JPEG, 4080, 3060, "timestamp")
            }
        }
        if (outputFirst) {
            s.output(pts, k, ByteBuffer.wrap(au))
            s.result(result)
            deliver()
        } else {
            s.result(result)
            if (jpegFirst) deliver()
            s.output(pts, k, ByteBuffer.wrap(au))
            if (!jpegFirst) deliver()
        }
        imu?.let {
            it.push(1, ts, 0.01f, 0.02f, 0.03f)
            it.push(2, ts + 1, 0f, 9.8f, 0f)
        }
        return ts
    }

    companion object {
        /** VPS, SPS, PPS of HEVC, as an encoder's codec configuration begins. */
        val CONFIG = byteArrayOf(0, 0, 0, 1, 0x40, 1, 0x0C, 0, 0, 0, 1, 0x42, 1, 1, 0, 0, 0, 1, 0x44, 1, 0xC1.toByte())
        val JPEG = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 1, 2, 3, 0xFF.toByte(), 0xD9.toByte())
    }
}

/** The sensors: what is pushed is what the next drain hands on. */
internal class FakeImu : HostedImu {
    override val sensors = listOf(
        ImuSensor(1, "Fake Gyro", "Test", 0.001f, 34.9f, 2000),
        ImuSensor(2, "Fake Accel", "Test", 0.002f, 78.4f, 2000),
    )
    override val maxHz = 500
    @Volatile override var dropped = 0L
    @Volatile var hz = 0
    @Volatile var listening = false
    private val pending = ArrayList<Triple<Int, Long, FloatArray>>()

    override fun bootMinusMonoNs() = 1_234_567L

    override fun listen(hz: Int) {
        this.hz = hz
        listening = true
    }

    override fun stopListening() {
        listening = false
    }

    fun push(kind: Int, tNs: Long, x: Float, y: Float, z: Float) = synchronized(pending) { pending += Triple(kind, tNs, floatArrayOf(x, y, z)) }

    override fun drain(sink: (kind: Int, n: Int, ts: LongArray, xyz: FloatArray) -> Unit) {
        val got = synchronized(pending) { pending.toList().also { pending.clear() } }
        for ((k, t, v) in got) sink(k, 1, longArrayOf(t), v)
    }
}

/** A recording's video side that films nothing: enough to have a recording open. */
internal class IdleVideo : HostedVideo {
    override val clock: () -> Long = System::nanoTime
    override val failure: String? = null
    override val frames = 0
    override val chunks = 0
    override val physicalIds = emptyList<String>()

    override fun open(film: HostedFilm, dir: File, closed: (File) -> Unit) = FilmSpec(
        "0", "realtime", 4080 to 3060, 1920 to 1440, film.fps, "video/hevc", "fake", film.bitrate, film.bitrateMode, null, 1,
        film.chunkS, 90, 10_000_000, 100, 3.0, false,
    )

    override fun start() {}
    override fun stop() {}
    override fun close() {}
}

/** A camera locked on a profile with its white balance set by hand, with a stream side ([video]) or none. */
internal class FakeStreamCamera(val video: FakeStreamVideo?, val imu: HostedImu? = null, val recording: HostedVideo? = null) : HostedCamera {
    @Volatile var state = "ready"
    @Volatile var mode = "locked"
    @Volatile var profile = HostedProfile(10_000_000, 100, 3.0f, "manual", false, listOf(2.0f, 1.0f, 1.0f, 1.8f))
    @Volatile var refusal: String? = "no encoder on this phone takes a video of the sensor's aspect"
    val locks = AtomicInteger()

    override fun state() = HostedCameraState(
        state, mode, settled = mode == "locked", cameraId = "0", stillSize = 4080 to 3060, profile = profile.takeIf { mode == "locked" },
    )

    override fun capabilities(): JSONObject = JSONObject().put("camera_id", "0").put("sensor_orientation", 90)

    override fun lock(hint: JSONObject): HostedProfile {
        locks.incrementAndGet()
        mode = "locked"
        return profile
    }

    override fun profile(patch: JSONObject) = profile
    override fun unlock() {
        mode = "metering"
    }

    override fun shoot(onExposed: (HostedFrame) -> Unit, onJpeg: (ByteArray, Int, Int) -> Unit, onFailed: (String) -> Unit) {
        Thread {
            onExposed(HostedFrame(System.nanoTime(), profile.exposureNs, profile.iso, profile.focusDiopters))
            onJpeg(FakeStreamVideo.JPEG, 4080, 3060)
        }.start()
    }

    override fun preview(): Pair<Long, ByteArray>? = null
    override fun tilt() = JSONObject()
    override fun calibration(): JSONObject? = JSONObject().put("fx", 1001.2).put("fy", 1000.8).put("cx", 639.1).put("cy", 480.3)
        .put("width", 1280).put("height", 960).put("focus_diopters", 3.0).put("calibrated", true).put("camera_id", "0")

    override fun device(): JSONObject = JSONObject().put("battery_pct", 81).put("charging", true).put("storage_free_bytes", 52_000_000_000L)
    override fun video(): HostedVideo? = recording
    override fun imu(): HostedImu? = imu
    override fun stream(): HostedStreamVideo? = video
    override fun streamRefusal(): String? = if (video == null) refusal else null
}

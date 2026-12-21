package com.rawmechatronics.easyscanner

import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder

/*
 * A hosted recording's inertial samples (`docs/HOSTED.md`, "IMU files"):
 * `imu_NNNN.bin` files in the `easyscanner.imu.v1` layout of
 * `core/algo/src/imu_record.rs`, byte for byte, cut about every `chunk_s`
 * like the film. No Android classes: the sensors are behind [HostedImu], and
 * all of this runs in JVM tests.
 */

/** One inertial sensor of the phone, as the IMU files' header lists it. */
data class ImuSensor(
    /** The record kind: 1 gyroscope, 2 accelerometer, 3 gyroscope uncalibrated, 4 accelerometer uncalibrated. */
    val kind: Int,
    val name: String,
    val vendor: String,
    val resolution: Float,
    val maxRange: Float,
    val minDelayUs: Int,
    /** The sensor's version: in a scan's `imu.sensors` only, not in the IMU files' header. */
    val version: Int = 0,
)

/** The phone's inertial sensors, for a recording: [ImuSource] in the app, a fake in the tests. */
interface HostedImu {
    /** The sensors there are, by kind; empty on a phone without any. */
    val sensors: List<ImuSensor>
    /** The fastest rate all of them can stream at, Hz. */
    val maxHz: Int
    /** Samples lost to a full buffer since [listen]. */
    val dropped: Long

    /** `elapsedRealtimeNanos − System.nanoTime()`, now. */
    fun bootMinusMonoNs(): Long

    /** Listens at about [hz] from now on; what an earlier listen left undrained is dropped. */
    fun listen(hz: Int)

    /**
     * Stops listening, and returns once no more samples come (or after
     * [STOP_WAIT_MS] at most): what was collected stays for the next [drain],
     * so a drain after this one has everything.
     */
    fun stopListening()

    /** Everything collected since the last call, kind by kind: count, timestamps, x/y/z interleaved. */
    fun drain(sink: (kind: Int, n: Int, ts: LongArray, xyz: FloatArray) -> Unit)

    companion object {
        /** The longest [stopListening] waits for the sensors to have stopped. */
        const val STOP_WAIT_MS = 1000L
    }
}

object ImuFiles {
    val MAGIC = "ESIMU01\n".toByteArray(Charsets.US_ASCII)
    const val SCHEMA = "easyscanner.imu.v1"
    const val RECORD_BYTES = 24

    /**
     * The JSON header of chunk [chunk], in a fixed key order so that the same
     * recording gives the same bytes. [dropped]: samples lost before this file.
     */
    fun header(
        chunk: Int, requestedHz: Int, cameraTimestampSource: String, bootMinusMonoNs: Long,
        sensors: List<ImuSensor>, dropped: Long,
    ): String {
        val sb = StringBuilder()
        sb.append("{\"schema\":").append(JSONObject.quote(SCHEMA))
            .append(",\"chunk\":").append(chunk)
            .append(",\"clock\":\"boottime\"")
            .append(",\"requested_hz\":").append(requestedHz)
            .append(",\"camera_timestamp_source\":").append(JSONObject.quote(cameraTimestampSource))
            .append(",\"boot_minus_mono_ns\":").append(bootMinusMonoNs)
            .append(",\"sensors\":").append(sensorsJson(sensors))
        sb.append(",\"dropped\":").append(dropped).append('}')
        return sb.toString()
    }

    /** The sensors as a header lists them, and a capture's `capture.json` (`docs/CAPTURE.md`): one object per kind. */
    fun sensorsJson(sensors: List<ImuSensor>): String {
        val sb = StringBuilder("[")
        sensors.forEachIndexed { i, s ->
            if (i > 0) sb.append(',')
            sb.append("{\"kind\":").append(s.kind)
                .append(",\"name\":").append(JSONObject.quote(s.name))
                .append(",\"vendor\":").append(JSONObject.quote(s.vendor))
                .append(",\"resolution\":").append(number(s.resolution))
                .append(",\"max_range\":").append(number(s.maxRange))
                .append(",\"min_delay_us\":").append(s.minDelayUs)
                .append('}')
        }
        return sb.append(']').toString()
    }

    private fun number(x: Float) = if (x.isNaN() || x.isInfinite()) "null" else x.toString()

    /**
     * The start of a file: the magic, the header's length, the header,
     * padded with spaces so that the records begin at a multiple of 8.
     */
    fun preamble(header: String): ByteArray {
        val text = StringBuilder(header)
        var bytes = text.toString().toByteArray(Charsets.UTF_8)
        while ((MAGIC.size + 4 + bytes.size) % 8 != 0) {
            text.append(' ')
            bytes = text.toString().toByteArray(Charsets.UTF_8)
        }
        return ByteBuffer.allocate(MAGIC.size + 4 + bytes.size).order(ByteOrder.LITTLE_ENDIAN)
            .put(MAGIC).putInt(bytes.size).put(bytes).array()
    }

    /** One record: i64 `t_ns`, u32 `kind`, f32 `x`, `y`, `z`, little-endian, into [b]. */
    fun record(b: ByteBuffer, tNs: Long, kind: Int, x: Float, y: Float, z: Float) {
        b.putLong(tNs).putInt(kind).putFloat(x).putFloat(y).putFloat(z)
    }
}

/**
 * The `imu_NNNN.bin` files of one recording in [dir]. Each is written under
 * its temporary name (`.imu_0001.bin.part`) and gets its final name once
 * complete: after a drain that brings its samples to [chunkNs] of sensor
 * time, and at [close]. A file begins with the first sample after the one
 * before it ended, so the files, read in order, are one stream; no file is
 * made without a sample. [header] gives a chunk's header, asked as the file
 * is begun. Not thread-safe: one thread at a time.
 */
class ImuChunks(
    private val dir: File,
    private val chunkNs: Long,
    private val header: (chunk: Int) -> String,
    private val closed: (File) -> Unit = {},
) {
    private var out: BufferedOutputStream? = null
    private var fd: FileOutputStream? = null
    private var part: File? = null
    private var n = 0
    private var firstNs = 0L
    private var lastNs = 0L
    private val buf = ByteBuffer.allocate(ImuFiles.RECORD_BYTES).order(ByteOrder.LITTLE_ENDIAN)

    /** Files that have their final name. */
    var chunks = 0
        private set
    /** Samples written, in all files. */
    var samples = 0L
        private set

    /** One sensor's batch, as [HostedImu.drain] hands it. */
    fun add(kind: Int, count: Int, ts: LongArray, xyz: FloatArray) {
        for (i in 0 until count) {
            val o = out ?: begin(ts[i])
            buf.clear()
            ImuFiles.record(buf, ts[i], kind, xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2])
            o.write(buf.array(), 0, ImuFiles.RECORD_BYTES)
            if (ts[i] > lastNs) lastNs = ts[i]
            samples++
        }
    }

    /** A drain is complete: the file under way is closed once it holds [chunkNs] of samples. */
    fun drained() {
        if (out != null && lastNs - firstNs >= chunkNs) finish()
    }

    /** The file under way gets its final name. */
    fun close() {
        if (out != null) finish()
    }

    /** What is half written goes, should the recording end without a [close]. */
    fun abandon() {
        try {
            out?.close()
        } catch (_: IOException) {
        }
        part?.delete()
        out = null
        fd = null
        part = null
    }

    private fun begin(t: Long): BufferedOutputStream {
        val number = chunks + 1
        val f = File(dir, FilmFiles.partName(FilmFiles.name("imu", number, "bin")))
        val stream = FileOutputStream(f)
        val o = BufferedOutputStream(stream, 64 * 1024)
        try {
            o.write(ImuFiles.preamble(header(number)))
        } catch (e: Exception) {
            try {
                o.close()
            } catch (_: IOException) {
            }
            f.delete()
            throw e
        }
        n = number
        part = f
        fd = stream
        out = o
        firstNs = t
        lastNs = t
        return o
    }

    /**
     * The file under way, complete, under its final name. Its fields are kept
     * until the rename has succeeded: when the flush, the sync, the close or
     * the rename fails, the stream is closed and the part deleted before the
     * error goes on, and nothing of the file is left.
     */
    private fun finish() {
        val o = out ?: return
        val f = part ?: return
        val done = try {
            o.flush()
            fd?.fd?.sync()
            o.close()
            FilmFiles.publish(f, FilmFiles.name("imu", n, "bin"))
        } catch (e: Exception) {
            abandon()
            throw e
        }
        out = null
        fd = null
        part = null
        chunks = n
        closed(done)
    }
}

/**
 * One drain of the sensors, two consumers (`docs/CAPTURE.md`, "IMU"): the
 * engine gets every batch as it did before, the same arrays at once, and a
 * device capture's IMU files get a copy while a [tap] is set, so every
 * sample the engine was given is in the files. The copies are the batch's
 * own: the source reuses its arrays after the drain. Called on the one
 * thread that drains (the processing thread); [tap] is set there too.
 */
class ImuFanOut(private val engine: (kind: Int, n: Int, ts: LongArray, xyz: FloatArray) -> Unit) {
    /** Where the copies go. */
    interface Tap {
        /** One sensor's batch: [ts] and [xyz] (x, y, z interleaved) hold exactly its samples. */
        fun batch(kind: Int, ts: LongArray, xyz: FloatArray)

        /** A drain is complete. */
        fun drained()
    }

    var tap: Tap? = null

    /** Everything [source] collected since the last drain, to the engine and to the [tap]. */
    fun drain(source: HostedImu) {
        val t = tap
        if (t == null) {
            // every frame: no lambda made for it while no capture copies the batches
            source.drain(engine)
            return
        }
        source.drain { kind, n, ts, xyz ->
            engine(kind, n, ts, xyz)
            t.batch(kind, ts.copyOf(n), xyz.copyOf(3 * n))
        }
        t.drained()
    }
}

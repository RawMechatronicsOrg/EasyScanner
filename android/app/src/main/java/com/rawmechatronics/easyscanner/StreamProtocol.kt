package com.rawmechatronics.easyscanner

import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject
import org.json.JSONTokener
import java.io.EOFException
import java.io.IOException
import java.io.InputStream
import java.math.BigInteger
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.CharacterCodingException
import java.nio.charset.CodingErrorAction
import java.security.SecureRandom

/*
 * The live stream `easyscanner.stream.v1` (`docs/STREAM.md`): one TCP
 * connection between a phone and a host, framed messages both ways,
 * little-endian — u32 `length` (the bytes after it: the type and the
 * payload), u8 `type`, the payload. Every message of both directions, the
 * codec and its refusals, the reader, and the `HELLO`s. The host's side is
 * the Rust crate `easyscanner-stream` (`core/stream`); both read the golden
 * messages of `app/src/test/resources/stream/`. No Android classes: all of
 * this runs in JVM tests.
 */

/** The two ends of a stream, and the types each sends: 1–63 the phone, 64–127 the host. */
enum class StreamSide(val role: String) {
    PHONE("phone"),
    HOST("host");

    fun sends(type: Int): Boolean = if (this == PHONE) type in 1..63 else type in 64..127

    val other: StreamSide get() = if (this == PHONE) HOST else PHONE
}

/** The other side broke the protocol: the connection ends. */
open class StreamProtocolException(message: String) : IOException(message)

/** This side refuses the other's `HELLO`, for [message]. */
class StreamRefusal(message: String) : StreamProtocolException(message)

/** The other side refused this side's `HELLO`, for [message]. */
class StreamRefused(message: String) : StreamProtocolException(message)

/**
 * A message of the stream. The JSON ones keep their text, so they go out
 * again byte for byte; `u32` fields are [Long]s from 0 to 2³² − 1.
 */
sealed class StreamMessage(val type: Int) {
    /** A JSON payload: one object, UTF-8. HELLO, STATUS, CONFIG, COMMAND, END and the host's JSON types. */
    class Json(type: Int, val text: String) : StreamMessage(type) {
        fun obj(): JSONObject = JSONObject(text)
    }

    /** One encoded frame: [record] the frame's sidecar record (`ts_ns` first), [accessUnit] Annex B. */
    class Frame(val ptsUs: Long, val flags: Int, val record: String, val accessUnit: ByteArray) : StreamMessage(StreamProtocol.FRAME) {
        val key: Boolean get() = flags and StreamProtocol.FLAG_KEY != 0
    }

    class CodecConfig(val data: ByteArray) : StreamMessage(StreamProtocol.CODEC_CONFIG)

    /** Records of `easyscanner.imu.v1`: `t_ns` (`CLOCK_BOOTTIME`), kind, x/y/z interleaved. */
    class Imu(val tNs: LongArray, val kind: IntArray, val xyz: FloatArray) : StreamMessage(StreamProtocol.IMU) {
        init {
            require(kind.size == tNs.size && xyz.size == 3 * tNs.size) { "${tNs.size} times, ${kind.size} kinds, ${xyz.size} values" }
        }

        val count: Int get() = tNs.size
    }

    class ClockPing(val seq: Long, val t1Ns: Long) : StreamMessage(StreamProtocol.CLOCK_PING)

    class ClockDone(val seq: Long, val t1Ns: Long, val t2Us: Long, val t3Us: Long, val t4Ns: Long, val boot: Long) :
        StreamMessage(StreamProtocol.CLOCK_DONE)

    /** A still the host asked for: a `stills.jsonl` line without `n` and `file`, plus `error`; no JPEG with an error. */
    class Still(val json: String, val jpeg: ByteArray) : StreamMessage(StreamProtocol.STILL)

    class ClockPong(val seq: Long, val t1Ns: Long, val t2Us: Long, val t3Us: Long, val boot: Long) : StreamMessage(StreamProtocol.CLOCK_PONG)

    object KeyFrame : StreamMessage(StreamProtocol.KEY_FRAME)

    /** One processed frame's `float[]`: [headerLen] header floats, then the layers. */
    class Result(val tsNs: Long, val headerLen: Int, val floats: FloatArray) : StreamMessage(StreamProtocol.RESULT)

    /** The engine's live cloud: x/y/z (mm, board frame) interleaved, one [levels] byte per dot. */
    class Cloud(val tsNs: Long, val xyz: FloatArray, val levels: ByteArray) : StreamMessage(StreamProtocol.CLOUD) {
        init {
            require(xyz.size == 3 * levels.size) { "${xyz.size} values for ${levels.size} dots" }
        }

        val count: Int get() = levels.size
    }

    /**
     * Where a frame was taken from, in the room that [Room] brings (`docs/STREAM.md`, "POSE"). [turn]: camera to room, w, x, y, z; the
     * camera's x right in the picture as it is filmed, y down, z ahead. [place] m, z up; [going] m/s in the room; [turning] rad/s about
     * the camera's own axes. [lens] fx, fy, cx, cy and [bend] k1, k2, p1, p2, k3 are of a picture of [width] x [height]. [gyro] takes a
     * reading of the gyroscope to the camera's axes, and its clock has a frame's moment [gyroMs] later than the frame's `ts_ns`: where
     * [GYRO] is set.
     */
    class Pose(
        val tsNs: Long, val flags: Int, val room: Long, val mended: Long, val turn: FloatArray, val place: FloatArray, val going: FloatArray,
        val turning: FloatArray, val unsureMm: Float, val width: Int, val height: Int, val lens: FloatArray, val bend: FloatArray,
        val gyro: FloatArray, val gyroMs: Float,
    ) : StreamMessage(StreamProtocol.POSE) {
        init {
            require(turn.size == 4 && place.size == 3 && going.size == 3 && turning.size == 3 && lens.size == 4 && bend.size == 5 && gyro.size == 4) { "a pose of other sizes" }
        }

        /** The tracker knows it: without this nothing but the time, the room's number and the lens holds. */
        val known: Boolean get() = flags and KNOWN != 0
        /** The way goes on, but nobody knows yet where in the room this part of it lies. */
        val apart: Boolean get() = flags and APART != 0
        val hasGyro: Boolean get() = flags and GYRO != 0

        companion object {
            const val KNOWN = 1
            const val APART = 2
            const val GYRO = 4
        }
    }

    /** Pieces of the room, thinned (`docs/STREAM.md`, "ROOM"): [side] m is what a byte of a dot's place goes over, [apart] m how far apart the dots are. */
    class Room(val room: Long, val side: Float, val apart: Float, val pieces: List<Piece>) : StreamMessage(StreamProtocol.ROOM)

    /**
     * One piece: it takes the place of the one with its [number]. [low]: its low corner, m, z up; [dots]: 8 bytes each, x, y, z of its place, how
     * well it was seen, the two bytes of its direction, its colour (5, 6, 5). None: the piece is empty.
     */
    class Piece(val number: Int, val low: FloatArray, val dots: ByteArray) {
        init {
            require(low.size == 3 && dots.size % StreamProtocol.ROOM_DOT == 0) { "a piece of ${dots.size} bytes" }
        }

        val count: Int get() = dots.size / StreamProtocol.ROOM_DOT
    }

    /**
     * The room as an engine draws it on the PC, seen from where the phone is: one picture of an H.264 film (`docs/STREAM.md`, "PICTURE"). [turn] and [place]: from where
     * it is drawn, as in a [Pose]; [lens] fx, fy, cx, cy of its [width] x [height], which does not bend. Below the picture lie, each a third as wide and as high, how much
     * of it is covered, left, and how far it is, beside it: 1 / m, white at [nearest] m. [data]: Annex B, with its parameter sets where [key] is.
     */
    class Picture(
        val flags: Int, val number: Long, val tsNs: Long, val room: Long, val turn: FloatArray, val place: FloatArray, val width: Int, val height: Int,
        val lens: FloatArray, val nearest: Float, val data: ByteArray,
    ) : StreamMessage(StreamProtocol.PICTURE) {
        init {
            require(turn.size == 4 && place.size == 3 && lens.size == 4) { "a picture of other sizes" }
        }

        /** It can be shown without those before it. */
        val key: Boolean get() = flags and StreamProtocol.FLAG_KEY != 0
    }
}

/** A `HELLO` that was read and taken: [accepts] the types its side reads. */
class StreamHello(val text: String, val side: StreamSide, val streamId: String, val accepts: Set<Int>) {
    fun obj(): JSONObject = JSONObject(text)

    /** A message of [type] may go to the side that sent this: it is required, or listed. */
    fun mayReceive(type: Int): Boolean = StreamProtocol.isRequired(type) || type in accepts
}

object StreamProtocol {
    const val SCHEMA = "easyscanner.stream.v1"

    /** `length` and `type`. */
    const val HEAD_BYTES = 5
    /** The longest `length` of every message but a `STILL`. */
    const val MAX_LENGTH = 16 shl 20
    /** The first message of a connection, the other side's `HELLO`: a few kB; no more is read before it is taken. */
    const val MAX_HELLO_LENGTH = 64 shl 10
    /** The longest `length` of a `STILL`: a JPEG of 50 to 200 megapixels can pass 16 MiB. */
    const val MAX_STILL_LENGTH = 256 shl 20
    /** A `CALIBRATION` longer than this, in characters, is not kept: a calibration file is a few kB. */
    const val MAX_CALIBRATION_LENGTH = 1 shl 20
    /** A `MESSAGES` longer than this, in characters, is not shown: the engine's status lines are a few hundred bytes. */
    const val MAX_MESSAGES_LENGTH = 64 shl 10
    /** A `CLOUD` has at most this many dots (`docs/STREAM.md`); one with more is not drawn. */
    const val MAX_CLOUD_DOTS = 4000

    // phone to host
    const val HELLO = 1
    const val FRAME = 2
    const val CODEC_CONFIG = 3
    const val IMU = 4
    const val CLOCK_PING = 5
    const val CLOCK_DONE = 6
    const val STATUS = 7
    const val STILL = 8
    const val CONFIG = 9
    const val COMMAND = 10
    const val END = 11

    // host to phone
    const val HOST_HELLO = 64
    const val CLOCK_PONG = 65
    const val KEY_FRAME = 66
    const val RESULT = 67
    const val CLOUD = 68
    const val STILL_REQUEST = 69
    const val COMMAND_ANSWER = 70
    const val MESSAGES = 71
    const val CALIBRATION = 72
    const val HOST_STATUS = 73
    const val HOST_END = 74
    const val POSE = 75
    const val ROOM = 76
    const val PICTURE = 77

    /** `FRAME`'s and `PICTURE`'s flags: bit 0, a key frame. */
    const val FLAG_KEY = 1

    const val FRAME_HEAD = 16
    const val IMU_RECORD = 24
    const val CLOCK_PING_BYTES = 12
    const val CLOCK_DONE_BYTES = 40
    const val CLOCK_PONG_BYTES = 32
    const val RESULT_HEAD = 12
    const val CLOUD_HEAD = 12
    const val CLOUD_DOT = 16
    const val POSE_BYTES = 140
    const val ROOM_HEAD = 16
    const val ROOM_PIECE_HEAD = 20
    const val ROOM_DOT = 8
    const val PICTURE_HEAD = 80
    /** The parts below a `PICTURE`'s picture are so many times smaller than it. */
    const val PICTURE_PARTS = 3

    /** The phone reads these; `RESULT`, `CLOUD`, `POSE`, `ROOM` and `PICTURE` only where it draws what the host makes, `CALIBRATION` where it keeps them. */
    val PHONE_ACCEPTS = (64..77).toList()

    /** The files a `CALIBRATION` may name; the phone ignores any other. */
    val CALIBRATION_FILES = setOf("live_intrinsics.json", "laser_plane.json", "imu_calib.json")

    /** 1–7, 11, 64–66 and 74: every side reads these. Any other type goes only to a side whose `HELLO` accepts it. */
    fun isRequired(type: Int): Boolean = type in 1..7 || type == END || type in 64..66 || type == HOST_END

    /** A type this version knows. */
    fun known(type: Int): Boolean = type in 1..11 || type in 64..77

    fun maxLength(type: Int): Int = if (type == STILL) MAX_STILL_LENGTH else MAX_LENGTH

    private val JSON_TYPES = setOf(HELLO, STATUS, CONFIG, COMMAND, END, HOST_HELLO, STILL_REQUEST, COMMAND_ANSWER, MESSAGES, CALIBRATION, HOST_STATUS, HOST_END)

    // ── encoding ─────────────────────────────────────────────────────────────

    /** A whole message of [type] whose payload, [payload] bytes, [fill] writes. */
    inline fun message(type: Int, payload: Int, fill: (ByteBuffer) -> Unit): ByteArray {
        require(payload.toLong() + 1 <= maxLength(type)) { "a payload of $payload bytes is over the limit of type $type" }
        val b = ByteBuffer.allocate(HEAD_BYTES + payload).order(ByteOrder.LITTLE_ENDIAN)
        b.putInt(payload + 1).put(type.toByte())
        fill(b)
        check(b.position() == b.capacity()) { "the payload is ${b.position() - HEAD_BYTES} bytes, not $payload" }
        return b.array()
    }

    /** A JSON message of [type]; [json] must be one object. */
    fun json(type: Int, json: String): ByteArray {
        require(type in JSON_TYPES) { "type $type is not a JSON message" }
        val bytes = json.toByteArray(Charsets.UTF_8)
        return message(type, bytes.size) { it.put(bytes) }
    }

    /** A `FRAME`: [accessUnit] from its position to its limit, not consumed. [record] must have an integer `ts_ns`. */
    fun frame(ptsUs: Long, flags: Int, record: String, accessUnit: ByteBuffer): ByteArray {
        val r = record.toByteArray(Charsets.UTF_8)
        val au = accessUnit.duplicate()
        return message(FRAME, FRAME_HEAD + r.size + au.remaining()) { it.putLong(ptsUs).putInt(flags).putInt(r.size).put(r).put(au) }
    }

    /** A `CLOCK_PING`; its `t1_ns` is stamped as it goes out ([stampPing]). */
    fun clockPing(seq: Long, t1Ns: Long = 0L) = message(CLOCK_PING, CLOCK_PING_BYTES) { it.putInt(seq.toInt()).putLong(t1Ns) }

    /** Writes `t1_ns` into a [clockPing], right before it is written to the socket. */
    fun stampPing(ping: ByteArray, t1Ns: Long) {
        ByteBuffer.wrap(ping).order(ByteOrder.LITTLE_ENDIAN).putLong(HEAD_BYTES + 4, t1Ns)
    }

    /** The `seq` of a [clockPing]. */
    fun pingSeq(ping: ByteArray): Long = ByteBuffer.wrap(ping).order(ByteOrder.LITTLE_ENDIAN).getInt(HEAD_BYTES).toLong() and 0xFFFF_FFFFL

    /** The last key of a `FRAME`'s record with the phone's times ([phoneTimes]): stamped by the writer ([stampSent]). */
    private val SENT_KEY = "\"sent_ns\":".toByteArray(Charsets.US_ASCII)

    /**
     * [record] (one object, a sidecar's record) with the phone's times
     * after its keys (`docs/STREAM.md`, "FRAME"), on the camera clock:
     * `result_ns`, when the frame's capture result reached the stream
     * (`null`: none came); `encoded_ns`, when the encoder's output did;
     * `queued_ns`, when the two were paired and the `FRAME` queued; and
     * last `sent_ns`, `null` until the writer stamps it ([stampSent]). Its
     * room is as wide as [queuedNs] is in digits, so the stamp seldom needs
     * blanks before it.
     */
    fun phoneTimes(record: String, resultNs: Long?, encodedNs: Long, queuedNs: Long): String {
        require(record.endsWith("}")) { "a record is one object" }
        val width = maxOf(4, queuedNs.toString().length)
        val sb = StringBuilder(record.length + 96).append(record, 0, record.length - 1)
            .append(",\"result_ns\":").append(resultNs?.toString() ?: "null")
            .append(",\"encoded_ns\":").append(encodedNs)
            .append(",\"queued_ns\":").append(queuedNs)
            .append(",\"sent_ns\":")
        repeat(width - 4) { sb.append(' ') }
        return sb.append("null}").toString()
    }

    /**
     * Writes `sent_ns` into a whole `FRAME` [message] whose record ends with
     * the room [phoneTimes] left for it, right before the writer writes it
     * to the socket: [tNs] right-aligned in that room (`null` in the rare
     * case it has more digits than the room). False, and nothing written,
     * for a message without that room.
     */
    fun stampSent(message: ByteArray, tNs: Long): Boolean {
        val start = HEAD_BYTES + FRAME_HEAD
        if (message.size < start || message[4].toInt() != FRAME) return false
        val r = ByteBuffer.wrap(message).order(ByteOrder.LITTLE_ENDIAN).getInt(HEAD_BYTES + 12)
        val end = start + r - 1
        if (r < 2 || end >= message.size || message[end] != '}'.code.toByte()) return false
        // the value is the last one: digits, blanks or null, back to its colon
        var colon = end - 1
        while (colon > start && end - colon <= 24 && message[colon] != ':'.code.toByte()) colon--
        val at = colon + 1 - SENT_KEY.size
        if (message[colon] != ':'.code.toByte() || at < start) return false
        for (i in SENT_KEY.indices) if (message[at + i] != SENT_KEY[i]) return false
        val width = end - colon - 1
        val digits = tNs.toString().takeIf { it.length <= width } ?: "null"
        if (digits.length > width) return false
        for (i in 0 until width) message[colon + 1 + i] = (if (i < width - digits.length) ' ' else digits[i - (width - digits.length)]).code.toByte()
        return true
    }

    /** The whole message of [m]. [IllegalArgumentException] for one a reader would refuse. */
    fun encode(m: StreamMessage): ByteArray = when (m) {
        is StreamMessage.Json -> json(m.type, m.text)
        is StreamMessage.Frame -> {
            require(frameTime(m.record) != null) { "a FRAME's record needs an integer ts_ns" }
            frame(m.ptsUs, m.flags, m.record, ByteBuffer.wrap(m.accessUnit))
        }
        is StreamMessage.CodecConfig -> message(CODEC_CONFIG, m.data.size) { it.put(m.data) }
        is StreamMessage.Imu -> message(IMU, m.count * IMU_RECORD) { b ->
            for (i in 0 until m.count) {
                b.putLong(m.tNs[i]).putInt(m.kind[i])
                for (k in 0 until 3) b.putInt(m.xyz[3 * i + k].toRawBits())
            }
        }
        is StreamMessage.ClockPing -> clockPing(m.seq, m.t1Ns)
        is StreamMessage.ClockDone -> message(CLOCK_DONE, CLOCK_DONE_BYTES) {
            it.putInt(m.seq.toInt()).putLong(m.t1Ns).putLong(m.t2Us).putLong(m.t3Us).putLong(m.t4Ns).putInt(m.boot.toInt())
        }
        is StreamMessage.Still -> {
            val j = m.json.toByteArray(Charsets.UTF_8)
            message(STILL, 4 + j.size + m.jpeg.size) { it.putInt(j.size).put(j).put(m.jpeg) }
        }
        is StreamMessage.ClockPong -> message(CLOCK_PONG, CLOCK_PONG_BYTES) {
            it.putInt(m.seq.toInt()).putLong(m.t1Ns).putLong(m.t2Us).putLong(m.t3Us).putInt(m.boot.toInt())
        }
        StreamMessage.KeyFrame -> message(KEY_FRAME, 0) {}
        is StreamMessage.Result -> {
            require(m.headerLen >= 0 && m.floats.size >= m.headerLen) { "a RESULT of ${m.floats.size} floats and a header of ${m.headerLen}" }
            message(RESULT, RESULT_HEAD + 4 * m.floats.size) { b ->
                b.putLong(m.tsNs).putInt(m.headerLen)
                for (f in m.floats) b.putInt(f.toRawBits())
            }
        }
        is StreamMessage.Cloud -> message(CLOUD, CLOUD_HEAD + CLOUD_DOT * m.count) { b ->
            b.putLong(m.tsNs).putInt(m.count)
            for (i in 0 until m.count) {
                for (k in 0 until 3) b.putInt(m.xyz[3 * i + k].toRawBits())
                b.put(m.levels[i]).put(0).put(0).put(0)
            }
        }
        is StreamMessage.Pose -> message(POSE, POSE_BYTES) { b ->
            fun all(a: FloatArray) = a.forEach { b.putInt(it.toRawBits()) }
            b.putLong(m.tsNs).putInt(m.flags).putInt(m.room.toInt()).putInt(m.mended.toInt())
            all(m.turn); all(m.place); all(m.going); all(m.turning); b.putInt(m.unsureMm.toRawBits())
            b.putInt(m.width).putInt(m.height)
            all(m.lens); all(m.bend); all(m.gyro); b.putInt(m.gyroMs.toRawBits())
        }
        is StreamMessage.Room -> message(ROOM, ROOM_HEAD + m.pieces.sumOf { ROOM_PIECE_HEAD + it.dots.size }) { b ->
            b.putInt(m.room.toInt()).putInt(m.side.toRawBits()).putInt(m.apart.toRawBits()).putInt(m.pieces.size)
            for (p in m.pieces) {
                b.putInt(p.number)
                for (v in p.low) b.putInt(v.toRawBits())
                b.putInt(p.count).put(p.dots)
            }
        }
        is StreamMessage.Picture -> message(PICTURE, PICTURE_HEAD + m.data.size) { b ->
            fun all(a: FloatArray) = a.forEach { b.putInt(it.toRawBits()) }
            b.putInt(PICTURE_HEAD).putInt(m.flags).putInt(m.number.toInt()).putLong(m.tsNs).putInt(m.room.toInt())
            all(m.turn); all(m.place); b.putInt(m.width).putInt(m.height); all(m.lens); b.putInt(m.nearest.toRawBits())
            b.put(m.data)
        }
    }

    // ── decoding ─────────────────────────────────────────────────────────────

    /**
     * The payload of a message of [type]; null for a type this version does
     * not know. A payload shorter than its fields, JSON that is not one
     * UTF-8 object without a byte-order mark, an `IMU` that is not whole
     * records, a `FRAME` without an integer `ts_ns`, and counts of `FRAME`,
     * `STILL`, `RESULT`, `CLOUD` and `ROOM` the payload does not hold throw
     * [StreamProtocolException]. The clock messages and `POSE` may have grown
     * at their end; what follows their fields is not read.
     */
    fun decode(type: Int, payload: ByteArray): StreamMessage? {
        val b = ByteBuffer.wrap(payload).order(ByteOrder.LITTLE_ENDIAN)
        fun need(n: Int, what: String) {
            if (payload.size < n) throw StreamProtocolException("$what: ${payload.size} bytes, shorter than its $n bytes of fields")
        }
        fun u32(): Long = b.int.toLong() and 0xFFFF_FFFFL
        return when (type) {
            in JSON_TYPES -> StreamMessage.Json(type, checkJson(payload, 0, payload.size, name(type)))
            FRAME -> {
                need(FRAME_HEAD, "FRAME")
                val pts = b.long
                val flags = b.int
                val r = u32()
                if (r > payload.size - FRAME_HEAD) throw StreamProtocolException("FRAME: a record of $r bytes in ${payload.size - FRAME_HEAD} bytes after the head")
                val record = checkJson(payload, FRAME_HEAD, r.toInt(), "FRAME's record")
                if (frameTime(record) == null) throw StreamProtocolException("FRAME: a record without an integer ts_ns")
                StreamMessage.Frame(pts, flags, record, payload.copyOfRange(FRAME_HEAD + r.toInt(), payload.size))
            }
            CODEC_CONFIG -> StreamMessage.CodecConfig(payload.copyOf())
            IMU -> {
                if (payload.size % IMU_RECORD != 0) throw StreamProtocolException("IMU: ${payload.size} bytes, not a whole number of 24-byte records")
                val n = payload.size / IMU_RECORD
                val t = LongArray(n)
                val k = IntArray(n)
                val v = FloatArray(3 * n)
                for (i in 0 until n) {
                    t[i] = b.long
                    k[i] = b.int
                    for (j in 0 until 3) v[3 * i + j] = Float.fromBits(b.int)
                }
                StreamMessage.Imu(t, k, v)
            }
            CLOCK_PING -> {
                need(CLOCK_PING_BYTES, "CLOCK_PING")
                StreamMessage.ClockPing(u32(), b.long)
            }
            CLOCK_DONE -> {
                need(CLOCK_DONE_BYTES, "CLOCK_DONE")
                StreamMessage.ClockDone(u32(), b.long, b.long, b.long, b.long, u32())
            }
            STILL -> {
                need(4, "STILL")
                val j = u32()
                if (j > payload.size - 4) throw StreamProtocolException("STILL: an object of $j bytes in ${payload.size - 4} bytes after its length")
                StreamMessage.Still(checkJson(payload, 4, j.toInt(), "STILL"), payload.copyOfRange(4 + j.toInt(), payload.size))
            }
            CLOCK_PONG -> {
                need(CLOCK_PONG_BYTES, "CLOCK_PONG")
                StreamMessage.ClockPong(u32(), b.long, b.long, b.long, u32())
            }
            // empty; anything in it is not read
            KEY_FRAME -> StreamMessage.KeyFrame
            RESULT -> {
                need(RESULT_HEAD, "RESULT")
                val ts = b.long
                val header = u32()
                val rest = payload.size - RESULT_HEAD
                if (rest % 4 != 0) throw StreamProtocolException("RESULT: $rest bytes after the head, not a whole number of floats")
                val n = rest / 4
                if (header > n) throw StreamProtocolException("RESULT: $n floats, fewer than its header of $header")
                StreamMessage.Result(ts, header.toInt(), FloatArray(n) { Float.fromBits(b.int) })
            }
            CLOUD -> {
                need(CLOUD_HEAD, "CLOUD")
                val ts = b.long
                val n = u32()
                val rest = payload.size - CLOUD_HEAD
                if (rest.toLong() != n * CLOUD_DOT) throw StreamProtocolException("CLOUD: $n dots, but $rest bytes after the head")
                val count = n.toInt()
                val xyz = FloatArray(3 * count)
                val levels = ByteArray(count)
                for (i in 0 until count) {
                    for (k in 0 until 3) xyz[3 * i + k] = Float.fromBits(b.int)
                    levels[i] = b.get()
                    b.position(b.position() + 3)
                }
                StreamMessage.Cloud(ts, xyz, levels)
            }
            POSE -> {
                need(POSE_BYTES, "POSE")
                fun floats(n: Int) = FloatArray(n) { Float.fromBits(b.int) }
                StreamMessage.Pose(
                    b.long, b.int, u32(), u32(), floats(4), floats(3), floats(3), floats(3), Float.fromBits(b.int),
                    b.int, b.int, floats(4), floats(5), floats(4), Float.fromBits(b.int),
                )
            }
            ROOM -> {
                need(ROOM_HEAD, "ROOM")
                val room = u32()
                val side = Float.fromBits(b.int)
                val apart = Float.fromBits(b.int)
                val k = u32()
                val pieces = ArrayList<StreamMessage.Piece>()
                for (i in 0 until k) {
                    if (b.remaining() < ROOM_PIECE_HEAD) throw StreamProtocolException("ROOM: $k pieces, but no more than $i in it")
                    val number = b.int
                    val low = FloatArray(3) { Float.fromBits(b.int) }
                    val n = u32()
                    if (n * ROOM_DOT > b.remaining()) throw StreamProtocolException("ROOM: a piece of $n dots in ${b.remaining()} bytes")
                    pieces += StreamMessage.Piece(number, low, ByteArray((n * ROOM_DOT).toInt()).also { b.get(it) })
                }
                if (b.hasRemaining()) throw StreamProtocolException("ROOM: $k pieces, and ${b.remaining()} bytes after them")
                StreamMessage.Room(room, side, apart, pieces)
            }
            PICTURE -> {
                need(PICTURE_HEAD, "PICTURE")
                fun floats(n: Int) = FloatArray(n) { Float.fromBits(b.int) }
                val from = b.position()
                val head = u32()
                if (head < PICTURE_HEAD || head > b.limit() - from) throw StreamProtocolException("PICTURE: a head of $head bytes in ${b.limit() - from}")
                val (flags, number, ts) = Triple(b.int, u32(), b.long)
                val (room, turn, place) = Triple(u32(), floats(4), floats(3))
                val (w, h) = b.int to b.int
                val lens = floats(4)
                val nearest = Float.fromBits(b.int)
                b.position(from + head.toInt())
                StreamMessage.Picture(flags, number, ts, room, turn, place, w, h, lens, nearest, ByteArray(b.remaining()).also { b.get(it) })
            }
            else -> null
        }
    }

    /** A record's `ts_ns`, when it is an integer; null otherwise, or when the record is not a JSON object. */
    fun frameTime(record: String): Long? = try {
        when (val v = JSONObject(record).opt("ts_ns")) {
            is Int -> v.toLong()
            is Long -> v
            is BigInteger -> if (v.bitLength() <= 63) v.toLong() else null
            else -> null
        }
    } catch (_: JSONException) {
        null
    }

    /** [n] bytes at [off] as the text of one JSON object, or [StreamProtocolException]. */
    private fun checkJson(bytes: ByteArray, off: Int, n: Int, what: String): String {
        if (n >= 3 && bytes[off] == 0xEF.toByte() && bytes[off + 1] == 0xBB.toByte() && bytes[off + 2] == 0xBF.toByte()) {
            throw StreamProtocolException("$what: JSON with a byte-order mark")
        }
        val text = try {
            Charsets.UTF_8.newDecoder().onMalformedInput(CodingErrorAction.REPORT).onUnmappableCharacter(CodingErrorAction.REPORT)
                .decode(ByteBuffer.wrap(bytes, off, n)).toString()
        } catch (e: CharacterCodingException) {
            throw StreamProtocolException("$what: JSON that is not UTF-8")
        }
        try {
            val t = JSONTokener(text)
            if (t.nextValue() !is JSONObject) throw StreamProtocolException("$what: JSON that is not an object")
            if (t.nextClean() != 0.toChar()) throw StreamProtocolException("$what: more than one JSON value")
        } catch (e: JSONException) {
            throw StreamProtocolException("$what: JSON that does not parse (${e.message})")
        }
        return text
    }

    fun name(type: Int): String = when (type) {
        HELLO, HOST_HELLO -> "HELLO"
        FRAME -> "FRAME"
        CODEC_CONFIG -> "CODEC_CONFIG"
        IMU -> "IMU"
        CLOCK_PING -> "CLOCK_PING"
        CLOCK_DONE -> "CLOCK_DONE"
        STATUS -> "STATUS"
        STILL -> "STILL"
        CONFIG -> "CONFIG"
        COMMAND -> "COMMAND"
        END, HOST_END -> "END"
        CLOCK_PONG -> "CLOCK_PONG"
        KEY_FRAME -> "KEY_FRAME"
        RESULT -> "RESULT"
        CLOUD -> "CLOUD"
        STILL_REQUEST -> "STILL_REQUEST"
        COMMAND_ANSWER -> "COMMAND_ANSWER"
        MESSAGES -> "MESSAGES"
        CALIBRATION -> "CALIBRATION"
        HOST_STATUS -> "HOST_STATUS"
        POSE -> "POSE"
        ROOM -> "ROOM"
        PICTURE -> "PICTURE"
        else -> "type $type"
    }

    // ── HELLO ────────────────────────────────────────────────────────────────

    /** A `stream_id`: 12 lower-case hex digits. */
    fun validStreamId(s: String): Boolean = s.length == 12 && s.all { it in '0'..'9' || it in 'a'..'f' }

    /** A still's `id` or a capture's name: a letter or digit, then up to 79 of `A-Z a-z 0-9 _ -`. */
    fun validId(s: String): Boolean {
        fun alnum(c: Char) = c in 'a'..'z' || c in 'A'..'Z' || c in '0'..'9'
        return s.length in 1..80 && alnum(s[0]) && s.drop(1).all { alnum(it) || it == '_' || it == '-' }
    }

    /** A new `stream_id` for a phone-led stream, or a hosted one. */
    fun newStreamId(random: java.util.Random = SecureRandom()): String {
        val b = ByteArray(6)
        random.nextBytes(b)
        return b.joinToString("") { "%02x".format(it) }
    }

    /**
     * The phone's `HELLO`: what `docs/STREAM.md` lists beyond `schema`,
     * `role`, `stream_id`, `app`, `app_version` and `accepts` (`device`,
     * `video`, `clocks`, `camera`, `imu`, `engine_camera`, `calibration`) comes
     * in [extra].
     */
    fun phoneHello(streamId: String, appVersion: String, accepts: List<Int> = PHONE_ACCEPTS, extra: JSONObject = JSONObject()): String {
        val o = JSONObject().put("schema", SCHEMA).put("role", StreamSide.PHONE.role).put("stream_id", streamId)
            .put("app", "easyscanner").put("app_version", appVersion).put("accepts", JSONArray(accepts))
        for (k in extra.keys()) o.put(k, extra.get(k))
        return o.toString()
    }

    /** A refusal: `schema`, `role` and `refused`, all a refusing side says before it closes. */
    fun refusal(side: StreamSide, why: String): String =
        JSONObject().put("schema", SCHEMA).put("role", side.role).put("refused", why).toString()

    /**
     * The other side's `HELLO` [text], from [from]. [StreamRefused] when it
     * is a refusal; [StreamRefusal] when this side refuses it: another
     * `schema`, the wrong `role`, a `stream_id` that is not 12 lower-case
     * hex digits or not [streamId] when that is given, an `accepts` that is
     * not a list of types. `accepts` left out is the required types alone.
     */
    fun checkHello(text: String, from: StreamSide, streamId: String?): StreamHello {
        val o = try {
            JSONObject(text)
        } catch (e: JSONException) {
            throw StreamRefusal("a HELLO that is not a JSON object")
        }
        if (o.has("refused") && !o.isNull("refused")) throw StreamRefused(o.optString("refused"))
        when (val schema = o.opt("schema")) {
            SCHEMA -> {}
            is String -> throw StreamRefusal("schema $schema is unknown; this side speaks $SCHEMA")
            else -> throw StreamRefusal("a HELLO without a schema; this side speaks $SCHEMA")
        }
        if (o.opt("role") != from.role) throw StreamRefusal("the HELLO's role is ${o.opt("role")}, not ${from.role}")
        val id = o.opt("stream_id") as? String
        if (id == null || !validStreamId(id)) throw StreamRefusal("stream_id ${o.opt("stream_id")} is not 12 lower-case hex digits")
        if (streamId != null && id != streamId) throw StreamRefusal("stream_id $id is another stream's; this one is $streamId")
        val accepts = HashSet<Int>()
        if (o.has("accepts")) {
            val a = o.opt("accepts") as? JSONArray ?: throw StreamRefusal("accepts is ${o.opt("accepts")}, not a list of message types")
            for (i in 0 until a.length()) {
                val v = a.opt(i)
                val t = when (v) {
                    is Int -> v
                    is Long -> if (v in 0L..255L) v.toInt() else -1
                    else -> -1
                }
                if (t !in 0..255) throw StreamRefusal("accepts holds $v, not a message type")
                accepts += t
            }
        }
        return StreamHello(text, from, id, accepts)
    }
}

/**
 * The messages one side sends, read from [input] one at a time. A message
 * of a type this version does not know, or not one [from] sends, is skipped
 * by its length. Not thread-safe: one reading thread.
 */
class StreamReader(private val input: InputStream, val from: StreamSide) {
    private val head = ByteArray(StreamProtocol.HEAD_BYTES)
    private val scrap = ByteArray(8192)

    /** Messages skipped so far. */
    var skipped = 0L
        private set

    /** Bytes read so far. */
    var bytes = 0L
        private set

    /**
     * The next message [from] sends that this version knows; null when the
     * connection ended between two messages. A `length` of 0, or over the
     * limit of its type (checked before the payload is waited for), and a
     * payload [StreamProtocol.decode] refuses throw
     * [StreamProtocolException]; the end inside a message is an
     * [EOFException]. [maxLength]: no message longer than this, whatever
     * its type (the first one, [StreamProtocol.MAX_HELLO_LENGTH]).
     */
    fun next(maxLength: Int = Int.MAX_VALUE): StreamMessage? {
        while (true) {
            val got = readFully(head, 0, 4)
            if (got == 0) return null
            if (got < 4) throw EOFException("the connection ended inside a message")
            val length = ByteBuffer.wrap(head).order(ByteOrder.LITTLE_ENDIAN).getInt(0).toLong() and 0xFFFF_FFFFL
            if (length == 0L) throw StreamProtocolException("a message of length 0")
            val most = minOf(StreamProtocol.MAX_STILL_LENGTH, maxLength)
            if (length > most) throw StreamProtocolException("a message of length $length, over $most")
            if (readFully(head, 4, 1) < 1) throw EOFException("the connection ended inside a message")
            val type = head[4].toInt() and 0xFF
            val ours = from.sends(type)
            val limit = minOf(if (ours) StreamProtocol.maxLength(type) else StreamProtocol.MAX_LENGTH, maxLength)
            if (length > limit) throw StreamProtocolException("a message of type $type and length $length, over $limit")
            bytes += 4 + length
            val n = (length - 1).toInt()
            if (!ours || !StreamProtocol.known(type)) {
                skip(n)
                skipped++
                continue
            }
            val payload = ByteArray(n)
            if (readFully(payload, 0, n) < n) throw EOFException("the connection ended inside a message")
            StreamProtocol.decode(type, payload)?.let { return it }
            skipped++
        }
    }

    private fun skip(n: Int) {
        var left = n
        while (left > 0) {
            val k = minOf(left, scrap.size)
            if (readFully(scrap, 0, k) < k) throw EOFException("the connection ended inside a message")
            left -= k
        }
    }

    /** Reads until [len] bytes are in or the stream ends; how many came. */
    private fun readFully(b: ByteArray, off: Int, len: Int): Int {
        var got = 0
        while (got < len) {
            val n = input.read(b, off + got, len - got)
            if (n < 0) break
            got += n
        }
        return got
    }
}

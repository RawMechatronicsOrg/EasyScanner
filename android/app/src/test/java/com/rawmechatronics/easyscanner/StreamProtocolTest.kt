package com.rawmechatronics.easyscanner

import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.EOFException
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * `easyscanner.stream.v1` (`docs/STREAM.md`): every message of both
 * directions written and read back, the framing's limits, what a reader
 * skips and what it refuses, and the `HELLO`s.
 */
class StreamProtocolTest {
    private val t = 218_388_412_345_678L

    private fun payload(bytes: ByteArray) = bytes.copyOfRange(StreamProtocol.HEAD_BYTES, bytes.size)

    /** Written, read back, written again: the same bytes. */
    private fun roundTrip(m: StreamMessage): StreamMessage {
        val bytes = StreamProtocol.encode(m)
        assertEquals(bytes.size - 4, ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).int)
        assertEquals(m.type, bytes[4].toInt() and 0xFF)
        val back = StreamProtocol.decode(m.type, payload(bytes))!!
        assertArrayEquals(bytes, StreamProtocol.encode(back))
        return back
    }

    private fun refused(type: Int, payload: ByteArray) {
        try {
            StreamProtocol.decode(type, payload)
            fail("type $type, ${payload.size} bytes: taken")
        } catch (_: StreamProtocolException) {
        }
    }

    private fun le(n: Int, fill: (ByteBuffer) -> Unit): ByteArray =
        ByteBuffer.allocate(n).order(ByteOrder.LITTLE_ENDIAN).also(fill).array()

    @Test
    fun everyMessageGoesOutAndComesBack() {
        for (type in listOf(1, 7, 9, 10, 11, 64, 69, 70, 71, 72, 73, 74)) {
            val back = roundTrip(StreamMessage.Json(type, """{"k":"µ","n":1}""")) as StreamMessage.Json
            assertEquals("µ", back.obj().getString("k"))
        }
        val f = roundTrip(StreamMessage.Frame(t / 1000, 1, """{"ts_ns":$t,"frame_number":1}""", byteArrayOf(0, 0, 0, 1, 0x26))) as StreamMessage.Frame
        assertTrue(f.key)
        assertEquals(t / 1000, f.ptsUs)
        assertArrayEquals(byteArrayOf(0, 0, 0, 1, 0x26), f.accessUnit)
        roundTrip(StreamMessage.CodecConfig(byteArrayOf(0, 0, 0, 1, 0x40)))
        roundTrip(StreamMessage.CodecConfig(ByteArray(0)))
        val imu = roundTrip(StreamMessage.Imu(longArrayOf(-2L, Long.MAX_VALUE), intArrayOf(4, -1), floatArrayOf(0.5f, -0.25f, Float.NaN, 1f, 2f, 3f))) as StreamMessage.Imu
        assertEquals(2, imu.count)
        assertEquals(-1, imu.kind[1])
        assertEquals(Float.NaN.toRawBits(), imu.xyz[2].toRawBits())
        val ping = roundTrip(StreamMessage.ClockPing(0xFFFF_FFFFL, t)) as StreamMessage.ClockPing
        assertEquals(0xFFFF_FFFFL, ping.seq)
        val done = roundTrip(StreamMessage.ClockDone(3, 1, 2, 3, 4, 0xDEAD_BEEFL)) as StreamMessage.ClockDone
        assertEquals(0xDEAD_BEEFL, done.boot)
        assertEquals(4L, done.t4Ns)
        roundTrip(StreamMessage.Still("""{"id":"p1","error":null}""", byteArrayOf(-1, -40, -1, -39)))
        roundTrip(StreamMessage.Still("""{"id":"p1","error":"busy"}""", ByteArray(0)))
        val pong = roundTrip(StreamMessage.ClockPong(1, -1, 5, 6, 0xFFFF_FFFFL)) as StreamMessage.ClockPong
        assertEquals(0xFFFF_FFFFL, pong.boot)
        assertEquals(StreamMessage.KeyFrame, roundTrip(StreamMessage.KeyFrame))
        val r = roundTrip(StreamMessage.Result(t, 2, floatArrayOf(1f, Float.NaN, -0f))) as StreamMessage.Result
        assertEquals(2, r.headerLen)
        assertEquals((-0f).toRawBits(), r.floats[2].toRawBits())
        roundTrip(StreamMessage.Result(t, 0, FloatArray(0)))
        val c = roundTrip(StreamMessage.Cloud(t, floatArrayOf(1f, 2f, 3f), byteArrayOf(3))) as StreamMessage.Cloud
        assertEquals(1, c.count)
        assertEquals(3.toByte(), c.levels[0])
        roundTrip(StreamMessage.Cloud(t, FloatArray(0), ByteArray(0)))
        val p = roundTrip(
            StreamMessage.Pose(
                t, 5, 4_294_967_295L, 3, floatArrayOf(1f, 0f, -0f, Float.NaN), floatArrayOf(1f, 2f, 3f), FloatArray(3), FloatArray(3), 9f,
                1440, 1080, FloatArray(4), FloatArray(5), FloatArray(4), 21.5f,
            ),
        ) as StreamMessage.Pose
        assertTrue(p.room == 4_294_967_295L && p.known && p.hasGyro && p.gyroMs == 21.5f)
        val room = roundTrip(
            StreamMessage.Room(7, .27f, .02f, listOf(StreamMessage.Piece(-1, floatArrayOf(1f, -2f, .5f), ByteArray(16) { it.toByte() }), StreamMessage.Piece(9, FloatArray(3), ByteArray(0)))),
        ) as StreamMessage.Room
        assertEquals(listOf(-1 to 2, 9 to 0), room.pieces.map { it.number to it.count })
        roundTrip(StreamMessage.Room(7, .27f, .02f, emptyList()))
        val film = roundTrip(StreamMessage.Picture(1, 4_294_967_295L, t, 7, floatArrayOf(1f, 0f, 0f, 0f), floatArrayOf(1f, 2f, 3f), 1152, 864, FloatArray(4), .25f, byteArrayOf(0, 0, 1, 0x65))) as StreamMessage.Picture
        assertTrue(film.key && film.number == 4_294_967_295L && film.data.size == 4)
        roundTrip(StreamMessage.Picture(0, 1, t, 7, FloatArray(4), FloatArray(3), 1, 1, FloatArray(4), 1f, ByteArray(0)))
    }

    @Test
    fun theRequiredTypesAreTheSpecs() {
        assertEquals(listOf(1, 2, 3, 4, 5, 6, 7, 11, 64, 65, 66, 74), (0..255).filter { StreamProtocol.isRequired(it) })
        assertEquals((1..11).toList() + (64..77).toList(), (0..255).filter { StreamProtocol.known(it) })
        assertTrue(StreamSide.PHONE.sends(1) && StreamSide.PHONE.sends(63) && !StreamSide.PHONE.sends(64))
        assertTrue(StreamSide.HOST.sends(64) && StreamSide.HOST.sends(127) && !StreamSide.HOST.sends(128) && !StreamSide.HOST.sends(11))
        for (type in listOf(0, 12, 13, 63, 78, 127, 128, 255)) assertNull(StreamProtocol.decode(type, ByteArray(3)))
    }

    @Test
    fun aPayloadShorterThanItsFieldsIsRefused() {
        for ((type, n) in listOf(2 to 16, 5 to 12, 6 to 40, 8 to 4, 65 to 32, 67 to 12, 68 to 12, 75 to 140, 76 to 16, 77 to 80)) refused(type, ByteArray(n - 1))
    }

    @Test
    fun theClockMessagesMayGrowAtTheirEnd() {
        val done = payload(StreamProtocol.encode(StreamMessage.ClockDone(1, 2, 3, 4, 5, 6))) + ByteArray(8) { 9 }
        val d = StreamProtocol.decode(StreamProtocol.CLOCK_DONE, done) as StreamMessage.ClockDone
        assertEquals(5L, d.t4Ns)
        assertEquals(6L, d.boot)
        val p = StreamProtocol.decode(StreamProtocol.CLOCK_PING, payload(StreamProtocol.clockPing(1, 2)) + byteArrayOf(7)) as StreamMessage.ClockPing
        assertEquals(2L, p.t1Ns)
        // a key frame with bytes in it is still one
        assertEquals(StreamMessage.KeyFrame, StreamProtocol.decode(StreamProtocol.KEY_FRAME, byteArrayOf(1, 2)))
    }

    @Test
    fun jsonPayloadsAreOneObjectInUtf8() {
        val bad = listOf("[]", "1", "\"x\"", "null", "", "{", "{} {}").map { it.toByteArray() } +
            listOf(byteArrayOf(0xEF.toByte(), 0xBB.toByte(), 0xBF.toByte(), '{'.code.toByte(), '}'.code.toByte()), byteArrayOf('{'.code.toByte(), '"'.code.toByte(), 0xFF.toByte(), '"'.code.toByte(), ':'.code.toByte(), '1'.code.toByte(), '}'.code.toByte()))
        for (b in bad) refused(StreamProtocol.STATUS, b)
        // the text is kept as it came, spaces and key order included
        val j = StreamProtocol.decode(StreamProtocol.STATUS, """{"b": 1,  "a": 2}""".toByteArray()) as StreamMessage.Json
        assertEquals("""{"b": 1,  "a": 2}""", j.text)
        StreamProtocol.decode(StreamProtocol.STATUS, " {} ".toByteArray())
    }

    @Test
    fun aFrameNeedsItsRecordAndItsTime() {
        refused(StreamProtocol.FRAME, le(16 + 11) { it.putLong(1).putInt(1).putInt(20).put("""{"ts_ns":1}""".toByteArray()) })
        for (record in listOf("""{"ts_ns":1.5}""", """{"ts_ns":"1"}""", "{}", "[1]")) {
            val r = record.toByteArray()
            refused(StreamProtocol.FRAME, le(16 + r.size) { it.putLong(1).putInt(0).putInt(r.size).put(r) })
        }
        try {
            StreamProtocol.encode(StreamMessage.Frame(0, 0, "{}", ByteArray(0)))
            fail("a frame of one's own without ts_ns is not sent")
        } catch (_: IllegalArgumentException) {
        }
        // the record's length is a u32: past Int it is still a length the payload does not hold
        refused(StreamProtocol.FRAME, le(16) { it.putLong(1).putInt(0).putInt(-1) })
    }

    @Test
    fun countsThePayloadDoesNotHoldAreRefused() {
        refused(StreamProtocol.RESULT, le(12 + 8) { it.putLong(1).putInt(3) })
        refused(StreamProtocol.RESULT, le(12 + 10) { it.putLong(1).putInt(0) })
        refused(StreamProtocol.RESULT, le(12) { it.putLong(1).putInt(-1) })
        refused(StreamProtocol.CLOUD, le(12 + 15) { it.putLong(1).putInt(1) })
        refused(StreamProtocol.CLOUD, le(12 + 32) { it.putLong(1).putInt(1) })
        refused(StreamProtocol.CLOUD, le(12) { it.putLong(1).putInt(-1) })
        refused(StreamProtocol.STILL, le(4 + 2) { it.putInt(50).put("{}".toByteArray()) })
        refused(StreamProtocol.IMU, ByteArray(25))
        refused(StreamProtocol.IMU, ByteArray(23))
        try {
            StreamProtocol.encode(StreamMessage.Result(0, 3, FloatArray(1)))
            fail("a result shorter than its header is not sent")
        } catch (_: IllegalArgumentException) {
        }
    }

    private fun head(length: Long, type: Int): ByteArray = le(5) { it.putInt(length.toInt()).put(type.toByte()) }

    private fun read(bytes: ByteArray, from: StreamSide) = StreamReader(ByteArrayInputStream(bytes), from).next()

    @Test
    fun lengthsPastTheLimitsAreRefusedBeforeThePayload() {
        fun refusedOnLength(b: ByteArray, from: StreamSide) = try {
            read(b, from)
            false
        } catch (_: EOFException) {
            false
        } catch (_: StreamProtocolException) {
            true
        }
        assertTrue(refusedOnLength(ByteArray(4), StreamSide.PHONE))
        assertTrue(refusedOnLength(head(StreamProtocol.MAX_LENGTH + 1L, StreamProtocol.FRAME), StreamSide.PHONE))
        assertTrue("a type it skips is limited too", refusedOnLength(head(StreamProtocol.MAX_LENGTH + 1L, 12), StreamSide.PHONE))
        assertTrue(refusedOnLength(head(StreamProtocol.MAX_STILL_LENGTH + 1L, StreamProtocol.STILL), StreamSide.PHONE))
        assertTrue(refusedOnLength(head(0xFFFF_FFFFL, StreamProtocol.STILL), StreamSide.PHONE))
        // a STILL may be longer than 16 MiB: the reader waits for its payload
        assertFalse(refusedOnLength(head(StreamProtocol.MAX_LENGTH + 1L, StreamProtocol.STILL), StreamSide.PHONE))
        assertFalse(refusedOnLength(head(StreamProtocol.MAX_STILL_LENGTH.toLong(), StreamProtocol.STILL), StreamSide.PHONE))
        // type 8 from a host is no STILL
        assertTrue(refusedOnLength(head(StreamProtocol.MAX_LENGTH + 1L, StreamProtocol.STILL), StreamSide.HOST))
        assertFalse(refusedOnLength(head(StreamProtocol.MAX_LENGTH.toLong(), StreamProtocol.FRAME), StreamSide.PHONE))
    }

    @Test
    fun aMessageTooLongToReadIsNotWritten() {
        try {
            StreamProtocol.encode(StreamMessage.CodecConfig(ByteArray(StreamProtocol.MAX_LENGTH)))
            fail("over 16 MiB")
        } catch (_: IllegalArgumentException) {
        }
        assertEquals(StreamProtocol.MAX_LENGTH + 4, StreamProtocol.encode(StreamMessage.CodecConfig(ByteArray(StreamProtocol.MAX_LENGTH - 1))).size)
        StreamProtocol.encode(StreamMessage.Still("{}", ByteArray(StreamProtocol.MAX_LENGTH + 10)))
    }

    @Test
    fun theEndInsideAMessageIsAnErrorAndBetweenTwoAClean() {
        val end = StreamProtocol.json(StreamProtocol.END, """{"reason":"x"}""")
        for (cut in listOf(1, 3, 4, 5, 10)) {
            try {
                read(end.copyOf(cut), StreamSide.PHONE)
                fail("cut at $cut")
            } catch (_: EOFException) {
            }
        }
        val r = StreamReader(ByteArrayInputStream(end + end), StreamSide.PHONE)
        assertEquals(StreamProtocol.END, r.next()!!.type)
        assertEquals(StreamProtocol.END, r.next()!!.type)
        assertNull(r.next())
        assertEquals(2L * end.size, r.bytes)
    }

    @Test
    fun typesTheReaderDoesNotReadAreSkippedByTheirLength() {
        val b = head(4, 12) + byteArrayOf(1, 2, 3) + head(1, 200) + StreamProtocol.encode(StreamMessage.KeyFrame) +
            StreamProtocol.encode(StreamMessage.Result(1, 0, FloatArray(0))) + StreamProtocol.json(StreamProtocol.END, "{}")
        val phone = StreamReader(ByteArrayInputStream(b), StreamSide.PHONE)
        assertEquals(StreamProtocol.END, phone.next()!!.type)
        assertEquals(4L, phone.skipped)
        val host = StreamReader(ByteArrayInputStream(b), StreamSide.HOST)
        assertEquals(StreamMessage.KeyFrame, host.next())
        assertTrue(host.next() is StreamMessage.Result)
        assertNull(host.next())
        assertEquals(3L, host.skipped)
    }

    @Test
    fun aPingIsStampedAsItGoes() {
        val ping = StreamProtocol.clockPing(0xFFFF_FFFEL)
        StreamProtocol.stampPing(ping, t)
        val p = StreamProtocol.decode(StreamProtocol.CLOCK_PING, payload(ping)) as StreamMessage.ClockPing
        assertEquals(t, p.t1Ns)
        assertEquals(0xFFFF_FFFEL, p.seq)
        assertEquals(0xFFFF_FFFEL, StreamProtocol.pingSeq(ping))
        val f = StreamProtocol.frame(1, 0, """{"ts_ns":1}""", ByteBuffer.wrap(byteArrayOf(9, 9, 9), 1, 2))
        assertArrayEquals(byteArrayOf(9, 9), (StreamProtocol.decode(StreamProtocol.FRAME, payload(f)) as StreamMessage.Frame).accessUnit)
    }

    @Test
    fun aFramesSentTimeIsStampedAsItGoesWhereItsRecordHasRoom() {
        val record = StreamProtocol.phoneTimes("""{"ts_ns":1,"physical_id":"a:b"}""", 218_000_000_100_000L, 218_000_000_200_000L, 218_000_000_300_000L)
        val f = StreamProtocol.frame(1, 0, record, ByteBuffer.wrap(byteArrayOf(9, 9)))
        // unstamped it reads as null
        assertTrue(JSONObject((StreamProtocol.decode(StreamProtocol.FRAME, payload(f)) as StreamMessage.Frame).record).isNull("sent_ns"))
        assertTrue(StreamProtocol.stampSent(f, 218_000_000_400_000L))
        val m = StreamProtocol.decode(StreamProtocol.FRAME, payload(f)) as StreamMessage.Frame
        assertEquals(record.length, m.record.length)
        val o = JSONObject(m.record)
        assertEquals(218_000_000_400_000L, o.getLong("sent_ns"))
        assertEquals(218_000_000_300_000L, o.getLong("queued_ns"))
        assertEquals("a:b", o.getString("physical_id"))
        assertArrayEquals(byteArrayOf(9, 9), m.accessUnit)
        // a shorter time leaves blanks before it; one longer than the room, null
        assertTrue(StreamProtocol.stampSent(f, 7L))
        assertEquals(7L, JSONObject((StreamProtocol.decode(StreamProtocol.FRAME, payload(f)) as StreamMessage.Frame).record).getLong("sent_ns"))
        assertTrue(StreamProtocol.stampSent(f, Long.MAX_VALUE))
        assertTrue(JSONObject((StreamProtocol.decode(StreamProtocol.FRAME, payload(f)) as StreamMessage.Frame).record).isNull("sent_ns"))
        // a record without the room, and other messages, are left as they are
        val plain = StreamProtocol.frame(1, 0, """{"ts_ns":1,"x":5}""", ByteBuffer.wrap(byteArrayOf(9)))
        val copy = plain.copyOf()
        assertFalse(StreamProtocol.stampSent(plain, 5L))
        assertArrayEquals(copy, plain)
        assertFalse(StreamProtocol.stampSent(StreamProtocol.clockPing(1), 5L))
    }

    @Test
    fun aGoodHelloIsTakenWithWhatItAccepts() {
        val id = "5f1c2a9e0b7d"
        val host = JSONObject().put("schema", StreamProtocol.SCHEMA).put("role", "host").put("stream_id", id)
            .put("accepts", org.json.JSONArray(listOf(1, 2, 3, 8)))
        val h = StreamProtocol.checkHello(host.toString(), StreamSide.HOST, id)
        assertEquals(setOf(1, 2, 3, 8), h.accepts)
        assertTrue(h.mayReceive(8) && h.mayReceive(11) && !h.mayReceive(9))
        host.remove("accepts")
        val bare = StreamProtocol.checkHello(host.toString(), StreamSide.HOST, null)
        assertTrue(bare.mayReceive(5) && !bare.mayReceive(8))
        val phone = StreamProtocol.checkHello(StreamProtocol.phoneHello(id, "0.7.0"), StreamSide.PHONE, null)
        assertEquals((64..77).toSet(), phone.accepts)
        assertEquals("easyscanner", phone.obj().getString("app"))
    }

    @Test
    fun aWrongHelloIsRefusedAndARefusalReadAsOne() {
        val id = "5f1c2a9e0b7d"
        fun hello(key: String, v: Any?) = JSONObject(StreamProtocol.phoneHello(id, "1")).put("role", "host").put(key, v ?: JSONObject.NULL).toString()
        for ((key, v) in listOf(
            "schema" to "easyscanner.stream.v2", "schema" to null, "role" to "phone", "stream_id" to "aaaaaaaaaaaa",
            "stream_id" to "5F1C2A9E0B7D", "stream_id" to 5, "accepts" to org.json.JSONArray(listOf(64, 256)),
            "accepts" to org.json.JSONArray(listOf(-1)), "accepts" to "64", "accepts" to org.json.JSONArray(listOf(1.5)),
        )) {
            try {
                StreamProtocol.checkHello(hello(key, v), StreamSide.HOST, id)
                fail("$key $v taken")
            } catch (_: StreamRefusal) {
            }
        }
        try {
            StreamProtocol.checkHello(StreamProtocol.refusal(StreamSide.HOST, "busy"), StreamSide.HOST, id)
            fail("a refusal taken")
        } catch (e: StreamRefused) {
            assertEquals("busy", e.message)
        }
    }

    @Test
    fun ids() {
        assertTrue(StreamProtocol.validId("p0007") && StreamProtocol.validId("0") && StreamProtocol.validId("a" + "_".repeat(79)))
        assertFalse(StreamProtocol.validId("") || StreamProtocol.validId("_a") || StreamProtocol.validId("a b") || StreamProtocol.validId("a".repeat(81)) || StreamProtocol.validId("é"))
        assertTrue(StreamProtocol.validStreamId("5f1c2a9e0b7d"))
        assertFalse(StreamProtocol.validStreamId("5F1C2A9E0B7D") || StreamProtocol.validStreamId("5f1c2a9e0b7") || StreamProtocol.validStreamId("5f1c2a9e0b7g"))
        val a = StreamProtocol.newStreamId()
        assertTrue(a, StreamProtocol.validStreamId(a))
        val zeros = object : java.util.Random() {
            override fun nextBytes(bytes: ByteArray) = bytes.fill(0)
        }
        assertEquals("000000000000", StreamProtocol.newStreamId(zeros))
    }
}

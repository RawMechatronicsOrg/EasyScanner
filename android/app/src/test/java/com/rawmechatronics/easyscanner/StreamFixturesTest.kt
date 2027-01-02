package com.rawmechatronics.easyscanner

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.EOFException
import java.io.File

/**
 * The golden messages of `resources/stream/`, written with Python's
 * `struct` from `docs/STREAM.md` alone (`android/tools/stream_fixtures.py`).
 * The Rust crate's tests read the same files (`core/stream/tests/fixtures.rs`):
 * one format on both sides. Each valid message is read with its fields
 * checked and written again byte for byte; each refusal is refused.
 */
class StreamFixturesTest {
    private val tFrame = 218_388_412_345_678L
    private val t1 = 218_388_400_000_000L
    private val t2 = 123_456_789_012L
    private val t3 = 123_456_789_410L
    private val t4 = 218_388_408_120_000L
    private val boot = 3_735_928_559L
    private val id = "5f1c2a9e0b7d"

    private val valid = listOf(
        "01_hello.bin" to 1, "02_frame.bin" to 2, "03_codec_config.bin" to 3, "04_imu.bin" to 4, "05_clock_ping.bin" to 5,
        "06_clock_done.bin" to 6, "07_status.bin" to 7, "08_still.bin" to 8, "09_config.bin" to 9, "10_command.bin" to 10,
        "11_end.bin" to 11, "64_hello.bin" to 64, "65_clock_pong.bin" to 65, "66_key_frame.bin" to 66, "67_result.bin" to 67,
        "68_cloud.bin" to 68, "69_still_request.bin" to 69, "70_command_answer.bin" to 70, "71_messages.bin" to 71,
        "72_calibration.bin" to 72, "73_host_status.bin" to 73, "74_end.bin" to 74,
        "75_pose.bin" to 75, "76_room.bin" to 76, "77_picture.bin" to 77,
    )
    private val sequences = listOf("seq_skip_unknown.bin", "seq_grown_clock_pong.bin", "seq_grown_pose.bin", "seq_grown_picture.bin")
    private val bad = listOf(
        "bad_length_zero.bin", "bad_length_over.bin", "bad_still_over.bin", "bad_imu_partial.bin", "bad_clock_ping_short.bin",
        "bad_clock_done_short.bin", "bad_clock_pong_short.bin", "bad_frame_short.bin", "bad_frame_record_overrun.bin",
        "bad_frame_no_ts.bin", "bad_json_array.bin", "bad_json_bom.bin", "bad_json_utf8.bin", "bad_json_broken.bin",
        "bad_still_short.bin", "bad_still_json_overrun.bin", "bad_result_short.bin", "bad_result_header.bin",
        "bad_result_ragged.bin", "bad_cloud_count.bin", "bad_cloud_short.bin", "bad_truncated.bin",
        "bad_pose_short.bin", "bad_room_short.bin", "bad_room_dots.bin", "bad_room_after.bin",
        "bad_picture_short.bin", "bad_picture_head.bin", "bad_picture_head_long.bin",
    )

    private fun bytes(name: String): ByteArray = javaClass.getResourceAsStream("/stream/$name")!!.use { it.readBytes() }

    /** The side that sends a file's first message, by its type. */
    private fun sender(b: ByteArray) = if (b.size > 4 && (b[4].toInt() and 0xFF) >= 64) StreamSide.HOST else StreamSide.PHONE

    /** The one message in [name], checked to be written back byte for byte. */
    private fun golden(name: String): StreamMessage {
        val b = bytes(name)
        val r = StreamReader(ByteArrayInputStream(b), sender(b))
        val m = r.next() ?: throw AssertionError("$name: empty")
        assertNull("$name: one message", r.next())
        assertArrayEquals("$name: written again byte for byte", b, StreamProtocol.encode(m))
        return m
    }

    private inline fun <reified T : StreamMessage> golden(name: String, type: Int): T {
        val m = golden(name)
        assertEquals(name, type, m.type)
        return m as T
    }

    @Test
    fun everyFileIsKnown() {
        val folder = File(javaClass.getResource("/stream/01_hello.bin")!!.toURI()).parentFile!!
        val onDisk = folder.list()!!.filter { it.endsWith(".bin") }.toSortedSet()
        assertEquals((valid.map { it.first } + sequences + bad).toSortedSet(), onDisk)
    }

    @Test
    fun everyTypeHasAGoldenMessageThatGoesBackByteForByte() {
        for ((name, type) in valid) assertEquals(name, type, golden(name).type)
    }

    @Test
    fun thePhonesMessagesHoldTheContractsValues() {
        val hello = golden<StreamMessage.Json>("01_hello.bin", 1)
        val h = StreamProtocol.checkHello(hello.text, StreamSide.PHONE, id)
        assertEquals((64..77).toSet(), h.accepts)
        assertEquals("0.7.0", h.obj().getString("app_version"))

        val f = golden<StreamMessage.Frame>("02_frame.bin", 2)
        assertEquals(218_388_412_345L, f.ptsUs)
        assertTrue(f.key)
        assertEquals(tFrame, StreamProtocol.frameTime(f.record))
        assertEquals("""{"ts_ns":218388412345678,"frame_number":4411,"exposure_ns":4000000,"iso":200}""", f.record)
        assertArrayEquals(byteArrayOf(0, 0, 0, 1, 0x26, 0x01, 0xAF.toByte(), 0x09, 0x40, 0x8A.toByte()), f.accessUnit)

        val c = golden<StreamMessage.CodecConfig>("03_codec_config.bin", 3)
        assertEquals(24, c.data.size)
        assertArrayEquals(byteArrayOf(0, 0, 0, 1, 0x40, 0x01), c.data.copyOf(6))

        val imu = golden<StreamMessage.Imu>("04_imu.bin", 4)
        assertArrayEquals(longArrayOf(1_000_000_000L, 1_002_500_000L), imu.tNs)
        assertArrayEquals(intArrayOf(1, 2), imu.kind)
        assertArrayEquals(floatArrayOf(0.5f, -0.25f, 1.0f, 0.0f, 9.75f, -0.125f), imu.xyz, 0f)

        val ping = golden<StreamMessage.ClockPing>("05_clock_ping.bin", 5)
        assertEquals(7L to t1, ping.seq to ping.t1Ns)
        val done = golden<StreamMessage.ClockDone>("06_clock_done.bin", 6)
        assertEquals(listOf(7L, t1, t2, t3, t4, boot), listOf(done.seq, done.t1Ns, done.t2Us, done.t3Us, done.t4Ns, done.boot))

        val status = golden<StreamMessage.Json>("07_status.bin", 7).obj()
        assertEquals(298, status.getInt("frames_sent"))
        assertEquals(33.5, status.getDouble("queue_ms"), 0.0)
        assertTrue(status.isNull("result_latency_ms"))

        val still = golden<StreamMessage.Still>("08_still.bin", 8)
        val meta = org.json.JSONObject(still.json)
        assertEquals("p0007", meta.getString("id"))
        assertEquals(tFrame, meta.getLong("ts_ns"))
        assertTrue(meta.isNull("error"))
        assertArrayEquals(byteArrayOf(-1, -40, -1, -39), still.jpeg)

        assertEquals("""{"camera":{"id":"0"}}""", golden<StreamMessage.Json>("09_config.bin", 9).text)
        val command = golden<StreamMessage.Json>("10_command.bin", 10).obj()
        assertEquals(12 to 8, command.getInt("seq") to command.getInt("code"))
        assertTrue(command.isNull("arg"))
        assertEquals("user", golden<StreamMessage.Json>("11_end.bin", 11).obj().getString("reason"))
    }

    @Test
    fun theHostsMessagesHoldTheContractsValues() {
        val hello = golden<StreamMessage.Json>("64_hello.bin", 64)
        val h = StreamProtocol.checkHello(hello.text, StreamSide.HOST, id)
        assertEquals((1..11).toSet(), h.accepts)
        assertEquals(boot, h.obj().getJSONObject("clock").getLong("boot"))
        assertEquals(78, h.obj().getJSONObject("engine").getInt("frame_out_header"))

        val pong = golden<StreamMessage.ClockPong>("65_clock_pong.bin", 65)
        assertEquals(listOf(7L, t1, t2, t3, boot), listOf(pong.seq, pong.t1Ns, pong.t2Us, pong.t3Us, pong.boot))
        assertEquals(StreamMessage.KeyFrame, golden("66_key_frame.bin"))

        val r = golden<StreamMessage.Result>("67_result.bin", 67)
        assertEquals(tFrame, r.tsNs)
        assertEquals(3, r.headerLen)
        assertEquals(listOf(640f.toRawBits(), 480f.toRawBits(), 0x7FC0_0000, 1f.toRawBits(), 2.5f.toRawBits()), r.floats.map { it.toRawBits() })

        val cloud = golden<StreamMessage.Cloud>("68_cloud.bin", 68)
        assertEquals(tFrame, cloud.tsNs)
        assertArrayEquals(floatArrayOf(1f, -2f, 300.5f, 0f, 0f, -0.125f), cloud.xyz, 0f)
        assertArrayEquals(byteArrayOf(1, 3), cloud.levels)

        val request = golden<StreamMessage.Json>("69_still_request.bin", 69).obj()
        assertTrue(StreamProtocol.validId(request.getString("id")))
        assertEquals(3, request.getJSONObject("meta").getInt("pose"))
        assertEquals("scanning", golden<StreamMessage.Json>("70_command_answer.bin", 70).obj().getString("answer"))
        assertEquals("±2 µs", golden<StreamMessage.Json>("71_messages.bin", 71).obj().getString("imu"))
        val calibration = golden<StreamMessage.Json>("72_calibration.bin", 72).obj()
        assertTrue(calibration.getString("name") in StreamProtocol.CALIBRATION_FILES)
        assertTrue(calibration.isNull("content"))
        assertTrue(golden<StreamMessage.Json>("73_host_status.bin", 73).obj().getBoolean("writing"))
        assertEquals("done", golden<StreamMessage.Json>("74_end.bin", 74).obj().getString("reason"))

        val p = golden<StreamMessage.Pose>("75_pose.bin", 75)
        assertEquals(tFrame, p.tsNs)
        assertTrue(p.known && p.hasGyro && !p.apart)
        assertEquals(3_000_000_000L to 2L, p.room to p.mended)
        assertArrayEquals(floatArrayOf(.5f, .5f, -.5f, .5f), p.turn, 0f)
        assertArrayEquals(floatArrayOf(1.25f, -2.5f, 1.5f), p.place, 0f)
        assertArrayEquals(floatArrayOf(.25f, 0f, -.125f), p.going, 0f)
        assertArrayEquals(floatArrayOf(0f, .5f, 0f), p.turning, 0f)
        assertEquals(4.5f, p.unsureMm)
        assertEquals(1440 to 1080, p.width to p.height)
        assertArrayEquals(floatArrayOf(1100f, 1100.5f, 719.5f, 539.5f), p.lens, 0f)
        assertArrayEquals(floatArrayOf(.0625f, -.125f, 0f, 0f, .03125f), p.bend, 0f)
        assertArrayEquals(floatArrayOf(0f, .75f, -.75f, 0f), p.gyro, 0f)
        assertEquals(21.5f, p.gyroMs)

        val room = golden<StreamMessage.Room>("76_room.bin", 76)
        assertEquals(listOf(3_000_000_000L, .25f, .0625f, 2), listOf(room.room, room.side, room.apart, room.pieces.size))
        val (a, b) = room.pieces
        assertEquals(listOf(1234, 2, -1, 0), listOf(a.number, a.count, b.number, b.count))
        assertArrayEquals(floatArrayOf(.5f, -1.5f, 2.25f), a.low, 0f)
        assertArrayEquals(byteArrayOf(0, -128, -1, -1, 127, 127, 0x1F, 0xF8.toByte(), 10, 20, 30, 0, 1, 2, 3, 4), a.dots)

        val f = golden<StreamMessage.Picture>("77_picture.bin", 77)
        assertEquals(listOf(true, 41L, tFrame, 3_000_000_000L, 1152, 864, .25f), listOf(f.key, f.number, f.tsNs, f.room, f.width, f.height, f.nearest))
        assertArrayEquals(floatArrayOf(.5f, .5f, -.5f, .5f), f.turn, 0f)
        assertArrayEquals(floatArrayOf(1.25f, -2.5f, 1.5f), f.place, 0f)
        assertArrayEquals(floatArrayOf(900f, 900.5f, 575.5f, 431.5f), f.lens, 0f)
        assertArrayEquals(byteArrayOf(0, 0, 0, 1, 0x67, 0x42, 0xC0.toByte()), f.data)
    }

    @Test
    fun unknownTypesAreSkippedAndGrownClockMessagesRead() {
        val r = StreamReader(ByteArrayInputStream(bytes("seq_skip_unknown.bin")), StreamSide.PHONE)
        val end = r.next() as StreamMessage.Json
        assertEquals(StreamProtocol.END, end.type)
        assertEquals("", end.obj().getString("reason"))
        assertNull(r.next())
        assertEquals("DEPTH, an experiment, a host's RESULT", 3L, r.skipped)

        val grown = bytes("seq_grown_clock_pong.bin")
        val pong = StreamReader(ByteArrayInputStream(grown), StreamSide.HOST).next() as StreamMessage.ClockPong
        assertEquals(listOf(7L, t1, t2, t3, boot), listOf(pong.seq, pong.t1Ns, pong.t2Us, pong.t3Us, pong.boot))
        // written as this version writes it: the fields it knows
        assertArrayEquals(bytes("65_clock_pong.bin"), StreamProtocol.encode(pong))
        assertEquals(bytes("65_clock_pong.bin").size + 4, grown.size)

        val pose = StreamReader(ByteArrayInputStream(bytes("seq_grown_pose.bin")), StreamSide.HOST).next() as StreamMessage.Pose
        assertEquals(listOf(7L, 1L, false), listOf(pose.tsNs, pose.room, pose.known))
        val f = StreamReader(ByteArrayInputStream(bytes("seq_grown_picture.bin")), StreamSide.HOST).next() as StreamMessage.Picture
        assertEquals(listOf(true, 8L, 7L, 1L, listOf<Byte>(0, 0, 1, 0x67)), listOf(f.key, f.number, f.tsNs, f.room, f.data.toList()))
    }

    @Test
    fun everyRefusalIsRefused() {
        for (name in bad) {
            val b = bytes(name)
            try {
                StreamReader(ByteArrayInputStream(b), sender(b)).next()
                fail("$name: taken")
            } catch (e: EOFException) {
                assertEquals("$name ends inside a message", "bad_truncated.bin", name)
            } catch (e: StreamProtocolException) {
                assertTrue("$name: ${e.message}", name != "bad_truncated.bin")
            }
        }
        // the limits are read before the payload: these files are the head alone
        assertEquals(5, bytes("bad_length_over.bin").size)
        assertEquals(StreamProtocol.STILL, bytes("bad_still_over.bin")[4].toInt())
    }
}

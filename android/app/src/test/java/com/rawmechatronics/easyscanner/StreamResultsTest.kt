package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.FrameResult.H
import com.rawmechatronics.easyscanner.FrameResult.Layer
import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * A host's `RESULT` and `CLOUD` as the phone draws them (`docs/STREAM.md`):
 * the header mapped slot by slot whatever the host's `header_len`, the
 * layers as they came up to the first that is not one, the cloud's dots in
 * their levels' colours, how old the drawn results were, and the hosted
 * screen's lines.
 */
class StreamResultsTest {
    /** A host engine's header of [len] slots: slot i holds i + 0.5, the frame 640×480, no events. */
    private fun header(len: Int) = FloatArray(len) { it + 0.5f }.also {
        if (len > H.FRAME_W) it[H.FRAME_W] = 640f
        if (len > H.FRAME_H) it[H.FRAME_H] = 480f
        if (len > H.EVENTS) it[H.EVENTS] = 0f
    }

    private val corners = floatArrayOf(Layer.CORNERS.toFloat(), 2f, 2f, 10f, 20f, 30f, 40f)
    private val lines = floatArrayOf(Layer.LASER_FIT.toFloat(), 4f, 1f, 1f, 2f, 3f, 4f)

    private fun result(header: FloatArray, vararg layers: FloatArray, ts: Long = 123_456_789L) =
        StreamMessage.Result(ts, header.size, header + layers.fold(FloatArray(0)) { a, b -> a + b })

    /** The layers [r] holds, as the overlay walks them: kind, stride, count, data. */
    private fun layers(r: FrameResult): List<Pair<List<Int>, List<Float>>> {
        val out = ArrayList<Pair<List<Int>, List<Float>>>()
        r.forEachLayer { kind, stride, count, offset ->
            out += listOf(kind, stride, count) to r.data.copyOfRange(offset, offset + stride * count).toList()
        }
        return out
    }

    @Test
    fun aResultOfThisAppsHeaderIsTakenAsItCame() {
        val h = header(H.LEN)
        val out = FrameResult()
        assertTrue(StreamResults.fill(result(h, corners, lines), out))
        assertArrayEquals(h, out.data.copyOf(H.LEN), 0f)
        assertEquals(H.LEN + corners.size + lines.size, out.length)
        assertEquals(123_456_789L, out.timestampNs)
        assertEquals(
            listOf(listOf(Layer.CORNERS, 2, 2) to listOf(10f, 20f, 30f, 40f), listOf(Layer.LASER_FIT, 4, 1) to listOf(1f, 2f, 3f, 4f)),
            layers(out),
        )
    }

    @Test
    fun aShorterHeaderLeavesTheSlotsItLacksNotGiven() {
        val h = header(60)
        val out = FrameResult()
        assertTrue(StreamResults.fill(result(h, corners), out))
        for (i in 0 until 60) assertEquals("slot $i", h[i], out[i], 0f)
        for (i in 60 until H.LEN) assertTrue("slot $i", out[i].isNaN())
        // a flag the host does not send is not set, and its counters are not numbers
        assertFalse(out.flag(H.POSE_FROM_MARKERS))
        assertTrue(out[H.VOXELS_CARVED].isNaN())
        assertEquals(0, out.events())
        assertEquals(listOf(listOf(Layer.CORNERS, 2, 2) to listOf(10f, 20f, 30f, 40f)), layers(out))
    }

    @Test
    fun aLongerHeaderIsReadUpToThisAppsOwnAndItsLayersAfterIt() {
        val h = header(H.LEN + 5)
        val out = FrameResult()
        assertTrue(StreamResults.fill(result(h, lines), out))
        assertArrayEquals(h.copyOf(H.LEN), out.data.copyOf(H.LEN), 0f)
        assertEquals(H.LEN + lines.size, out.length)
        assertEquals(listOf(listOf(Layer.LASER_FIT, 4, 1) to listOf(1f, 2f, 3f, 4f)), layers(out))
    }

    @Test
    fun aLayerOfAnUnknownKindIsSkippedByItsStrideAndCount() {
        val unknown = floatArrayOf(99f, 3f, 2f, 7f, 7f, 7f, 7f, 7f, 7f)
        val out = FrameResult()
        assertTrue(StreamResults.fill(result(header(H.LEN), unknown, corners), out))
        val walked = layers(out)
        assertEquals(listOf(99, Layer.CORNERS), walked.map { it.first[0] })
        assertEquals(listOf(10f, 20f, 30f, 40f), walked[1].second)
    }

    @Test
    fun theLayersEndAtTheFirstThatIsNotOne() {
        val h = header(H.LEN)
        for (bad in listOf(
            floatArrayOf(1f, Float.NaN, 1f, 0f, 0f),
            floatArrayOf(1f, 2f, -1f),
            floatArrayOf(1f, 2.5f, 2f, 0f, 0f, 0f, 0f, 0f),
            floatArrayOf(1f, 2f, 1000f, 0f, 0f),
            floatArrayOf(1f, 4f),
        )) {
            val out = FrameResult()
            assertTrue(StreamResults.fill(result(h, corners, bad, lines), out))
            assertEquals(bad.toList().toString(), H.LEN + corners.size, out.length)
            assertEquals(listOf(Layer.CORNERS), layers(out).map { it.first[0] })
        }
    }

    @Test
    fun aResultWithoutAFrameSizeIsNotDrawn() {
        val out = FrameResult()
        assertFalse(StreamResults.fill(StreamMessage.Result(1, 1, floatArrayOf(640f)), out))
        assertFalse(StreamResults.fill(StreamMessage.Result(1, 0, FloatArray(0)), out))
        val h = header(H.LEN).also { it[H.FRAME_W] = 0f }
        assertFalse(StreamResults.fill(result(h), out))
        h[H.FRAME_W] = Float.NaN
        assertFalse(StreamResults.fill(result(h), out))
        // the echo host's two values are a frame of n × bytes: drawn, with nothing on it
        assertTrue(StreamResults.fill(StreamMessage.Result(7, 2, floatArrayOf(3f, 4096f)), out))
        assertEquals(H.LEN, out.length)
        assertEquals(3f, out[H.FRAME_W], 0f)
        assertTrue(out[H.DETECTED].isNaN())
    }

    @Test
    fun aResultLargerThanTheBufferGrowsIt() {
        val cloud = FloatArray(3 + 2 * 20_000).also {
            it[0] = Layer.CLOUD_L1.toFloat()
            it[1] = 2f
            it[2] = 20_000f
        }
        val out = FrameResult(capacity = 100)
        assertTrue(StreamResults.fill(result(header(H.LEN), cloud), out))
        assertTrue(out.data.size >= H.LEN + cloud.size)
        assertEquals(H.LEN + cloud.size, out.length)
        assertEquals(20_000, layers(out).single().first[2])
    }

    @Test
    fun aBufferGrowsNoFurtherThanItsCap() {
        fun dots(n: Int) = FloatArray(3 + 2 * n).also {
            it[0] = Layer.CLOUD_L1.toFloat()
            it[1] = 2f
            it[2] = n.toFloat()
        }
        // doubling would pass the cap: the buffer stops at it
        val out = FrameResult(capacity = StreamResults.MAX_FLOATS - 1000)
        assertTrue(StreamResults.fill(result(header(H.LEN), dots(StreamResults.MAX_FLOATS / 2 - 100)), out))
        assertEquals(StreamResults.MAX_FLOATS, out.data.size)
        // a result that needs more is not drawn, and the buffer is left as it was
        val before = out.data
        assertFalse(StreamResults.fill(result(header(H.LEN), dots(StreamResults.MAX_FLOATS / 2)), out))
        assertSame(before, out.data)
    }

    @Test
    fun aCloudsDotsTakeTheirLevelsColours() {
        val colours = intArrayOf(0xFF102030.toInt(), 0xFF405060.toInt(), 0xFF708090.toInt(), 0xFFA0B0C0.toInt())
        val m = StreamMessage.Cloud(5, floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f), byteArrayOf(0, 3, 7))
        val c = StreamResults.cloud(m, colours)
        assertEquals(3, c.count)
        assertArrayEquals(floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f), c.xyz, 0f)
        assertEquals(
            listOf(0x10, 0x20, 0x30, 0xA0, 0xB0, 0xC0, 0xA0, 0xB0, 0xC0),
            c.rgb.map { it.toInt() and 0xFF },
        )
        assertEquals(0, StreamResults.cloud(StreamMessage.Cloud(5, FloatArray(0), ByteArray(0)), colours).count)
    }

    @Test
    fun theLatencyIsTheMedianOfTheResultsDrawnInTheLastSecond() {
        val w = LatencyWindow()
        val s = 1_000_000_000L
        assertNull(w.median(0))
        w.drawn(tsNs = 0, clockNs = 100_000_000, atNs = 10 * s)
        // drawn again: the same result counts once
        w.drawn(tsNs = 0, clockNs = 900_000_000, atNs = 10 * s + 1)
        w.drawn(tsNs = 1, clockNs = 140_000_001, atNs = 10 * s + 2)
        w.drawn(tsNs = 2, clockNs = 200_000_002, atNs = 10 * s + 3)
        assertEquals(140.0, w.median(10 * s + 4)!!, 1e-9)
        assertNull(w.median(12 * s))
    }

    @Test
    fun aHostsStatusIsOneLine() {
        assertNull(StreamResults.hostLine(null))
        assertNull(StreamResults.hostLine(JSONObject().put("latency_ms", JSONObject.NULL)))
        val s = JSONObject().put("frames_received", 412).put("frames_decoded", 410).put("frames_processed", 380)
            .put("engine_ms", 17.6).put("capture_id", "20261221-130500-5f1c2a").put("writing", true)
            .put("latency_ms", JSONObject().put("arrival", JSONObject().put("median", 40).put("p95", 61))
                .put("result", JSONObject().put("median", 139.6).put("p95", 190.2)))
        assertEquals(
            "PC: 412 frames in, 380 processed · engine 18 ms · result 140 ms (p95 190) · writing 20261221-130500-5f1c2a",
            StreamResults.hostLine(s),
        )
        s.put("latency_ms", JSONObject.NULL).put("writing", false).put("engine_ms", JSONObject.NULL)
        assertEquals("PC: 412 frames in, 380 processed", StreamResults.hostLine(s))
    }

    @Test
    fun theHostedScreenShowsTheStreamThatIsOpen() {
        val screen = StreamScreen()
        assertNull(screen.lines())
        var clock = 5_000_000_000L
        var redraws = 0
        screen.onResult = { redraws++ }
        screen.begin { clock }
        assertEquals("Stream: waiting for the PC", screen.lines())
        screen.connected = true
        // a result without a frame size is not one to draw
        screen.result(StreamMessage.Result(1, 0, FloatArray(0)))
        assertEquals(0L, screen.resultCount)
        screen.result(result(header(70), corners, ts = clock - 150_000_000))
        assertEquals(1L, screen.resultCount)
        assertEquals(1, redraws)
        val r = screen.results.latest()
        assertNotNull(r)
        screen.drawn(r!!)
        screen.cloud(StreamMessage.Cloud(1, floatArrayOf(1f, 2f, 3f), byteArrayOf(1)))
        // more dots than a CLOUD has, and status lines longer than the engine's, are not taken
        val many = StreamProtocol.MAX_CLOUD_DOTS + 1
        screen.cloud(StreamMessage.Cloud(2, FloatArray(3 * many), ByteArray(many)))
        screen.messages("{\"scan\":\"" + "x".repeat(StreamProtocol.MAX_MESSAGES_LENGTH) + "\"}")
        assertNull(screen.messages)
        screen.messages("""{"intrinsics":"calibrated 1920x1440","calib":"","scan":"scanning | 12k points","k_focus":2.5}""")
        screen.hostStatus("""{"frames_received":30,"frames_processed":29}""")
        assertEquals(150.0, screen.latencyMs()!!, 1e-6)
        assertEquals(1L, screen.cloudCount)
        assertEquals(
            listOf(
                "Stream: the PC is connected · drawn 150 ms after the exposure",
                "PC: 30 frames in, 29 processed",
                "the PC's engine is another version (a header of 70 values, this app's ${H.LEN}): what both know is shown",
                "calibrated 1920x1440",
                "scanning | 12k points",
            ),
            screen.lines()!!.lines(),
        )
        screen.end()
        assertNull(screen.lines())
        // the next stream starts with nothing of this one
        clock += 1
        screen.begin { clock }
        assertEquals(0L, screen.resultCount)
        assertNull(screen.cloud)
        assertNull(screen.latencyMs())
    }
}

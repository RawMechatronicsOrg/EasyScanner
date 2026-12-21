package com.rawmechatronics.easyscanner

import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer

/**
 * The pairing of a stream's encoder outputs with their capture results
 * (`docs/STREAM.md`, "FRAME"), with synthetic outputs and results: either
 * order, the encoder's order kept, a quarter of a frame interval, the
 * 100 ms wait, a result that will not come, and the Android 12 monotonic
 * timebase with its offset.
 */
class StreamPairingTest {
    private class Sent(val ptsUs: Long, val flags: Int, val text: String, val au: ByteArray) {
        val record: JSONObject get() = JSONObject(text)
        val tsNs: Long get() = record.getLong("ts_ns")
    }

    private val sent = ArrayList<Sent>()

    private fun pairing(fps: Int = 30, offsetNs: Long = 0L) = StreamPairing(fps, offsetNs, { pts, flags, record, au ->
        val d = au.duplicate()
        sent += Sent(pts, flags, record, ByteArray(d.remaining()).also { d.get(it) })
    })

    private fun result(tsNs: Long, frame: Long) = FilmFrame(tsNs, frame, 4_000_000, 200, 16_500_000, 33_333_333, 2.22f, null, 5.43f, "stationary")

    private fun au(vararg b: Int) = ByteBuffer.wrap(ByteArray(b.size) { b[it].toByte() })

    /** 30 fps on the camera clock, from a boot-time origin. */
    private fun ts(i: Int) = 218_388_000_000_000L + i * 33_333_333L

    @Test
    fun aResultThatCameFirstGoesWithItsOutputAtOnceAsTheSidecarsRecord() {
        val p = pairing()
        p.result(result(ts(0), 4411), 0)
        p.output(ts(0) / 1000, StreamProtocol.FLAG_KEY, au(0, 0, 0, 1, 0x26, 1, 7), 0)
        assertEquals(1, sent.size)
        val s = sent[0]
        assertEquals(ts(0) / 1000, s.ptsUs)
        assertEquals(StreamProtocol.FLAG_KEY, s.flags)
        assertArrayEquals(byteArrayOf(0, 0, 0, 1, 0x26, 1, 7), s.au)
        assertEquals(FilmFiles.frameJson(result(ts(0), 4411)), s.text)
        assertEquals(ts(0), s.tsNs)
        assertEquals(4411L, s.record.getLong("frame_number"))
        assertTrue(s.text.startsWith("{\"ts_ns\":${ts(0)},"))
        assertEquals(1L, p.paired)
        assertEquals(ts(0), p.lastSentNs)
    }

    @Test
    fun withThePhonesTimesEachRecordSaysWhenItsResultAndOutputCameAndWhenItWasPaired() {
        val p = StreamPairing(30, 0L, { pts, flags, record, au -> sent += Sent(pts, flags, record, ByteArray(au.remaining())) }, phoneTimes = true)
        val t = ts(10)
        // a result first, its output 30 ms later; then an output first, its result 7 ms later; then an output whose result never comes
        p.result(result(ts(0), 1), t + 1_000_000)
        p.output(ts(0) / 1000, StreamProtocol.FLAG_KEY, au(0), t + 31_000_000)
        p.output(ts(1) / 1000, 0, au(1), t + 40_000_000)
        p.result(result(ts(1), 2), t + 47_000_000)
        p.output(ts(2) / 1000, 0, au(2), t + 80_000_000)
        p.expire(t + 181_000_000)
        val r = sent.map { it.record }
        assertEquals(listOf(t + 1_000_000, t + 47_000_000), r.take(2).map { it.getLong("result_ns") })
        assertTrue(r[2].isNull("result_ns"))
        assertEquals(listOf(t + 31_000_000, t + 40_000_000, t + 80_000_000), r.map { it.getLong("encoded_ns") })
        assertEquals(listOf(t + 31_000_000, t + 47_000_000, t + 181_000_000), r.map { it.getLong("queued_ns") })
        // the sidecar's record first, as it is; sent_ns last, for the writer to stamp
        assertTrue(sent[0].text.startsWith(FilmFiles.frameJson(result(ts(0), 1)).dropLast(1) + ",\"result_ns\":"))
        assertTrue(r.all { it.isNull("sent_ns") })
        assertTrue(sent[0].text.endsWith(",\"sent_ns\":" + " ".repeat((t + 31_000_000).toString().length - 4) + "null}"))
    }

    @Test
    fun anOutputThatCameFirstWaitsForItsResultAndItsBytesAreItsOwn() {
        val p = pairing()
        val buffer = au(0, 0, 1, 0x02, 9)
        p.output(ts(1) / 1000, 0, buffer, 0)
        // the encoder has its buffer back and fills it with the next frame
        buffer.put(4, 0x55)
        assertTrue(sent.isEmpty())
        assertEquals(1, p.pending)
        p.result(result(ts(1), 12), 5_000_000)
        assertEquals(1, sent.size)
        assertEquals(12L, sent[0].record.getLong("frame_number"))
        assertArrayEquals(byteArrayOf(0, 0, 1, 0x02, 9), sent[0].au)
    }

    @Test
    fun theFramesGoInTheEncodersOrderEachWithItsOwnResult() {
        val p = pairing()
        // the encoder is ahead of the camera's results: both outputs wait
        p.output(ts(0) / 1000, StreamProtocol.FLAG_KEY, au(0), 0)
        p.output(ts(1) / 1000, 0, au(1), 1)
        assertTrue(sent.isEmpty())
        p.result(result(ts(0), 1), 2)
        assertEquals(listOf(1L), sent.map { it.record.getLong("frame_number") })
        assertEquals(1, p.pending)
        p.result(result(ts(1), 2), 3)
        assertEquals(listOf(1L, 2L), sent.map { it.record.getLong("frame_number") })
        assertEquals(listOf(0.toByte(), 1.toByte()), sent.map { it.au[0] })
        assertEquals(listOf(StreamProtocol.FLAG_KEY, 0), sent.map { it.flags })
    }

    @Test
    fun anOutputWhoseResultDoesNotComeWithin100MsGoesWithItsTimeAlone() {
        val p = pairing()
        p.output(ts(3) / 1000, 0, au(3), 1_000_000)
        p.expire(100_000_000)
        assertTrue(sent.isEmpty())
        p.expire(101_000_000)
        assertEquals(1, sent.size)
        val r = sent[0].record
        assertEquals(ts(3) / 1000 * 1000, r.getLong("ts_ns"))
        for (k in listOf("frame_number", "exposure_ns", "iso", "skew_ns", "duration_ns", "focus_diopters", "physical_id", "focal_length_mm", "lens_state", "intrinsic")) {
            assertTrue(k, r.isNull(k))
        }
        assertEquals(1L, p.unmatched)
    }

    @Test
    fun anOutputWhoseResultWillNotComeGoesAsSoonAsANewerResultIsIn() {
        val p = pairing()
        p.output(ts(0) / 1000, StreamProtocol.FLAG_KEY, au(0), 0)
        // its capture failed: the next frame's result comes, and results come in time order
        p.result(result(ts(1), 2), 1_000_000)
        assertEquals(1, sent.size)
        assertTrue(sent[0].record.isNull("frame_number"))
        // the newer result is still there for its own output
        p.output(ts(1) / 1000, 0, au(1), 2_000_000)
        assertEquals(2L, sent[1].record.getLong("frame_number"))
    }

    @Test
    fun aResultMoreThanAQuarterOfAFrameAwayIsAnotherFramesNotThisOnes() {
        val p = pairing(fps = 30)
        assertEquals(8_333_333L, p.toleranceNs)
        // the frame before's result, too far before this one
        p.result(result(ts(0) - 8_400_000, 1), 0)
        p.output(ts(0) / 1000, 0, au(0), 0)
        assertTrue(sent.isEmpty())
        p.result(result(ts(0) + 8_000_000, 2), 0)
        assertEquals(2L, sent.single().record.getLong("frame_number"))
        // the result keeps its own time: ts_ns is the frame's, pts_us only checks the pairing
        assertEquals(ts(0) + 8_000_000, sent.single().tsNs)
    }

    @Test
    fun aResultGoesWithOneOutputOnlyEvenWhenTheFramesAreCloserThanTheTolerance() {
        val p = pairing(fps = 30)
        val t = ts(0)
        p.result(result(t, 1), 0)
        p.output(t / 1000, StreamProtocol.FLAG_KEY, au(0), 0)
        // the next frame 2 ms later: its output first, and the result before is taken
        p.output((t + 2_000_000) / 1000, 0, au(1), 0)
        assertEquals(1, sent.size)
        p.result(result(t + 2_000_000, 2), 0)
        assertEquals(listOf(1L, 2L), sent.map { it.record.getLong("frame_number") })
    }

    @Test
    fun onTheMonotonicTimebaseTheOffsetJoinsThemAndAnOutputAloneIsCorrected() {
        val bootMinusMono = 5_432_109_876_543L
        val p = pairing(offsetNs = bootMinusMono)
        // Android 12: the encoder's times are CLOCK_MONOTONIC, the results' CLOCK_BOOTTIME
        val mono = ts(0) - bootMinusMono
        p.result(result(ts(0) + 3_000, 1), 0)
        p.output(mono / 1000, 0, au(0), 0)
        assertEquals(ts(0) + 3_000, sent.single().tsNs)
        assertEquals(mono / 1000, sent.single().ptsUs)
        p.output((ts(1) - bootMinusMono) / 1000, 0, au(1), 0)
        p.expire(200_000_000)
        assertEquals((ts(1) - bootMinusMono) / 1000 * 1000 + bootMinusMono, sent[1].tsNs)

        // the phone slept: the offset read anew pairs the frames again
        val slept = bootMinusMono + 60_000_000_000L
        p.offsetNs = slept
        p.result(result(ts(2000), 3), 300_000_000)
        p.output((ts(2000) - slept) / 1000, 0, au(2), 300_000_000)
        assertEquals(3L, sent[2].record.getLong("frame_number"))
    }

    @Test
    fun outputsDoNotPileUpBehindACameraWhoseResultsStopped() {
        val p = pairing()
        for (i in 0 until StreamPairing.MAX_WAITING + 5) p.output(ts(i) / 1000, 0, au(i), 0)
        assertEquals(5, sent.size)
        assertEquals(StreamPairing.MAX_WAITING, p.pending)
        assertEquals((0 until 5).map { ts(it) / 1000 }, sent.map { it.ptsUs })
    }

    @Test
    fun aKeyFrameThatBeginsWithItsParameterSetsIsToldApart() {
        fun b(vararg x: Int) = ByteBuffer.wrap(ByteArray(x.size) { x[it].toByte() })
        // HEVC: VPS (32), SPS (33), PPS (34) in front; an IDR (19) or CRA (21) alone
        assertTrue(StreamPairing.beginsWithParameterSets(b(0, 0, 0, 1, 0x40, 1, 0x0C), "video/hevc"))
        assertTrue(StreamPairing.beginsWithParameterSets(b(0, 0, 1, 0x42, 1), "video/hevc"))
        assertFalse(StreamPairing.beginsWithParameterSets(b(0, 0, 0, 1, 0x26, 1), "video/hevc"))
        assertFalse(StreamPairing.beginsWithParameterSets(b(0, 0, 0, 1, 0x2A, 1), "video/hevc"))
        // AVC: SPS (7), PPS (8); an IDR (5) alone
        assertTrue(StreamPairing.beginsWithParameterSets(b(0, 0, 0, 1, 0x67, 0x42), "video/avc"))
        assertFalse(StreamPairing.beginsWithParameterSets(b(0, 0, 0, 1, 0x65, 0x88), "video/avc"))
        // not Annex B, or nothing after the start code
        assertFalse(StreamPairing.beginsWithParameterSets(b(0x40, 1), "video/hevc"))
        assertFalse(StreamPairing.beginsWithParameterSets(b(0, 0, 0, 1), "video/hevc"))
        assertFalse(StreamPairing.beginsWithParameterSets(b(0, 1, 0x40), "video/hevc"))
        // read from the buffer's position, not consumed
        val at = b(9, 9, 0, 0, 1, 0x67).apply { position(2) }
        assertTrue(StreamPairing.beginsWithParameterSets(at, "video/avc"))
        assertEquals(2, at.position())
    }
}

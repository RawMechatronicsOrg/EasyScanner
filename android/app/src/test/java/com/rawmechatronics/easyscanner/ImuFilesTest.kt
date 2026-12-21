package com.rawmechatronics.easyscanner

import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files

/**
 * The capture node's `imu_NNNN.bin` (Normal Scanner `docs/CAPTURE.md`, the
 * `easyscanner.imu.v1` layout of `core/algo/src/imu_record.rs`): bytes worked
 * out by hand from the contract, a golden file written by an independent
 * implementation, and the cutting into chunks.
 */
class ImuFilesTest {
    private val dir: File = Files.createTempDirectory("easyscanner-imu").toFile()

    @After
    fun tearDown() {
        dir.deleteRecursively()
    }

    private val sensors = listOf(
        ImuSensor(1, "Test Gyro", "Acme", 0.5f, 34.5f, 2500),
        ImuSensor(2, "Test Accel", "Acme", 0.25f, 78.5f, 2500),
        ImuSensor(3, "Test Gyro Uncal", "Acme", 0.5f, 34.5f, 2500),
        ImuSensor(4, "Test Accel Uncal", "Acme", 0.25f, 78.5f, 2500),
    )

    private fun header(chunk: Int, dropped: Long = 0) = ImuFiles.header(chunk, 400, "realtime", 86_400_000_000_000L, sensors, dropped)

    private fun hex(s: String): ByteArray = s.split(' ').filter { it.isNotEmpty() }.map { it.toInt(16).toByte() }.toByteArray()

    @Test
    fun theBytesAreTheContractsWorkedOutByHand() {
        // "{}" is 2 bytes: 8 + 4 + 2 = 14, padded with two spaces to 16
        assertArrayEquals(
            hex("45 53 49 4D 55 30 31 0A  04 00 00 00  7B 7D 20 20"),
            ImuFiles.preamble("{}"),
        )
        // 8 + 4 + 4 = 16 already: no padding
        assertArrayEquals(hex("45 53 49 4D 55 30 31 0A  04 00 00 00  7B 22 22 7D"), ImuFiles.preamble("{\"\"}").copyOf(16))

        // t = 1 000 000 000 ns = 0x3B9ACA00, kind 1, 0.5 = 0x3F000000, -0.25 = 0xBE800000, 1.0 = 0x3F800000
        val b = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN)
        ImuFiles.record(b, 1_000_000_000L, 1, 0.5f, -0.25f, 1.0f)
        assertArrayEquals(
            hex("00 CA 9A 3B 00 00 00 00  01 00 00 00  00 00 00 3F  00 00 80 BE  00 00 80 3F"),
            b.array(),
        )
        // a time past 32 bits and a negative one keep all eight bytes
        b.clear()
        ImuFiles.record(b, -2L, 4, 0f, 0f, 0f)
        assertArrayEquals(hex("FE FF FF FF FF FF FF FF  04 00 00 00") + ByteArray(12), b.array())
    }

    @Test
    fun theHeaderHasTheContractsKeys() {
        val h = JSONObject(header(3, dropped = 7))
        assertEquals("easyscanner.imu.v1", h.getString("schema"))
        assertEquals(3, h.getInt("chunk"))
        assertEquals("boottime", h.getString("clock"))
        assertEquals(400, h.getInt("requested_hz"))
        assertEquals("realtime", h.getString("camera_timestamp_source"))
        assertEquals(86_400_000_000_000L, h.getLong("boot_minus_mono_ns"))
        assertEquals(7L, h.getLong("dropped"))
        val s = h.getJSONArray("sensors")
        assertEquals(listOf(1, 2, 3, 4), (0 until s.length()).map { s.getJSONObject(it).getInt("kind") })
        val g = s.getJSONObject(0)
        assertEquals("Test Gyro", g.getString("name"))
        assertEquals("Acme", g.getString("vendor"))
        assertEquals(0.5, g.getDouble("resolution"), 0.0)
        assertEquals(34.5, g.getDouble("max_range"), 0.0)
        assertEquals(2500, g.getInt("min_delay_us"))
    }

    /**
     * `imu_golden.bin` holds one chunk: the header of [header] for chunk 1
     * (400 Hz asked, camera on `realtime`, boot minus mono 86 400 s, the four
     * test sensors, nothing dropped), then four records — at 1.000 000 000 s
     * kind 1 (0.5, -0.25, 1.0) and kind 2 (0.0, 9.75, -0.125), at
     * 1.002 500 000 s kind 3 (0.515625, -0.25, 1.0) and kind 4 (0.0, 9.75,
     * -0.125). It was written with Python's `struct` from the contract alone;
     * the Rust reader reads it too (`imu_record::tests`).
     */
    @Test
    fun theWriterGivesTheGoldenFileByteForByte() {
        val golden = javaClass.getResourceAsStream("/imu_golden.bin")!!.use { it.readBytes() }
        val files = ImuChunks(dir, 5_000_000_000L, { header(it) })
        files.add(1, 1, longArrayOf(1_000_000_000L), floatArrayOf(0.5f, -0.25f, 1.0f))
        files.add(2, 1, longArrayOf(1_000_000_000L), floatArrayOf(0.0f, 9.75f, -0.125f))
        files.add(3, 1, longArrayOf(1_002_500_000L), floatArrayOf(0.515625f, -0.25f, 1.0f))
        files.add(4, 1, longArrayOf(1_002_500_000L), floatArrayOf(0.0f, 9.75f, -0.125f))
        files.drained()
        // not yet 5 s of samples: still under its temporary name
        assertEquals(listOf(".imu_0001.bin.part"), dir.list()!!.toList())
        files.close()
        assertEquals(listOf("imu_0001.bin"), dir.list()!!.toList())
        assertArrayEquals(golden, File(dir, "imu_0001.bin").readBytes())
        assertEquals(1, files.chunks)
        assertEquals(4L, files.samples)
        // the layout as the contract says it: the records begin 8-aligned, 24 bytes each
        val n = ByteBuffer.wrap(golden, 8, 4).order(ByteOrder.LITTLE_ENDIAN).int
        assertEquals(0, (12 + n) % 8)
        assertEquals(4 * 24, golden.size - 12 - n)
    }

    @Test
    fun filesAreCutAfterADrainThatReachesTheChunkAndAtTheClose() {
        val closed = ArrayList<String>()
        var dropped = 0L
        val files = ImuChunks(dir, 1_000_000_000L, { header(it, dropped) }, { closed += it.name })
        // 2.5 s at 100 Hz, drained every 100 ms
        var t = 5_000_000_000L
        repeat(25) {
            val ts = LongArray(10) { i -> t + i * 10_000_000L }
            files.add(1, 10, ts, FloatArray(30) { 0.1f })
            files.add(2, 10, ts, FloatArray(30) { 9.8f })
            files.drained()
            t += 100_000_000L
            if (it == 5) dropped = 3
        }
        files.close()
        assertEquals(listOf("imu_0001.bin", "imu_0002.bin", "imu_0003.bin"), closed)
        assertEquals(500L, files.samples)
        // one stream: every sample once, each kind in time order through the files
        val all = closed.flatMap { read(File(dir, it)).second }
        assertEquals(500, all.size)
        for (k in 1..2) {
            val ts = all.filter { it.second == k }.map { it.first }
            assertEquals(ts.sorted(), ts)
            assertEquals(250, ts.toSet().size)
        }
        // a file holds a little over 1 s: from its first sample to the drain that passed the second
        val first = read(File(dir, "imu_0001.bin")).second.map { it.first }
        assertTrue(first.maxOf { it } - first.minOf { it } in 1_000_000_000L..1_100_000_000L)
        // each header has its chunk and what was dropped before it began
        assertEquals(listOf(1, 2, 3), closed.map { read(File(dir, it)).first.getInt("chunk") })
        assertEquals(listOf(0L, 3L, 3L), closed.map { read(File(dir, it)).first.getLong("dropped") })
    }

    @Test
    fun aFileThatCannotGetItsNameIsClosedAndDeletedNotLeftHalfDone() {
        // the final name is taken by a directory that is not empty: the rename fails
        File(dir, "imu_0001.bin").mkdirs()
        File(dir, "imu_0001.bin/in-the-way").writeText("x")
        val files = ImuChunks(dir, 1_000_000_000L, { header(it) })
        files.add(1, 1, longArrayOf(1_000L), floatArrayOf(1f, 2f, 3f))
        assertTrue(File(dir, ".imu_0001.bin.part").isFile)
        val failed = try {
            files.close()
            false
        } catch (e: java.io.IOException) {
            true
        }
        assertTrue(failed)
        assertFalse(File(dir, ".imu_0001.bin.part").exists())
        assertEquals(0, files.chunks)
        // the stream was closed: the part could be deleted (on Windows an open file cannot), and nothing is left to abandon
        files.abandon()
        files.close()
        assertEquals(listOf("imu_0001.bin"), dir.list()!!.toList())
        assertTrue(File(dir, "imu_0001.bin").isDirectory)
    }

    @Test
    fun noFileWithoutASample() {
        val files = ImuChunks(dir, 1_000_000_000L, { header(it) })
        files.drained()
        files.close()
        assertEquals(0, files.chunks)
        assertTrue(dir.list()!!.isEmpty())
    }

    /** A file read back as the contract describes it: the header, and (t_ns, kind) of each record. */
    private fun read(f: File): Pair<JSONObject, List<Pair<Long, Int>>> {
        val b = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        val magic = ByteArray(8).also { b.get(it) }
        assertEquals("ESIMU01\n", String(magic, Charsets.US_ASCII))
        val n = b.int
        val head = ByteArray(n).also { b.get(it) }
        val recs = ArrayList<Pair<Long, Int>>()
        while (b.remaining() >= 24) {
            val t = b.long
            val kind = b.int
            b.float; b.float; b.float
            recs += t to kind
        }
        assertEquals(0, b.remaining())
        return JSONObject(String(head, Charsets.UTF_8)) to recs
    }
}

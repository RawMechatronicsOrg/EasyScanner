package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files
import java.util.TimeZone

class ScanLibraryTest {
    private val utc = TimeZone.getTimeZone("UTC")

    private fun ply(f: File, n: Int) {
        f.parentFile!!.mkdirs()
        f.writeText("ply\nformat binary_little_endian 1.0\nelement vertex $n\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
    }

    @Test
    fun aCaptureBesideASessionIsNotAnItemAndGoesWhereTheSessionSays() {
        val files = Files.createTempDirectory("library").toFile()
        try {
            val session = File(files, "sessions/20261221-130500")
            ply(File(session, "scan.ply"), 10)
            // Keep raw data: the session's capture, with its film and a still (docs/CAPTURE.md)
            val capture = File(files, "captures/20261221-130500")
            capture.mkdirs()
            File(capture, "video_0001.mp4").writeText("v")
            File(capture, "still_0001.jpg").writeText("j")
            ply(File(capture, "laser.ply"), 3)
            assertEquals(listOf("20261221-130500"), ScanLibrary.list(files, emptySet(), utc).map { it.name })
            assertEquals(session, ScanLibrary.list(files, emptySet(), utc).single().root)
            // the session finds it, to copy it with itself and delete it with itself
            assertEquals(File(files, "captures"), CaptureFiles.rootFor(session))
            assertEquals(listOf(capture), CaptureFiles.of(session))
        } finally {
            files.deleteRecursively()
        }
    }

    @Test
    fun captureTimeFromTheName() {
        assertEquals(1_793_235_980_000L, ScanLibrary.capturedAt("20261029-010620", utc))   // 2026-10-29 01:06:20 UTC
        assertEquals(1_793_235_980_000L, ScanLibrary.capturedAt("scan_20261029_010620", utc))
        assertNull(ScanLibrary.capturedAt("my-scan", utc))
        assertNull(ScanLibrary.capturedAt("20261399-250000", utc))   // not a date
    }

    @Test
    fun sessionsAndExportsNewestFirst() {
        val files = Files.createTempDirectory("library").toFile()
        try {
            val old = File(files, "sessions/20261020-120000")
            ply(File(old, "scan.ply"), 100)
            File(old, "exported.json").writeText("{}")
            val newer = File(files, "sessions/20261029-010620")
            File(newer, "photos").mkdirs()
            File(newer, "photos/left_0002.jpg").writeText("j")
            File(newer, "photos/left_0001.jpg").writeText("j")
            File(newer, "photos/.pending_1.jpg").writeText("j")
            ply(File(newer, "laser.ply"), 7)
            File(files, "sessions/20261030-000000").mkdirs()   // nothing captured: not listed
            ply(File(files, "scans/scan_20261025_080000.ply"), 42)
            ply(File(files, "scans/scan_20261026_080000.ply"), 43)

            val items = ScanLibrary.list(files, setOf("scan_20261026_080000.ply"), utc)
            assertEquals(listOf("20261029-010620", "scan_20261026_080000", "scan_20261025_080000", "20261020-120000"), items.map { it.name })

            val s = items[0]
            assertTrue(s.isSession)
            assertEquals("laser.ply", s.cloud?.name)
            assertEquals(7, s.points)
            assertEquals(listOf("left_0001.jpg", "left_0002.jpg"), s.photos.map { it.name })
            assertFalse(s.copied)
            assertEquals(newer, s.root)

            assertTrue(items[1].copied)    // its copy is in Download
            assertFalse(items[2].copied)
            assertFalse(items[2].isSession)
            assertEquals(File(files, "scans/scan_20261025_080000.ply"), items[2].root)
            assertTrue(items[3].copied)    // the session's marker
            assertEquals(100, items[3].points)
        } finally {
            files.deleteRecursively()
        }
    }

    @Test
    fun aSessionWithOnlyOtherFilesIsListedSoItCanBeDeleted() {
        val dir = Files.createTempDirectory("session").toFile()
        // dot-files alone (an older version's upload state) are not the scan
        File(dir, ".upload.json").writeText("{}")
        assertNull(ScanLibrary.session(dir, utc))
        // an older version's laser sweep left only its film
        File(dir, "sweep").mkdirs()
        File(dir, "sweep/video_0001.mp4").writeBytes(ByteArray(16))
        val item = ScanLibrary.session(dir, utc)!!
        assertNull(item.cloud)
        assertTrue(item.photos.isEmpty())
        assertEquals(dir, item.root)
        dir.deleteRecursively()
    }
}

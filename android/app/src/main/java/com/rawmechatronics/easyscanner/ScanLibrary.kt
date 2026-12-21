package com.rawmechatronics.easyscanner

import java.io.File
import java.text.ParseException
import java.text.SimpleDateFormat
import java.util.Locale
import java.util.TimeZone

/**
 * What the app has captured, for the on-phone viewer: the scan sessions
 * (`files/sessions/<id>/`: photos, scan.ply / laser.ply, a laser sweep) and the loose
 * expert-mode exports (the PLY files in `files/scans/`), newest first.
 */
object ScanLibrary {
    /**
     * [name]: the session id (`yyyyMMdd-HHmmss`) or the export's file name
     * without `.ply`; [captured]: when it was taken, read from that name (the
     * newest file's time when the name says nothing); [dir]: the session, null
     * for an export; [copied]: a session's `exported.json` marker, or for an
     * export, its copy found in Download/EasyScanner; [sweep]: the session
     * holds a laser sweep's film and rig log (`sweep/`).
     */
    data class Item(
        val name: String,
        val captured: Long,
        val dir: File?,
        val cloud: File?,
        val points: Int?,
        val photos: List<File>,
        val copied: Boolean,
        val sweep: Boolean = false,
    ) {
        val isSession get() = dir != null
        /** What the item is on disk: deleting it removes exactly this. */
        val root: File? get() = dir ?: cloud
    }

    /** [exportsInDownload]: the file names of our copies directly in Download/EasyScanner (see [ScanShare.downloads]). */
    fun list(files: File, exportsInDownload: Set<String> = emptySet(), zone: TimeZone = TimeZone.getDefault()): List<Item> {
        val sessions = (File(files, "sessions").listFiles() ?: emptyArray()).filter { it.isDirectory }.mapNotNull { session(it, zone) }
        val scans = (File(files, "scans").listFiles { f -> f.isFile && f.name.endsWith(".ply") } ?: emptyArray())
            .map { export(it, it.name in exportsInDownload, zone) }
        return (sessions + scans).sortedByDescending { it.captured }
    }

    /** A session folder as an item; null when it holds neither a cloud, a photo nor a sweep (nothing to show). */
    fun session(dir: File, zone: TimeZone = TimeZone.getDefault()): Item? {
        val cloud = cloudOf(dir)
        val photos = photos(dir)
        val sweep = File(dir, SessionUpload.SWEEP_DIR).isDirectory
        if (cloud == null && photos.isEmpty() && !sweep) return null
        return Item(dir.name, capturedAt(dir.name, zone) ?: newest(dir), dir, cloud, cloud?.let(PlyCloud::vertexCount), photos, SessionExport.isCopied(dir), sweep)
    }

    /** An expert-mode export (a loose PLY); [inDownload]: its copy is in Download/EasyScanner. */
    fun export(ply: File, inDownload: Boolean, zone: TimeZone = TimeZone.getDefault()): Item {
        val name = ply.name.removeSuffix(".ply")
        return Item(name, capturedAt(name, zone) ?: ply.lastModified(), null, ply, PlyCloud.vertexCount(ply), emptyList(), inDownload)
    }

    /**
     * The local time a capture was named after: sessions are `yyyyMMdd-HHmmss`,
     * expert-mode exports `scan_yyyyMMdd_HHmmss` (MainActivity); null for any
     * other name.
     */
    fun capturedAt(name: String, zone: TimeZone = TimeZone.getDefault()): Long? {
        val m = STAMP.find(name) ?: return null
        val fmt = SimpleDateFormat("yyyyMMddHHmmss", Locale.US).apply {
            timeZone = zone
            isLenient = false
        }
        return try {
            fmt.parse(m.groupValues[1] + m.groupValues[2])?.time
        } catch (_: ParseException) {
            null
        }
    }

    /** The Z-up scan.ply when the session has one, else orbiter-recon's laser.ply (board-centred, also Z up). */
    fun cloudOf(dir: File): File? =
        listOf(SessionExport.SCAN_PLY, "laser.ply").map { File(dir, it) }.firstOrNull { it.isFile && it.length() > 0 }

    fun photos(dir: File): List<File> =
        (File(dir, "photos").listFiles { f -> f.name.endsWith(".jpg") && !f.name.startsWith(".") } ?: emptyArray())
            .sortedBy { it.name }

    /** When the scan last changed; the dot-files the app keeps next to it (export marker, upload state) are not the scan. */
    private fun newest(dir: File): Long =
        dir.walkTopDown().filter { it.isFile && !it.name.startsWith(".") }.maxOfOrNull { it.lastModified() } ?: dir.lastModified()

    private val STAMP = Regex("(?:^|_)(\\d{8})[-_](\\d{6})$")
}

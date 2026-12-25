package com.rawmechatronics.easyscanner

import java.io.File
import java.text.ParseException
import java.text.SimpleDateFormat
import java.util.Locale
import java.util.TimeZone

/**
 * What the app has captured, for the on-phone viewer: the scan sessions
 * (`files/sessions/<id>/`: photos, scan.ply / laser.ply) and the loose
 * expert-mode exports (the PLY files in `files/scans/`), newest first.
 */
object ScanLibrary {
    /**
     * [name]: the session id (`yyyyMMdd-HHmmss`) or the export's file name
     * without `.ply`; [captured]: when it was taken, read from that name (the
     * newest file's time when the name says nothing); [dir]: the session, null
     * for an export; [copied]: a session's `exported.json` marker, or for an
     * export, its copy found in Download/EasyScanner.
     */
    data class Item(
        val name: String,
        val captured: Long,
        val dir: File?,
        val cloud: File?,
        val points: Int?,
        val photos: List<File>,
        val copied: Boolean,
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

    /**
     * A session folder as an item; null when it holds no file of its own (dot-files aside). A folder
     * with neither a cloud nor a photo is still listed, so the gallery can delete it: an older
     * version's laser sweep left only its film, which can run to gigabytes.
     */
    fun session(dir: File, zone: TimeZone = TimeZone.getDefault()): Item? {
        val cloud = cloudOf(dir)
        val photos = photos(dir)
        if (cloud == null && photos.isEmpty() && dir.walkTopDown().none { it.isFile && !it.name.startsWith(".") }) return null
        return Item(dir.name, capturedAt(dir.name, zone) ?: newest(dir), dir, cloud, cloud?.let(PlyCloud::vertexCount), photos, SessionExport.isCopied(dir))
    }

    /** An expert-mode export (a loose PLY); [inDownload]: its copy is in Download/EasyScanner. */
    fun export(ply: File, inDownload: Boolean, zone: TimeZone = TimeZone.getDefault()): Item {
        val name = ply.name.removeSuffix(".ply")
        return Item(name, capturedAt(name, zone) ?: ply.lastModified(), null, ply, PlyCloud.vertexCount(ply), emptyList(), inDownload)
    }

    /**
     * Deletes [item] for good: the session's folder or the export's file, and the
     * raw data kept beside a session (Settings → Keep raw data). Its copy in
     * Download is the user's and stays. False when something was left.
     */
    fun delete(item: Item): Boolean {
        val root = item.root ?: return false
        val ok = root.deleteRecursively()
        item.dir?.let {
            CaptureFiles.of(it).forEach(File::deleteRecursively)
            OpenSessions.forgotten(it)
        }
        return ok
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

    /** The Z-up scan.ply when the session has one, else its laser.ply (board-centred, also Z up). */
    fun cloudOf(dir: File): File? =
        listOf(SessionExport.SCAN_PLY, "laser.ply").map { File(dir, it) }.firstOrNull { it.isFile && it.length() > 0 }

    fun photos(dir: File): List<File> =
        (File(dir, "photos").listFiles { f -> f.name.endsWith(".jpg") && !f.name.startsWith(".") } ?: emptyArray())
            .sortedBy { it.name }

    /** When the scan last changed; dot-files next to it (an older version's upload state) are not the scan. */
    private fun newest(dir: File): Long =
        dir.walkTopDown().filter { it.isFile && !it.name.startsWith(".") }.maxOfOrNull { it.lastModified() } ?: dir.lastModified()

    private val STAMP = Regex("(?:^|_)(\\d{8})[-_](\\d{6})$")
}

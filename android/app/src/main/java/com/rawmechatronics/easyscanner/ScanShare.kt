package com.rawmechatronics.easyscanner

import android.app.Activity
import android.content.ContentUris
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import android.widget.Toast
import java.io.IOException
import java.util.concurrent.Executor

/**
 * Getting a scan out of the app from the viewer. The app's own files are
 * readable only by the app and adb, and the manifest's FileProvider offers
 * only the QR picture's cache folder (Settings → Orbiter), so every hand-over
 * goes through our entries in Download/EasyScanner
 * (MediaStore, no storage permission needed): sharing a PLY shares its copy
 * there, making the copy first when there is none.
 */
object ScanShare {
    /** No registered PLY type; a generic one keeps MediaStore from renaming the file (as MainActivity). */
    const val PLY_MIME = "application/octet-stream"

    /** `Download/EasyScanner/`: what MediaStore keeps as RELATIVE_PATH (with the trailing slash). */
    val BASE = "${Environment.DIRECTORY_DOWNLOADS}/${SessionExport.DOWNLOADS_DIR}/"

    /** Where an item's copy lives in Download: its session folder, or the export itself directly under [BASE]. */
    fun relativeDir(item: ScanLibrary.Item) = if (item.isSession) "$BASE${item.name}/" else BASE

    /**
     * Our entries under Download/EasyScanner, `RELATIVE_PATH + DISPLAY_NAME` →
     * content URI, from one query (pending entries are not listed). Only the
     * app's own entries are visible to it, which are exactly the copies it
     * made. Blocking; off the main thread.
     */
    fun downloads(ctx: Context): Map<String, Uri> {
        val out = HashMap<String, Uri>()
        val cols = arrayOf(MediaStore.Downloads._ID, MediaStore.Downloads.RELATIVE_PATH, MediaStore.Downloads.DISPLAY_NAME)
        runCatching {
            ctx.contentResolver.query(
                MediaStore.Downloads.EXTERNAL_CONTENT_URI, cols,
                "${MediaStore.Downloads.RELATIVE_PATH} LIKE ?", arrayOf("$BASE%"), null,
            )?.use { c ->
                while (c.moveToNext()) {
                    val uri = ContentUris.withAppendedId(MediaStore.Downloads.EXTERNAL_CONTENT_URI, c.getLong(0))
                    out[(c.getString(1) ?: "") + (c.getString(2) ?: "")] = uri
                }
            }
        }
        return out
    }

    /** The file names directly under Download/EasyScanner: the expert-mode exports' copies. */
    fun exportNames(index: Map<String, Uri>): Set<String> =
        index.keys.filter { it.startsWith(BASE) && it.indexOf('/', BASE.length) < 0 }.map { it.substring(BASE.length) }.toSet()

    /**
     * Copy [item] to Download: a session through [SessionExport] (all its
     * files, and its marker), an export as its one PLY. Returns the folder it
     * went to, relative to Download's parent. Blocking.
     */
    fun copy(ctx: Context, item: ScanLibrary.Item): String {
        val dir = item.dir
        if (dir != null) return SessionExport.copyToDownloads(ctx, dir).relativeDir
        val cloud = item.cloud ?: throw IOException("nothing to copy")
        SessionExport.copyOne(ctx, cloud, BASE)
        return BASE + cloud.name
    }

    /**
     * A content URI of [item]'s PLY that other apps may read: its copy in
     * Download when [index] has it; else a session not copied yet is copied
     * whole (as Finish does), and anything else, a copy since removed from
     * Download included, gets its PLY copied back. Blocking.
     */
    fun plyUri(ctx: Context, item: ScanLibrary.Item, index: Map<String, Uri>): Uri {
        val cloud = item.cloud ?: throw IOException("this scan has no cloud")
        val key = relativeDir(item) + cloud.name
        index[key]?.let { return it }
        val dir = item.dir
        if (dir != null && !SessionExport.isCopied(dir)) {
            SessionExport.copyToDownloads(ctx, dir)
            downloads(ctx)[key]?.let { return it }
        }
        return SessionExport.copyOne(ctx, cloud, relativeDir(item))
    }

    /** Where [item]'s copy goes, as the notes show it: `Download/EasyScanner/<id>` or `…/<export>.ply`. */
    fun shownPath(item: ScanLibrary.Item) = if (item.isSession) relativeDir(item).removeSuffix("/") else BASE + (item.cloud?.name ?: item.name)

    /**
     * [copy] on [io] with a note before and after. The copy runs with the
     * application context, so a turn of the phone (the activity recreated)
     * neither stops it nor loses its note; [then] runs on the main thread
     * only while [activity] is still there.
     */
    fun copyWithNotes(activity: Activity, io: Executor, item: ScanLibrary.Item, then: () -> Unit) {
        val app = activity.applicationContext
        if (item.copied) {
            note(app, app.getString(R.string.library_already_copied, shownPath(item)))
            return
        }
        note(app, app.getString(R.string.library_copying))
        io.execute {
            val res = runCatching { copy(app, item) }
            activity.runOnUiThread {
                note(app, res.fold({ app.getString(R.string.library_copied_to, it) }, { app.getString(R.string.library_copy_failed, reason(it)) }))
                if (!activity.isFinishing && !activity.isDestroyed) then()
            }
        }
    }

    /** [plyUri] on [io], then the share sheet; a copy it had to make shows up through [then], as for [copyWithNotes]. */
    fun shareWithNotes(activity: Activity, io: Executor, item: ScanLibrary.Item, index: Map<String, Uri>, then: () -> Unit) {
        val app = activity.applicationContext
        if (index[relativeDir(item) + (item.cloud?.name ?: "")] == null) note(app, app.getString(R.string.library_copying))
        io.execute {
            val res = runCatching { plyUri(app, item, index) }
            activity.runOnUiThread {
                if (activity.isFinishing || activity.isDestroyed) return@runOnUiThread
                res.fold({ send(activity, it) }, { note(app, app.getString(R.string.library_share_failed, reason(it))) })
                then()
            }
        }
    }

    private fun reason(e: Throwable) = e.message ?: e.javaClass.simpleName

    private fun note(ctx: Context, text: String) = Toast.makeText(ctx, text, Toast.LENGTH_LONG).show()

    fun send(activity: Activity, uri: Uri) {
        val send = Intent(Intent.ACTION_SEND)
            .setType(PLY_MIME)
            .putExtra(Intent.EXTRA_STREAM, uri)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        activity.startActivity(Intent.createChooser(send, activity.getString(R.string.share_scan)))
    }
}

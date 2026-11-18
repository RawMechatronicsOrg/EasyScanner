package com.rawmechatronics.easyscanner

import org.json.JSONException
import org.json.JSONObject
import java.io.File
import java.io.IOException

/**
 * Where a session stands with the host, as the gallery shows it and as the
 * uploader finds it again after the app was closed. Kept next to the session
 * in `.upload.json` — a dot-file, so neither the copy to Download nor the
 * upload takes it along. The host stays the authority on what has arrived:
 * this file only remembers what to show and what not to try again.
 */
data class UploadState(
    /** The host the session is going to, or went to. */
    val host: String,
    val phase: Phase,
    /** Photographs the host holds, of [total] the phone holds. */
    val sent: Int = 0,
    val total: Int = 0,
    /** With [Phase.FAILED] and [Phase.WAITING]: why. */
    val reason: String = "",
    /** The clouds as they were last put: name to "size:modified". A cloud is put again when it differs. */
    val clouds: Map<String, String> = emptyMap(),
    val finishedUtc: String = "",
    /**
     * Passes in a row in which the host answered and a file of this session
     * still did not go through, with nothing new arriving. The network may
     * have dropped — or the host does not take that file, which no number of
     * tries will change.
     */
    val stalls: Int = 0,
) {
    enum class Phase {
        /** Asked for (a session from before the host was set, or a retry); not started. */
        QUEUED,
        /** In progress, or interrupted and carrying on by itself: [sent] of [total]. */
        UPLOADING,
        /** Everything so far is on the host; the scan is still open and more will come. */
        OPEN,
        /** Held up by something that passes — no network, the host down: tried again by itself. */
        WAITING,
        /** The host sealed the session with all [total] photographs. */
        DONE,
        /** Refused for a reason that trying again will not change; waits for a retry by hand. */
        FAILED,
    }

    fun toJson(): String = JSONObject()
        .put("host", host).put("phase", phase.name.lowercase())
        .put("sent", sent).put("total", total).put("reason", reason)
        .put("clouds", JSONObject(clouds)).put("finished_utc", finishedUtc).put("stalls", stalls)
        .toString(1)

    companion object {
        const val FILE = ".upload.json"

        fun parse(json: String): UploadState? = try {
            val o = JSONObject(json)
            val clouds = o.optJSONObject("clouds") ?: JSONObject()
            UploadState(
                host = o.getString("host"),
                phase = Phase.valueOf(o.getString("phase").uppercase()),
                sent = o.optInt("sent"), total = o.optInt("total"), reason = o.optString("reason", ""),
                clouds = clouds.keys().asSequence().associateWith { clouds.getString(it) },
                finishedUtc = o.optString("finished_utc", ""),
                stalls = o.optInt("stalls"),
            )
        } catch (_: JSONException) {
            null
        } catch (_: IllegalArgumentException) {
            null
        }

        /** The state kept in [dir], or null when the session was never taken up (or the file is unreadable). */
        fun read(dir: File): UploadState? = try {
            parse(File(dir, FILE).readText())
        } catch (_: IOException) {
            null
        }

        /**
         * Through a temporary file: a reader finds the old state or the new
         * one. The file has a name of its own — the uploader and a request by
         * hand may write at the same moment.
         */
        fun write(dir: File, state: UploadState) {
            val tmp = File.createTempFile(FILE, ".tmp", dir)
            try {
                tmp.writeText(state.toJson())
                if (!tmp.renameTo(File(dir, FILE))) {
                    File(dir, FILE).delete()
                    tmp.renameTo(File(dir, FILE))
                }
            } finally {
                tmp.delete()
            }
        }
    }
}

/**
 * Sends one session directory (`orbiter.native.photo_session.v1`, as the core
 * writes it) to a host, as far as it has got: the session, each photograph
 * with its row, the finished files of a laser sweep (`sweep/`, [SweepFiles]),
 * the cloud snapshots and — once the scan is closed — the finish. It reads
 * the phone's files and never changes them.
 *
 * One call of [sync] is one pass. It starts from what the host says it holds,
 * so a pass after a break, in another process or days later, sends only what
 * is missing and nothing twice. A session that is still being recorded can be
 * synced again and again as it grows.
 */
class SessionUpload(private val host: HostClient) {
    sealed class Result {
        /** The host sealed the session with [photos] photographs and [sweep] sweep files. */
        data class Done(val photos: Int, val finishedUtc: String, val clouds: Map<String, String>, val sweep: Int = 0) : Result()
        /** All [photos] and [sweep] files so far are on the host; the scan is still open. */
        data class Open(val photos: Int, val clouds: Map<String, String>, val sweep: Int = 0) : Result()
        /** Stopped on request after [sent] of [total]. */
        data class Stopped(val sent: Int, val total: Int, val clouds: Map<String, String>) : Result()
        /** The session holds nothing a host takes (yet): [why]. */
        data class Empty(val why: String) : Result()
    }

    /**
     * [closed]: the scan is over and the directory will not change any more.
     * [clouds]: the clouds as last put ([UploadState.clouds]). [progress]
     * hears the files on the host of those on the phone — the photographs
     * and the finished files of `sweep/` — as they go,
     * [cloudsPut] the clouds as put each time one went through — so that a
     * pass that fails later does not put them again; [stop] is asked between
     * files.
     *
     * Throws [HostException]; what was sent before it stays sent.
     */
    fun sync(
        dir: File,
        closed: Boolean,
        clouds: Map<String, String> = emptyMap(),
        progress: (sent: Int, total: Int) -> Unit = { _, _ -> },
        stop: () -> Boolean = { false },
        cloudsPut: (Map<String, String>) -> Unit = {},
    ): Result {
        // The core writes session.json with the first photograph; a scan without photographs has none
        // and is nothing a host takes. It is written in one go but not atomically: half of one waits.
        val sessionFile = File(dir, "session.json")
        if (!sessionFile.isFile) {
            return Result.Empty(if (closed) "no photographs: a host takes photo sessions" else "no photograph yet")
        }
        val sessionJson = sessionFile.readBytes()
        val id = try {
            val o = JSONObject(String(sessionJson, Charsets.UTF_8))
            if (o.optString("schema") != SCHEMA) throw JSONException("schema ${o.optString("schema")}")
            o.getString("session_id")
        } catch (e: JSONException) {
            if (!closed) return Result.Empty("session.json is being written")
            throw HostException(HostException.Kind.REJECTED, "this session's session.json cannot be read (${e.message})", cause = e)
        }

        val rows = rows(dir)
        val sweep = sweepFiles(dir)
        val total = rows.size + sweep.size
        var status = try {
            host.status(id)
        } catch (e: HostException) {
            if (e.kind != HostException.Kind.NO_SESSION) throw e
            host.create(sessionJson)
            HostStatus(finished = false, photos = emptySet(), missing = emptySet(), clouds = emptyMap(), sealedPhotos = null)
        }
        val toSend = rows.filter { it.file !in status.photos }
        // a sweep file never changes once it has its name: one the host holds at another size is
        // not the phone's, and putting it is how the host gets to say so (409)
        val sweepToSend = sweep.filter { status.sweep[it.name] != it.length() }
        var sent = total - toSend.size - sweepToSend.size
        progress(sent, total)
        if (status.finished && toSend.isNotEmpty()) {
            throw HostException(
                HostException.Kind.CONFLICT,
                "the host sealed this session with ${status.sealedPhotos ?: status.photos.size} photographs; the phone holds ${rows.size}", 409,
            )
        }
        if (status.finished && sweepToSend.isNotEmpty()) {
            throw HostException(
                HostException.Kind.CONFLICT,
                "the host sealed this session without sweep/${sweepToSend.first().name} (${sweepToSend.size} sweep files missing)", 409,
            )
        }

        for (row in toSend) {
            if (stop()) return Result.Stopped(sent, total, clouds)
            host.addPhoto(id, row.jpeg, row.line)
            sent++
            progress(sent, total)
        }
        for (file in sweepToSend) {
            if (stop()) return Result.Stopped(sent, total, clouds)
            host.putSweep(id, file.name, file)
            sent++
            progress(sent, total)
        }

        // A cloud is a snapshot: put again when it is not the one put last, or not the size the host has.
        val put = LinkedHashMap(clouds)
        for (name in CLOUDS) {
            val ply = File(dir, name)
            if (!ply.isFile || ply.length() == 0L) continue
            val mark = "${ply.length()}:${ply.lastModified()}"
            if (put[name] == mark && status.clouds[name] == ply.length()) continue
            if (status.finished) {
                // sealed: no cloud can be put any more; what it holds is what it was sealed with
                if (status.clouds[name] == ply.length()) put[name] = mark
                continue
            }
            if (stop()) return Result.Stopped(sent, total, put)
            host.putCloud(id, name, ply)
            put[name] = mark
            cloudsPut(LinkedHashMap(put))
        }

        if (!closed) return Result.Open(rows.size, put, sweep.size)
        if (stop()) return Result.Stopped(sent, total, put)
        // the one end-to-end check: the host seals only if it holds exactly as many rows — and
        // sweep files — as the phone
        val finishedUtc = host.finish(id, rows.size, if (File(dir, SWEEP_DIR).isDirectory) sweep.size else null)
        return Result.Done(rows.size, finishedUtc, put, sweep.size)
    }

    /**
     * The finished files of `sweep/`, in the order they are sent: the video
     * chunks, their frames and the rig log by name, `run.json` last. A file
     * being written has a temporary name (`.video_0002.mp4.part`) and is not
     * one of them; nor is anything else that is not a sweep file's name.
     */
    private fun sweepFiles(dir: File): List<File> =
        (File(dir, SWEEP_DIR).listFiles() ?: emptyArray())
            .filter { it.isFile && SWEEP_NAME.matches(it.name) }
            .sortedWith(compareBy({ it.name == SweepFiles.RUN_JSON }, { it.name }))

    private class Row(val file: String, val jpeg: File, val line: String)

    /**
     * The rows of `photos.jsonl` whose photograph is there. The core renames a
     * JPEG into place and then appends its row, in one write — but a reader in
     * the middle of that write sees part of a line: only whole lines count.
     */
    private fun rows(dir: File): List<Row> {
        val jsonl = File(dir, "photos.jsonl")
        if (!jsonl.isFile) return emptyList()
        val text = jsonl.readText(Charsets.UTF_8)
        val whole = text.substring(0, text.lastIndexOf('\n') + 1)
        return whole.lineSequence().filter { it.isNotBlank() }.mapNotNull { line ->
            val file = try {
                JSONObject(line).getString("file")
            } catch (_: JSONException) {
                return@mapNotNull null
            }
            val jpeg = File(dir, file)
            // a name that would leave the session directory is not a photograph of it
            if (!file.startsWith("photos/") || ".." in file || !jpeg.isFile) null else Row(file, jpeg, line)
        }.toList()
    }

    companion object {
        const val SCHEMA = "orbiter.native.photo_session.v1"
        /** The cloud snapshots a host takes, in the order they are put. */
        val CLOUDS = listOf("laser.ply", "scan.ply")
        /** A laser sweep's files (Orbiter `docs/SWEEP.md`). */
        const val SWEEP_DIR = "sweep"
        /** The names of finished sweep files: numbered with four to six digits, and `run.json`. */
        val SWEEP_NAME = Regex("""video_\d{4,6}\.(mp4|json)|rig_\d{4,6}\.jsonl|run\.json""")
    }
}

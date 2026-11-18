package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.UploadState.Phase
import java.io.File
import java.io.IOException

/**
 * One pass of the uploader over the sessions on the phone: which ones go to
 * the host, in what order, and what is written down about each
 * ([UploadState]). No Android classes: the job that runs it, the network it
 * runs over and the settings come from outside.
 *
 * A session is taken up by itself when it was recorded since the host was
 * set ([autoSinceMs]) — older ones wait to be asked for, so that naming a
 * host does not send every scan ever made. Once taken up it is followed until
 * the host has sealed it, across passes, processes and days.
 *
 * [isOpen] says whether a session is still being recorded in this process:
 * an open one is sent as far as it has got and not sealed.
 */
class UploadQueue(
    private val root: File,
    private val hostUrl: String,
    private val client: HostClient,
    private val autoSinceMs: Long,
    private val isOpen: (String) -> Boolean,
    /** A session being discarded: its directory is still there, and it is not touched. */
    private val isDiscarded: (String) -> Boolean = { false },
) {
    class Outcome(
        /** Something was held up by what passes — the host down, the network gone: run again later. */
        val retryLater: Boolean,
        /** Sessions the host sealed in this pass. */
        val sealed: Int,
    )

    /** [stop] is asked between files; [changed] hears each session whose state was written. */
    fun run(stop: () -> Boolean = { false }, changed: (File) -> Unit = {}): Outcome {
        var sealed = 0
        var later = false
        val sessions = (root.listFiles() ?: emptyArray()).filter { it.isDirectory }.sortedBy { it.name }
        for (dir in sessions) {
            if (stop()) return Outcome(retryLater = true, sealed)
            if (isDiscarded(dir.name)) continue
            val before = UploadState.read(dir)
            if (!wanted(dir, before)) continue
            // a session that was going to another host starts over at this one; the phone's files are the same
            val state = if (before == null || before.host != hostUrl) UploadState(hostUrl, Phase.QUEUED) else before
            fun write(next: UploadState) {
                // a session discarded meanwhile has no directory to write into, or is losing it
                if (!dir.isDirectory || isDiscarded(dir.name)) return
                try {
                    UploadState.write(dir, next)
                    changed(dir)
                } catch (_: IOException) {
                    // the state is for showing; the host knows what it holds
                }
            }

            val closed = !isOpen(dir.name)
            var last = state
            // the host has answered for this session in this pass, and held so many of its photographs then
            var reached = false
            var heldAtFirst = 0
            try {
                val result = SessionUpload(client).sync(
                    dir, closed, state.clouds,
                    progress = { sent, total ->
                        if (!reached) heldAtFirst = sent
                        reached = true
                        last = last.copy(phase = Phase.UPLOADING, sent = sent, total = total, reason = "")
                        write(last)
                    },
                    // a session discarded in the middle of its upload is dropped at the next file
                    stop = { stop() || isDiscarded(dir.name) },
                    // remembered at once: a pass that fails after a cloud went through does not put it again
                    cloudsPut = { last = last.copy(clouds = it) },
                )
                when (result) {
                    // what is counted is files: the photographs and a sweep's files
                    is SessionUpload.Result.Done -> {
                        val files = result.photos + result.sweep
                        write(UploadState(hostUrl, Phase.DONE, files, files, clouds = result.clouds, finishedUtc = result.finishedUtc))
                        sealed++
                    }
                    is SessionUpload.Result.Open -> {
                        val files = result.photos + result.sweep
                        write(UploadState(hostUrl, Phase.OPEN, files, files, clouds = result.clouds))
                    }
                    is SessionUpload.Result.Stopped -> {
                        if (isDiscarded(dir.name)) continue
                        write(UploadState(hostUrl, Phase.UPLOADING, result.sent, result.total, clouds = result.clouds, stalls = state.stalls))
                        return Outcome(retryLater = true, sealed)
                    }
                    is SessionUpload.Result.Empty -> {
                        // asked for by hand and nothing to send: say why; taken up by itself: wait for a photograph
                        if (closed && before != null) write(state.copy(phase = Phase.FAILED, reason = result.why))
                    }
                }
            } catch (e: HostException) {
                when (e.kind) {
                    HostException.Kind.RETRY, HostException.Kind.NO_SESSION -> {
                        // One thing ends the pass: a host that does not answer at all. That is the
                        // same for every session, and time will tell. So when a request got no answer
                        // — the session's first, or a connection that broke later — the host is asked
                        // once more, for nothing in particular.
                        val broke = e.httpCode == 0 && e.cause !is java.net.SocketTimeoutException
                        val unanswered = e.httpCode == 0 && (!reached || broke)
                        if (unanswered && !client.answers()) {
                            write(last.copy(phase = Phase.WAITING, reason = e.message.orEmpty()))
                            return Outcome(retryLater = true, sealed)
                        }
                        // The host is there. Whatever did not go through holds up this session and
                        // never the ones after it: each of them is asked for in its turn, and the pass
                        // comes back later.
                        //
                        // Whether to give the session up is another question. What the host says (it is
                        // unwell, busy, cannot store) and an answer that takes too long pass with time,
                        // however long. A connection that broke on a file, with the host answering
                        // before it and after it, is what a host looks like that does not take that
                        // file — and no number of tries changes that.
                        val arrived = reached && (last.sent > heldAtFirst || last.clouds != state.clouds)
                        val stalls = if (arrived) 0 else if (reached && broke) state.stalls + 1 else state.stalls
                        if (stalls >= MAX_STALLS) {
                            write(last.copy(phase = Phase.FAILED, stalls = 0, reason = "the host answers, but a file of this scan did not go through $stalls times in a row (${e.message})"))
                        } else {
                            write(last.copy(phase = Phase.WAITING, stalls = stalls, reason = e.message.orEmpty()))
                            later = true
                        }
                    }
                    // nothing passes until the token in Settings is right; changing it starts a pass
                    HostException.Kind.UNAUTHORIZED -> {
                        write(last.copy(phase = Phase.WAITING, reason = e.message.orEmpty()))
                        return Outcome(retryLater = false, sealed)
                    }
                    // this session and this host disagree: trying again will not change it
                    HostException.Kind.CONFLICT, HostException.Kind.REJECTED ->
                        write(last.copy(phase = Phase.FAILED, reason = e.message.orEmpty()))
                }
            } catch (e: IOException) {
                // a file of the session could not be read: the scan may be writing it, or it was
                // discarded. It holds up this session only; one that is still there is tried again.
                write(last.copy(phase = Phase.WAITING, reason = "a file of this scan could not be read (${e.message})"))
                if (dir.isDirectory) later = true
            }
        }
        return Outcome(retryLater = later, sealed)
    }

    private fun wanted(dir: File, state: UploadState?): Boolean = when {
        state == null -> File(dir, "session.json").let { it.isFile && it.lastModified() >= autoSinceMs }
        // sealed, or refused for good: only asking for it again by hand takes it up
        state.phase == Phase.DONE || state.phase == Phase.FAILED -> false
        else -> true
    }

    companion object {
        /** So many passes with the host answering and nothing new of a session arriving, and it waits for a retry by hand. */
        const val MAX_STALLS = 5

        /** Asks for [dir] to be uploaded to [hostUrl], whatever became of it before: a retry, or a session from before the host was set. */
        fun request(dir: File, hostUrl: String) {
            val had = UploadState.read(dir)
            UploadState.write(dir, UploadState(hostUrl, Phase.QUEUED, clouds = had?.takeIf { it.host == hostUrl }?.clouds ?: emptyMap()))
        }
    }
}

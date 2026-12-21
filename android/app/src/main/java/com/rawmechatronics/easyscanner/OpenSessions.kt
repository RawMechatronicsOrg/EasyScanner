package com.rawmechatronics.easyscanner

import java.io.File
import java.util.concurrent.ConcurrentHashMap

/**
 * The scan sessions of this process that are still being recorded or are
 * being thrown away, by directory name. The scan screen opens and closes
 * them; the gallery does not delete one that is open, and the camera for a
 * PC does not start while a scan of the app's own is.
 */
object OpenSessions {
    /** Sessions being recorded in this process. */
    private val open = ConcurrentHashMap.newKeySet<String>()
    /** Sessions being deleted: their files are still there, but they are going. */
    private val discarded = ConcurrentHashMap.newKeySet<String>()

    /** A scan session was opened in [dir]. */
    fun opened(dir: File) {
        open += dir.name
    }

    /** The core has closed the session and written its last files. */
    fun closed(dir: File) {
        open -= dir.name
    }

    /** The session is being thrown away: its files are going. */
    fun discarding(dir: File) {
        discarded += dir.name
    }

    /** The session came to nothing: never opened, or discarded and gone. */
    fun forgotten(dir: File) {
        open -= dir.name
        discarded -= dir.name
    }

    fun isOpen(name: String) = name in open

    fun isDiscarded(name: String) = name in discarded

    /** A scan session of the app's own is open. */
    fun anyOpen() = open.isNotEmpty()
}

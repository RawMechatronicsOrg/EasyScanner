package com.rawmechatronics.easyscanner

import java.io.File
import java.util.concurrent.ConcurrentHashMap

/**
 * The scan sessions of this process that are still being recorded, by
 * directory name. The scan screen opens and closes them; the gallery does
 * not delete one that is open, and the camera for a PC does not start while
 * a scan of the app's own is.
 */
object OpenSessions {
    private val open = ConcurrentHashMap.newKeySet<String>()

    /** A scan session was opened in [dir]. */
    fun opened(dir: File) {
        open += dir.name
    }

    /** The core has closed the session and written its last files. */
    fun closed(dir: File) {
        open -= dir.name
    }

    /** The session came to nothing: never opened, or discarded and gone. */
    fun forgotten(dir: File) {
        open -= dir.name
    }

    fun isOpen(name: String) = name in open

    /** A scan session of the app's own is open. */
    fun anyOpen() = open.isNotEmpty()
}

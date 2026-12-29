package com.rawmechatronics.easyscanner

import java.io.File
import java.io.IOException
import java.io.Writer

/** Where a [ClockLogger]'s exchanges go. Called from any thread. */
interface ClockSink {
    fun add(x: ClockExchange)

    /** An exchange failed at camera time [nowNs]. */
    fun rotateIfDue(nowNs: Long) {}

    /** Nothing more is taken. */
    val closed: Boolean get() = false
}

/** A stream's clock exchanges between two `STATUS`es (`docs/STREAM.md`), the newest [max] of them. */
class ClockBatch(private val max: Int = 100) : ClockSink {
    private val waiting = ArrayDeque<ClockExchange>()

    @Synchronized
    override fun add(x: ClockExchange) {
        waiting.addLast(x)
        if (waiting.size > max) waiting.removeFirst()
    }

    /** Those since the last call, the oldest first. */
    @Synchronized
    fun take(): List<ClockExchange> = waiting.toList().also { waiting.clear() }
}

/**
 * A recording's clock exchanges on disk (`docs/HOSTED.md`,
 * "clock_NNNN.jsonl"): one `x` line per exchange that worked, in the order
 * made. A file is closed once [fileNs] of camera time has passed since its
 * first line, and the next line begins the next file; a time without
 * exchanges makes no file. Each is written as `.clock_NNNN.jsonl.part` and
 * renamed into place when closed.
 *
 * Every method may be called from any thread.
 */
class ClockLog(private val dir: File, private val fileNs: Long) : ClockSink {
    private var out: Writer? = null
    private var part: File? = null
    private var number = 0
    private var openedNs = 0L

    /** Files closed and renamed into place. */
    @get:Synchronized var files = 0
        private set
    /** Exchanges written. */
    @get:Synchronized var exchanges = 0L
        private set
    /** The round trip of the latest exchange written. */
    @get:Synchronized var lastDelayNs: Long? = null
        private set
    @get:Synchronized override var closed = false
        private set

    /** Writes [x]; its `t4` is the time it counts at for the files. */
    @Synchronized
    override fun add(x: ClockExchange) {
        if (closed) return
        rotateIfDue(x.t4Ns)
        val w = out ?: open(x.t4Ns)
        w.write(x.line())
        w.write("\n")
        exchanges++
        lastDelayNs = x.delayNs
    }

    /** Closes the file under way when its time is up; the next line begins the next one. */
    @Synchronized
    override fun rotateIfDue(nowNs: Long) {
        if (out != null && nowNs - openedNs >= fileNs) closeFile()
    }

    /** Closes the last file. Nothing is written after this. */
    @Synchronized
    fun close() {
        closed = true
        closeFile()
    }

    private fun open(nowNs: Long): Writer {
        number++
        val f = File(dir, FilmFiles.partName(FilmFiles.name(PREFIX, number, EXT)))
        val w = f.bufferedWriter(Charsets.UTF_8)
        part = f
        out = w
        openedNs = nowNs
        return w
    }

    private fun closeFile() {
        val w = out ?: return
        val f = part!!
        out = null
        part = null
        w.close()
        FilmFiles.publish(f, FilmFiles.name(PREFIX, number, EXT))
        files++
    }

    companion object {
        const val PREFIX = "clock"
        const val EXT = "jsonl"
    }
}

/**
 * Makes the exchanges of a recording or a stream on a thread of its own and
 * gives the ones that work to [log]: [burst] attempts [burstPeriodMs] apart
 * first, which give the host's clock fit a good start, then one about every
 * [periodMs] until [stop], which makes one more. An exchange that fails is
 * counted and the next one tried; the log shows the hole by its times.
 *
 * [exchange] is [ClockClient.exchange] bound to the camera's clock, which
 * [clock] reads too.
 */
class ClockLogger(
    private val log: ClockSink,
    private val exchange: () -> ClockExchange,
    private val clock: () -> Long,
    private val periodMs: Long = PERIOD_MS,
    private val burstPeriodMs: Long = BURST_PERIOD_MS,
) {
    @Volatile private var running = false
    private var thread: Thread? = null

    /** Exchanges of the burst still to come. */
    @Volatile var burstLeft = 0
        private set
    /** Exchanges that failed since the start. */
    @Volatile var failed = 0L
        private set
    /** Why the latest exchange failed; null once one works again. */
    @Volatile var lastError: String? = null
        private set
    /** Why the log cannot go on: the phone's storage failed. */
    @Volatile var fatal: String? = null
        private set

    fun start(burst: Int) {
        check(thread == null) { "started already" }
        burstLeft = burst
        running = true
        thread = Thread({ loop() }, "clock-exchanges").apply { start() }
    }

    /** Ends the exchanges: the thread is waited for, then one last exchange is made; without [last], neither. */
    fun stop(last: Boolean = true) {
        running = false
        burstLeft = 0
        if (!last) {
            thread?.interrupt()
            return
        }
        thread?.let {
            it.interrupt()
            it.join(5000)
        }
        thread = null
        if (fatal == null && !log.closed) once()
    }

    private fun loop() {
        while (running) {
            val began = System.nanoTime()
            once()
            val wait = (if (burstLeft > 0) burstPeriodMs else periodMs) - (System.nanoTime() - began) / 1_000_000L
            if (wait > 0) {
                try {
                    Thread.sleep(wait)
                } catch (_: InterruptedException) {
                    return
                }
            }
        }
    }

    private fun once() {
        try {
            // the burst counts attempts: a reference that refuses is not asked every 25 ms for the whole recording
            if (burstLeft > 0) burstLeft--
            val x = try {
                exchange()
            } catch (e: ClockException) {
                failed++
                lastError = e.message
                log.rotateIfDue(clock())
                return
            } catch (e: RuntimeException) {
                // the platform's connection, cut off by the watchdog while it was being read, may throw others
                failed++
                lastError = "the exchange broke off (${e.message ?: e.javaClass.simpleName})"
                log.rotateIfDue(clock())
                return
            }
            log.add(x)
            lastError = null
        } catch (e: IOException) {
            // the phone's storage: nothing more can be logged
            fatal = "the clock log cannot be written (${e.message})"
            lastError = fatal
            running = false
        }
    }

    companion object {
        const val PERIOD_MS = 100L
        const val BURST_PERIOD_MS = 25L
        /** Exchanges in quick succession after the open's: what [start] is given. */
        const val BURST = 20
    }
}

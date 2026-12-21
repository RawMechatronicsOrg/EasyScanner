package com.rawmechatronics.easyscanner

import org.json.JSONObject
import java.io.File
import java.io.Writer

/**
 * The rig's half of a sweep on disk: `sweep/rig_NNNN.jsonl`, one JSON object
 * per line in the order the phone received them (Orbiter `docs/SWEEP.md`):
 *
 * - `x`  one clock exchange per poll of `GET /poses`;
 * - `s`  one machine sample, copied from the reply;
 * - `ev` one rig event, written once: the rig repeats its last events in
 *        every reply, so an event already written (the same `t_us`, `what`
 *        and value: a lease running out switches the light and the laser off
 *        in the same microsecond) is not written again;
 * - `gap` samples the rig's ring lost before the phone asked for them;
 * - `cmd` a command the phone sent, with the phone time just before sending;
 * - `reboot` the rig restarted — its `boot` changed, its sequence or its
 *        clock went backwards: ESP times before and after are different
 *        clocks. It ends the segment it was found in, and comes before any
 *        record of the new clock.
 *
 * A segment is closed every [segmentNs] on the phone's clock (the camera's)
 * and a new one begins with the next record: written as `.rig_NNNN.jsonl.part`
 * and renamed into place when closed, it is handed to [onSegment] for the
 * upload. A stretch in which nothing arrives writes no empty segment.
 *
 * It also follows the table for the run: the latest angles, and how far the
 * azimuth has turned since [mark], across the wrap at 360°.
 *
 * Every method may be called from any thread.
 */
class PoseLog(
    private val dir: File,
    private val segmentNs: Long,
    private val onSegment: (File) -> Unit = {},
) {
    private var out: Writer? = null
    private var part: File? = null
    private var number = 0
    private var openedNs = 0L

    /** The last sequence number written; null before the first sample and after a reboot. */
    private var after: Long? = null
    /** The rig's clock at the last reply: a rig that restarted answers with less. */
    private var lastT3Us: Long? = null
    /** The rig's `boot` at the last reply that had one. */
    private var lastBoot: Long? = null
    private val seenEvents = HashSet<RigPoses.Event>()

    private var previousAz: Double? = null
    private var turned = 0.0
    private var marked = false

    /** Segments closed and renamed into place. */
    @get:Synchronized var segments = 0
        private set
    @get:Synchronized var samples = 0L
        private set
    @get:Synchronized var reboots = 0
        private set
    @get:Synchronized var latestAzDeg: Double? = null
        private set
    @get:Synchronized var latestElDeg: Double? = null
        private set
    /** The flags of the latest sample: `1` laser on, `2` AZ spinning, … */
    @get:Synchronized var latestFlags: Int? = null
        private set
    /** The phone's clock when the latest sample arrived; null before the first. */
    @get:Synchronized var latestSampleNs: Long? = null
        private set
    /** The round trip of the latest exchange. */
    @get:Synchronized var lastDelayNs: Long? = null
        private set
    @get:Synchronized var closed = false
        private set

    /** What to ask `GET /poses` for next: the last sequence number held. */
    @Synchronized
    fun after(): Long? = after

    /**
     * Writes the records of one reply to `GET /poses?after=[asked]`. The
     * reply's `t4` is the time it counts at for the segments.
     */
    @Synchronized
    fun poll(reply: RigPoses, asked: Long?) {
        if (closed) return
        rotateIfDue(reply.t4Ns)
        // the rig restarted: another boot, or its sequence and its clock begun again at 0 (firmware
        // without `boot` says it only that way)
        val rebooted = (reply.boot != null && lastBoot != null && reply.boot != lastBoot) ||
            (asked != null && reply.last != null && reply.last < asked) ||
            (lastT3Us != null && reply.t2Us < lastT3Us!!)
        if (rebooted) {
            closeSegment()
            write(reply.t4Ns, """{"k":"reboot","t_ns":${reply.t4Ns}}""")
            after = null
            seenEvents.clear()
            // the angle before the restart is not where the turn goes on from
            previousAz = null
            reboots++
        }
        val boot = reply.boot?.let { ",\"boot\":$it" } ?: ""
        write(reply.t4Ns, """{"k":"x","t1_ns":${reply.t1Ns},"t2_us":${reply.t2Us},"t3_us":${reply.t3Us},"t4_ns":${reply.t4Ns}$boot}""")
        lastT3Us = reply.t3Us
        reply.boot?.let { lastBoot = it }
        lastDelayNs = reply.delayNs
        val held = if (rebooted) null else asked
        if (held != null && reply.first != null && reply.first > held + 1) {
            write(reply.t4Ns, """{"k":"gap","after":$held,"first":${reply.first}}""")
        }
        for (s in reply.samples) {
            val last = after
            if (last != null && s.seq <= last) continue
            write(
                reply.t4Ns,
                """{"k":"s","seq":${s.seq},"t_us":${s.tUs},"az":${s.azDeg},"el":${s.elDeg},"az_steps":${s.azSteps},"el_steps":${s.elSteps},"f":${s.flags}}""",
            )
            after = s.seq
            samples++
            previousAz?.let { if (marked) turned += RigLevel.wrap180(s.azDeg - it) }
            previousAz = s.azDeg
            latestAzDeg = s.azDeg
            latestElDeg = s.elDeg
            latestFlags = s.flags
            latestSampleNs = reply.t4Ns
        }
        for (e in reply.events) {
            if (!seenEvents.add(e)) continue
            write(reply.t4Ns, """{"k":"ev","t_us":${e.tUs},"what":${JSONObject.quote(e.what)},"v":${e.value}}""")
        }
    }

    /** A command the phone is about to send; [tNs] on the camera's clock. */
    @Synchronized
    fun cmd(tNs: Long, what: String, body: JSONObject) {
        if (closed) return
        rotateIfDue(tNs)
        write(tNs, """{"k":"cmd","t_ns":$tNs,"what":${JSONObject.quote(what)},"body":$body}""")
    }

    /** Closes the segment when its time is up; the next record begins the next one. */
    @Synchronized
    fun rotateIfDue(nowNs: Long) {
        if (out != null && nowNs - openedNs >= segmentNs) closeSegment()
    }

    /** Starts counting the azimuth's turn from here; returns the azimuth now, null before the first sample. */
    @Synchronized
    fun mark(): Double? {
        marked = true
        turned = 0.0
        return latestAzDeg
    }

    /** How far the azimuth has turned since [mark], either way, in degrees. */
    @Synchronized
    fun turnedDeg(): Double = Math.abs(turned)

    /** Closes the last segment. Nothing is written after this. */
    @Synchronized
    fun close() {
        closeSegment()
        closed = true
    }

    private fun write(nowNs: Long, line: String) {
        val w = out ?: open(nowNs)
        w.write(line)
        w.write("\n")
    }

    private fun open(nowNs: Long): Writer {
        number++
        val f = File(dir, SweepFiles.partName(SweepFiles.name(PREFIX, number, EXT)))
        val w = f.bufferedWriter(Charsets.UTF_8)
        part = f
        out = w
        openedNs = nowNs
        return w
    }

    private fun closeSegment() {
        val w = out ?: return
        val f = part!!
        out = null
        part = null
        w.close()
        val done = SweepFiles.publish(f, SweepFiles.name(PREFIX, number, EXT))
        segments++
        onSegment(done)
    }

    companion object {
        const val PREFIX = "rig"
        const val EXT = "jsonl"
    }
}

/**
 * Polls `GET /poses` on a thread of its own, about every [periodMs], and
 * writes what comes back into a [PoseLog]. A reply that is full (as many
 * samples as were asked for) is followed by the next request at once, until
 * the phone has caught up with the rig. [burst] polls with `max=0` — pure
 * clock exchanges, quicker in a row — come first and give the clock fit a
 * good start. A poll that fails is noted and the next one tried; the log
 * shows the hole by its times.
 *
 * [poll] is `RigClient.poses` bound to the rig and the camera's clock.
 */
class PoseLogger(
    private val log: PoseLog,
    private val poll: (after: Long?, max: Int) -> RigPoses,
    private val clock: () -> Long,
    private val periodMs: Long = PERIOD_MS,
    private val burstPeriodMs: Long = BURST_PERIOD_MS,
) {
    @Volatile private var running = false
    private var thread: Thread? = null

    /** `max=0` polls still to come. */
    @Volatile var burstLeft = 0
        private set
    @Volatile var polls = 0L
        private set
    /** Polls in a row that failed. */
    @Volatile var failures = 0
        private set
    @Volatile var lastError: String? = null
        private set
    /** Why the log cannot go on: the phone's storage failed. */
    @Volatile var fatal: String? = null
        private set

    fun start(burst: Int) {
        check(thread == null) { "started already" }
        burstLeft = burst
        running = true
        thread = Thread({ loop() }, "sweep-poses").apply { start() }
    }

    /** Ends the polling: the thread is waited for, then one last poll fetches what came since. */
    fun stop() {
        running = false
        burstLeft = 0
        thread?.let {
            it.interrupt()
            it.join(5000)
        }
        thread = null
        if (fatal != null || log.closed) return
        repeat(FINAL_POLLS) { if (!once()) return }
    }

    private fun loop() {
        while (running) {
            val began = System.nanoTime()
            val full = once()
            if (full) continue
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

    /** One poll; true when the reply was full and more is waiting on the rig. */
    private fun once(): Boolean {
        val burst = burstLeft > 0
        val max = if (burst) 0 else RigClient.POSES_MAX
        val asked = log.after()
        return try {
            val r = try {
                poll(asked, max)
            } catch (e: RigException) {
                failures++
                lastError = e.message
                log.rotateIfDue(clock())
                return false
            }
            log.poll(r, asked)
            polls++
            failures = 0
            lastError = null
            if (burst) burstLeft--
            !burst && r.samples.size >= max
        } catch (e: java.io.IOException) {
            // the phone's storage: nothing more can be logged, and the sweep has to end
            fatal = "the rig log cannot be written (${e.message})"
            running = false
            false
        }
    }

    companion object {
        const val PERIOD_MS = 100L
        const val BURST_PERIOD_MS = 25L
        /** Pure clock exchanges before anything else: what [start] is usually given. */
        const val BURST = 20
        /** At most so many polls at the end, to catch up with the rig. */
        const val FINAL_POLLS = 8
    }
}

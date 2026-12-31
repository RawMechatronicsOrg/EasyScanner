package com.rawmechatronics.easyscanner

import android.graphics.SurfaceTexture
import android.media.MediaCodec
import android.media.MediaFormat
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.view.Surface
import java.util.concurrent.atomic.AtomicInteger

/**
 * The film of the room as an engine draws it on the PC (`docs/STREAM.md`, "PICTURE"), decoded by the phone's own chip onto a texture that [RoomView] draws with. Each
 * picture is shown as it comes: none waits for the next.
 *
 * What came is kept by its number, which is the picture's time in the decoder: so it is known from where the one was drawn that lies on the texture now.
 */
class RoomFilm(private val note: FilmNote) {
    /** What lies on the texture: the picture it is of, when that came, and how its corners lie on it. */
    class Shown(val picture: StreamMessage.Picture, val atNs: Long) {
        val corners = FloatArray(16)
    }

    private val thread = HandlerThread("room-film").apply { start() }
    private val hand = Handler(thread.looper)
    private val ready = AtomicInteger()

    // the thread's own
    private var codec: MediaCodec? = null
    private var size = 0 to 0
    private var last = 0L
    private val waiting = ArrayDeque<StreamMessage.Picture>()
    private val free = ArrayDeque<Int>()
    private var failures = 0
    private var surface: Surface? = null

    // the drawing thread's
    private var texture: SurfaceTexture? = null
    private var shown: Shown? = null

    private val came = HashMap<Long, Shown>()

    /** A picture that came at [atNs], by the stream's thread. */
    fun put(m: StreamMessage.Picture, atNs: Long) {
        hand.post {
            if (failures > MOST_FAILURES || surface == null) return@post
            // numbers that begin anew are another film's: the engine was begun anew
            if (m.key && (codec == null || size != m.width to m.height || m.number <= last)) begin(m)
            if (codec == null || (note.needsKey && !m.key)) {
                note.needsKey = true
                return@post
            }
            if (m.key) note.needsKey = false
            last = m.number
            synchronized(came) {
                came[m.number] = Shown(m, atNs)
                if (came.size > KEPT) came.keys.sorted().take(came.size - KEPT).forEach { came.remove(it) }
            }
            waiting.addLast(m)
            if (waiting.size > BEHIND) {
                // the decoder does not keep up: from the next that stands by itself on
                waiting.clear()
                note.needsKey = true
            }
            feed()
        }
    }

    private fun feed() {
        val c = codec ?: return
        while (waiting.isNotEmpty() && free.isNotEmpty()) {
            val m = waiting.removeFirst()
            val i = free.removeFirst()
            try {
                val b = c.getInputBuffer(i) ?: continue
                if (m.data.size > b.capacity()) {
                    note.needsKey = true
                    free.addFirst(i)
                    continue
                }
                b.clear()
                b.put(m.data)
                c.queueInputBuffer(i, 0, m.data.size, time(m.number), if (m.key) MediaCodec.BUFFER_FLAG_KEY_FRAME else 0)
            } catch (e: IllegalStateException) {
                failed(e)
                return
            }
        }
    }

    private fun begin(m: StreamMessage.Picture) {
        end()
        synchronized(came) { came.clear() }
        size = m.width to m.height
        try {
            val f = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, m.width, m.height + m.height / StreamProtocol.PICTURE_PARTS)
            // it is not to wait for pictures that come later; each maker has a word of its own for it, and one that is not known does no harm
            if (Build.VERSION.SDK_INT >= 30) f.setInteger(MediaFormat.KEY_LOW_LATENCY, 1)
            for (k in listOf("vendor.rtc-ext-dec-low-latency.enable", "vendor.low-latency.enable", "vdec-lowlatency")) f.setInteger(k, 1)
            f.setInteger(MediaFormat.KEY_PRIORITY, 0)
            f.setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, 1 shl 20)
            val c = MediaCodec.createDecoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
            codec = c
            c.setCallback(object : MediaCodec.Callback() {
                override fun onInputBufferAvailable(c: MediaCodec, i: Int) {
                    if (c !== codec) return
                    free.addLast(i)
                    feed()
                }

                override fun onOutputBufferAvailable(c: MediaCodec, i: Int, info: MediaCodec.BufferInfo) {
                    if (c !== codec) return
                    try {
                        c.releaseOutputBuffer(i, true)
                    } catch (e: IllegalStateException) {
                        failed(e)
                    }
                }

                override fun onError(c: MediaCodec, e: MediaCodec.CodecException) {
                    if (c === codec) failed(e)
                }

                override fun onOutputFormatChanged(c: MediaCodec, f: MediaFormat) = Unit
            }, hand)
            c.configure(f, surface, null, 0)
            c.start()
            Log.i(TAG, "the room's film: ${c.name}, ${m.width} x ${m.height}")
        } catch (e: Exception) {
            failed(e)
        }
    }

    private fun failed(e: Exception) {
        failures++
        Log.w(TAG, "the room's film breaks off", e)
        note.needsKey = true
        if (failures > MOST_FAILURES) note.broken = true
        end()
    }

    private fun end() {
        val c = codec ?: return
        codec = null
        waiting.clear()
        free.clear()
        try {
            c.release()
        } catch (e: IllegalStateException) {
            Log.w(TAG, "the film's decoder does not end", e)
        }
    }

    /** Pictures come onto [name], a texture of the drawing thread's, from now on; what was there before is gone. */
    fun onto(name: Int) {
        val old = texture
        val t = SurfaceTexture(name)
        texture = t
        shown = null
        ready.set(0)
        t.setOnFrameAvailableListener({ ready.incrementAndGet() }, hand)
        hand.post {
            end()
            surface?.release()
            old?.release()
            surface = Surface(t)
            note.needsKey = true
        }
    }

    /** The newest picture, on the texture now; null before the first. By the drawing thread. */
    fun latest(): Shown? {
        val t = texture ?: return null
        var n = ready.getAndSet(0)
        if (n == 0) return shown
        while (n-- > 0) t.updateTexImage()
        val now = synchronized(came) { came.remove(number(t.timestamp)) } ?: return shown
        t.getTransformMatrix(now.corners)
        shown = now
        return now
    }

    /** The last word: the decoder and its thread go. */
    fun close() {
        hand.post {
            end()
            surface?.release()
            surface = null
            texture?.release()
            thread.quitSafely()
        }
    }

    companion object {
        private const val TAG = "RoomFilm"
        private const val MOST_FAILURES = 3
        /** So many pictures not yet in the decoder, and it is behind. */
        private const val BEHIND = 8
        private const val KEPT = 64
        /** A picture's number as the decoder's time, µs, and back from the texture's, ns. */
        private const val APART_US = 33_333L

        private fun time(number: Long) = number * APART_US
        private fun number(ns: Long) = ns / 1000 / APART_US
    }
}

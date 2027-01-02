package com.rawmechatronics.easyscanner

import android.annotation.SuppressLint
import android.content.Context
import android.opengl.GLES11Ext
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * The camera's picture as large as the view, and over it what the PC has
 * of the room by now ([RoomLayer], `docs/HOSTED.md`, "The room over the picture").
 *
 * A picture is drawn when the camera gives one, thirty times a second at the most, never without one. First the dots of the
 * room, as the lens sees them from the pose moved on to this picture's moment, into a small picture of their own: how far they
 * are, then how much of the view they cover, the near ones hiding the far ones. A surface that is seen from behind hides what lies behind it and covers nothing: that side was
 * not scanned. That small picture is made soft, and says for each pixel of the large one how much of the wash it gets.
 *
 * With [RoomLook.MODEL] the room comes as a film that an engine on the PC draws ([RoomFilm]). Each of its pictures says from where it was drawn, how much of it is covered and how
 * far all of it is: so it is laid where the phone looks now, whatever that did since. While it comes the dots are not drawn; when it stops they are there at once.
 *
 * OpenGL ES 3. The camera's pictures come over [RoomPictures], on the preview's own thread: the film knows nothing of it.
 */
@SuppressLint("ViewConstructor")
class RoomView(context: Context, private val layer: RoomLayer, private val pictures: RoomPictures, turn: Int, clock: () -> Long) : GLSurfaceView(context) {
    private val imu = SensorHead.imu(context).cursor(listOf(ImuSource.KIND_GYRO), owner = this)
    private val film = RoomFilm(layer.note)
    private val renderer = Renderer(layer, film, pictures, turn, clock) { imu.drain { _, n, ts, xyz -> for (i in 0 until n) layer.ahead.gyro.add(ts[i], xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]) } }

    /** Called on the drawing thread when this phone cannot draw it, with the reason. */
    var onFailed: ((String) -> Unit)?
        get() = renderer.onFailed
        set(value) {
            renderer.onFailed = value
        }

    init {
        setEGLContextClientVersion(3)
        setEGLConfigChooser(8, 8, 8, 0, 0, 0)
        setRenderer(renderer)
        renderMode = RENDERMODE_WHEN_DIRTY
        if (imu.sensors.isNotEmpty()) imu.listen(GYRO_HZ)
        pictures.onPicture = { requestRender() }
        layer.film = film::put
        renderer.onSlow = {
            post {
                fine = SLOW_PX
                resize(width, height)
            }
        }
    }

    /** The shorter side of what is drawn, px. */
    private var fine = DRAWN_PX

    override fun onSizeChanged(w: Int, h: Int, oldW: Int, oldH: Int) {
        super.onSizeChanged(w, h, oldW, oldH)
        resize(w, h)
    }

    /** No finer than what it is made of: the camera's small picture and the film have fewer pixels than the screen, whose own scaling costs nothing. */
    private fun resize(w: Int, h: Int) {
        val k = min(1f, fine / min(w, h).coerceAtLeast(1))
        holder.setFixedSize((w * k).toInt().coerceAtLeast(1), (h * k).toInt().coerceAtLeast(1))
    }

    /** The last word: nothing is drawn, and nothing listened to, from now on. */
    fun end() {
        pictures.onPicture = null
        layer.film = null
        imu.stopListening()
        onPause()
        film.close()
    }

    private class Renderer(private val layer: RoomLayer, private val film: RoomFilm, private val pictures: RoomPictures, turn: Int, private val clock: () -> Long, private val feel: () -> Unit) : GLSurfaceView.Renderer {
        private val turn = ((turn % 360) + 360) % 360
        @Volatile var onFailed: ((String) -> Unit)? = null
        /** Called once, on the drawing thread, when this phone is too slow for thirty of the engine's pictures a second. */
        @Volatile var onSlow: (() -> Unit)? = null
        private var slow = 0
        private var failed = false

        private var dots = Program(0)
        private var soften = Program(0)
        private var picture = Program(0)
        /** The planes' textures, and the two small pictures. */
        private val planes = IntArray(3)
        private val small = IntArray(2)
        private var filmed = 0
        /** The mesh the picture is drawn with: the lens bends, and each of its places has a ray of its own. */
        private var mesh = 0
        private var corners = 0
        /** How much of the engine's picture is seen in the place of the dots' wash. */
        private val model = Cover()
        private var lastFilm = -1L
        /** The look that was asked for last: it goes on while the layer is taken away. */
        private var look = RoomLook.MODEL
        private val frames = IntArray(2)
        private var depth = 0
        private var quad = 0
        private var sizeOfPlanes = Triple(0, 0, 0)
        private var smallW = 0
        private var smallH = 0
        private var viewW = 1
        private var viewH = 1

        /** A block on the chip. */
        private class Stored(val buffer: Int, val block: RoomPieces.Packed)

        /** A program and where its values go. */
        private class Program(val id: Int) {
            private val places = HashMap<String, Int>()

            fun at(name: String) = places.getOrPut(name) { GLES30.glGetUniformLocation(id, name) }
        }

        private val stored = HashMap<Long, Stored>()
        private var lastPose = 0L
        private var lastTs = Long.MIN_VALUE
        private val matrix = FloatArray(9)
        /** Dots nearer to one another than this in the small picture are left out, px: more of them where the phone does not keep up. */
        private var densest = DENSEST_PX

        override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
            try {
                dots = program(DOTS_VERTEX, DOTS_FRAGMENT)
                soften = program(QUAD_VERTEX, SOFTEN_FRAGMENT)
                picture = try {
                    program(PICTURE_VERTEX, "#version 300 es\n#extension GL_OES_EGL_image_external_essl3 : require\n#define FILM\n" + PICTURE_FRAGMENT.trimIndent())
                } catch (e: IllegalStateException) {
                    // an old driver: the dots' looks do without the film
                    Log.w(TAG, "the engine's pictures cannot be drawn", e)
                    layer.note.broken = true
                    program(PICTURE_VERTEX, "#version 300 es\n" + PICTURE_FRAGMENT.trimIndent())
                }
            } catch (e: IllegalStateException) {
                failed = true
                Log.w(TAG, "the room cannot be drawn", e)
                onFailed?.invoke(e.message ?: "")
                return
            }
            GLES30.glGenTextures(3, planes, 0)
            for (t in planes) texture(t)
            GLES30.glGenTextures(2, small, 0)
            for (t in small) texture(t)
            val one = IntArray(1)
            GLES30.glGenTextures(1, one, 0)
            filmed = one[0]
            texture(filmed, GLES11Ext.GL_TEXTURE_EXTERNAL_OES)
            film.onto(filmed)
            GLES30.glGenFramebuffers(2, frames, 0)
            GLES30.glGenRenderbuffers(1, one, 0)
            depth = one[0]
            GLES30.glGenBuffers(1, one, 0)
            quad = one[0]
            val corners = ByteBuffer.allocateDirect(8).order(ByteOrder.nativeOrder()).put(byteArrayOf(0, 0, 1, 0, 0, 1, 1, 1))
            corners.position(0)
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, quad)
            GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, 8, corners, GLES30.GL_STATIC_DRAW)
            meshed()
            sizeOfPlanes = Triple(0, 0, 0)
            smallW = 0
            // the chip has nothing of a context before this one
            stored.clear()
            layer.pieces.again()
        }

        private fun texture(t: Int, of: Int = GLES30.GL_TEXTURE_2D) {
            GLES30.glBindTexture(of, t)
            GLES30.glTexParameteri(of, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
            GLES30.glTexParameteri(of, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
            GLES30.glTexParameteri(of, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
            GLES30.glTexParameteri(of, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        }

        /** The unit square in [MESH_X] by [MESH_Y] fields, as one strip. */
        private fun meshed() {
            val b = ByteBuffer.allocateDirect(8 * (2 * (MESH_X + 1) + 2) * MESH_Y).order(ByteOrder.nativeOrder())
            corners = 0
            fun corner(x: Int, y: Int) {
                b.putFloat(x / MESH_X.toFloat()).putFloat(y / MESH_Y.toFloat())
                corners++
            }
            for (y in 0 until MESH_Y) {
                corner(0, y)
                for (x in 0..MESH_X) {
                    corner(x, y)
                    corner(x, y + 1)
                }
                corner(MESH_X, y + 1)
            }
            b.position(0)
            val one = IntArray(1)
            GLES30.glGenBuffers(1, one, 0)
            mesh = one[0]
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, mesh)
            GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, 8 * corners, b, GLES30.GL_STATIC_DRAW)
        }

        override fun onSurfaceChanged(gl: GL10?, w: Int, h: Int) {
            viewW = max(w, 1)
            viewH = max(h, 1)
        }

        override fun onDrawFrame(gl: GL10?) {
            if (failed) return
            val begun = System.nanoTime()
            val p = pictures.latest()
            if (p == null) {
                GLES30.glClearColor(0f, 0f, 0f, 1f)
                GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)
                return
            }
            upload(p)
            feel()
            val shown = layer.ahead.at(p.tsNs, layer.pieces.number)
            var drawn = 0
            val pose = shown.pose
            layer.look?.let { look = it }
            val filmed = film.latest()
            val of = filmed?.picture
            val fits = look == RoomLook.MODEL && !layer.note.hot && of != null && pose != null && of.room == pose.room && p.tsNs - of.tsNs < FILM_OLD_NS
            val share = if (filmed == null) 0f else model.at(p.tsNs, fits)
            if (share > 0f) layer.note.seenNs = begun
            keep(begun)
            if (shown.cover > 0f && share < 1f && pose != null) drawn = cover(p, shown, pose, begun)
            compose(p, shown, pose, filmed, share)
            // done when the chip is done: what is told of the time is the whole of it, and no picture waits behind another
            GLES30.glFinish()
            val done = System.nanoTime()
            val ms = (done - begun) / 1e6f
            densest = (densest * if (ms > SLOW_MS) 1.05f else if (ms < QUICK_MS) 0.98f else 1f).coerceIn(DENSEST_PX, SPARSEST_PX)
            // three seconds of them, and hardly one in time
            if (share == 1f) slow = if (ms > SLOW_MS) slow + 1 else max(0, slow - 2)
            if (slow > 90) onSlow?.let { it(); onSlow = null }
            val first = pose != null && shown.poseAtNs != lastPose && shown.cover > 0f
            if (first) lastPose = shown.poseAtNs
            // a picture that is only drawn again, for the view was laid out anew, is none of the camera's
            if (p.tsNs != lastTs) {
                lastTs = p.tsNs
                val old = (clock() - p.tsNs) / 1e6
                layer.drawn(done, ms.toDouble(), shown, drawn, old, if (first) (done - shown.poseAtNs) / 1e6 else null)
                if (of != null && of.number != lastFilm) {
                    lastFilm = of.number
                    layer.note.drawn(of.tsNs, filmed.atNs, p.tsNs, done, old)
                }
            }
        }

        /** The picture's planes onto the chip: the brightness as one, each colour plane with its neighbour's bytes between its own as they came. */
        private fun upload(p: CameraPicture) {
            val size = Triple(p.width, p.height, p.pixelStride[1])
            val anew = size != sizeOfPlanes
            sizeOfPlanes = size
            GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 1)
            for (i in 0..2) {
                val two = i > 0 && p.pixelStride[i] == 2
                val w = if (i == 0) p.width else p.width / 2
                val h = if (i == 0) p.height else p.height / 2
                GLES30.glActiveTexture(GLES30.GL_TEXTURE0 + i)
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, planes[i])
                GLES30.glPixelStorei(GLES30.GL_UNPACK_ROW_LENGTH, p.rowStride[i] / (if (two) 2 else 1))
                val format = if (two) GLES30.GL_RG else GLES30.GL_RED
                if (anew) GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, if (two) GLES30.GL_RG8 else GLES30.GL_R8, w, h, 0, format, GLES30.GL_UNSIGNED_BYTE, p.planes[i])
                else GLES30.glTexSubImage2D(GLES30.GL_TEXTURE_2D, 0, 0, 0, w, h, format, GLES30.GL_UNSIGNED_BYTE, p.planes[i])
            }
            GLES30.glPixelStorei(GLES30.GL_UNPACK_ROW_LENGTH, 0)
        }

        private fun frames(w: Int, h: Int) {
            if (w == smallW && h == smallH) return
            smallW = w
            smallH = h
            for (i in 0..1) {
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, small[i])
                GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_R8, w, h, 0, GLES30.GL_RED, GLES30.GL_UNSIGNED_BYTE, null)
                GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, frames[i])
                GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, small[i], 0)
            }
            GLES30.glBindRenderbuffer(GLES30.GL_RENDERBUFFER, depth)
            GLES30.glRenderbufferStorage(GLES30.GL_RENDERBUFFER, GLES30.GL_DEPTH_COMPONENT24, w, h)
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, frames[0])
            GLES30.glFramebufferRenderbuffer(GLES30.GL_FRAMEBUFFER, GLES30.GL_DEPTH_ATTACHMENT, GLES30.GL_RENDERBUFFER, depth)
        }

        /** What has come of the room goes onto the chip, whether it is drawn just now or not. */
        private fun keep(nowNs: Long) {
            layer.pieces.pack(nowNs)
            for (i in 0 until STORED_AT_ONCE) store(layer.pieces.ready() ?: break)
        }

        /** How much of the view the room covers, into the first small picture, soft. -> how many dots that took */
        private fun cover(p: CameraPicture, s: RoomAhead.Shown, pose: StreamMessage.Pose, nowNs: Long): Int {
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
            val wide = p.width >= p.height
            val long = max(p.width, p.height)
            frames(if (wide) SMALL else SMALL * p.width / long, if (wide) SMALL * p.height / long else SMALL)

            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, frames[0])
            GLES30.glViewport(0, 0, smallW, smallH)
            GLES30.glClearColor(0f, 0f, 0f, 0f)
            GLES30.glDepthMask(true)
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)
            GLES30.glEnable(GLES30.GL_DEPTH_TEST)
            GLES30.glDepthFunc(GLES30.GL_LEQUAL)
            GLES30.glUseProgram(dots.id)
            fun at(name: String) = dots.at(name)

            // room to camera, its columns first
            val q = Quat.inv(s.turn)
            for (c in 0..2) {
                val v = Quat.turn(q, DoubleArray(3) { if (it == c) 1.0 else 0.0 })
                for (r in 0..2) matrix[3 * c + r] = v[r].toFloat()
            }
            GLES30.glUniformMatrix3fv(at("uTurn"), 1, false, matrix, 0)
            val w = pose.width.toFloat()
            val h = pose.height.toFloat()
            GLES30.glUniform4f(at("uLens"), pose.lens[0] / w, pose.lens[1] / h, (pose.lens[2] + .5f) / w, (pose.lens[3] + .5f) / h)
            GLES30.glUniform1fv(at("uBend"), 5, pose.bend, 0)
            GLES30.glUniform1f(at("uFarthest"), RoomLens.farthest(pose.bend[0], pose.bend[1], pose.bend[4]))
            GLES30.glUniform1f(at("uNow"), layer.pieces.clock(nowNs))
            val low = at("uLow")
            val size = at("uSize")
            val back = at("uBack")

            // what of the room is in the view, and how densely: a dot of the small picture has no use for more than one dot of the room
            val f = pose.lens[0] / w * smallW
            val apart = layer.pieces.apart
            val x = w / 2 / pose.lens[0] * MARGIN
            val y = h / 2 / pose.lens[1] * MARGIN
            val draws = ArrayList<Draw>()
            val view = RoomLens.View(s.turn, s.place, x, y, FARTHEST_M)
            for (on in stored.values) {
                val b = on.block
                if (!view.sees(b.from, b.to)) continue
                val px = apart * f / max(view.near(b.from, b.to), 0.2f)
                val part = min(1f, (px / densest) * (px / densest))
                draws += Draw(b, on.buffer, max(1, (b.count * part).toInt()), apart * f * GROW / sqrt(part))
            }
            GLES30.glEnableVertexAttribArray(0)
            GLES30.glEnableVertexAttribArray(1)
            fun all(part: Float) {
                for (d in draws) {
                    GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, d.buffer)
                    GLES30.glVertexAttribPointer(0, 3, GLES30.GL_UNSIGNED_SHORT, true, RoomPieces.DOT_BYTES, 0)
                    GLES30.glVertexAttribPointer(1, 4, GLES30.GL_UNSIGNED_BYTE, true, RoomPieces.DOT_BYTES, 6)
                    val edge = RoomPieces.EDGE_M
                    GLES30.glUniform3f(low, (d.block.low[0] - edge - s.place[0]).toFloat(), (d.block.low[1] - edge - s.place[1]).toFloat(), (d.block.low[2] - edge - s.place[2]).toFloat())
                    GLES30.glUniform1f(size, d.size / sqrt(part))
                    GLES30.glDrawArrays(GLES30.GL_POINTS, 0, max(1, (d.count * part).toInt()))
                }
            }
            // how far: a little farther than it is, so that a dot does not hide its neighbours on the same surface
            GLES30.glColorMask(false, false, false, false)
            GLES30.glUniform1f(back, BACK_M)
            all(HIDING)
            GLES30.glColorMask(true, true, true, true)
            GLES30.glDepthMask(false)
            GLES30.glEnable(GLES30.GL_BLEND)
            GLES30.glBlendEquation(GLES30.GL_MAX)
            GLES30.glBlendFunc(GLES30.GL_ONE, GLES30.GL_ONE)
            GLES30.glUniform1f(back, 0f)
            all(1f)
            GLES30.glDisable(GLES30.GL_BLEND)
            GLES30.glDisable(GLES30.GL_DEPTH_TEST)
            GLES30.glDepthMask(true)
            GLES30.glDisableVertexAttribArray(1)
            GLES30.glInvalidateFramebuffer(GLES30.GL_FRAMEBUFFER, 1, intArrayOf(GLES30.GL_DEPTH_ATTACHMENT), 0)

            // soft, across and along, and once more: one wider step would leave crosses where a dot is missing
            GLES30.glUseProgram(soften.id)
            GLES30.glUniform1i(soften.at("uFrom"), 0)
            for (step in 0 until 2 * SOFTENED) {
                val i = step % 2
                GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, frames[1 - i])
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, small[i])
                GLES30.glUniform2f(soften.at("uStep"), if (i == 0) 1f / smallW else 0f, if (i == 1) 1f / smallH else 0f)
                quad()
            }
            return (draws.sumOf { it.count } * (1 + HIDING)).toInt()
        }

        private class Draw(val block: RoomPieces.Packed, val buffer: Int, val count: Int, val size: Float)

        private fun store(b: RoomPieces.Packed) {
            val was = stored.remove(b.key)
            if (b.count > 0) {
                val buffer = was?.buffer ?: IntArray(1).also { GLES30.glGenBuffers(1, it, 0) }[0]
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, buffer)
                // new memory each time: the chip may still be drawing the old
                GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, b.bytes.remaining(), b.bytes, GLES30.GL_DYNAMIC_DRAW)
                stored[b.key] = Stored(buffer, b)
            } else if (was != null) {
                GLES30.glDeleteBuffers(1, intArrayOf(was.buffer), 0)
            }
            layer.pieces.done(b)
        }

        private fun compose(p: CameraPicture, s: RoomAhead.Shown, pose: StreamMessage.Pose?, filmed: RoomFilm.Shown?, share: Float) {
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
            GLES30.glViewport(0, 0, viewW, viewH)
            GLES30.glClearColor(0f, 0f, 0f, 1f)
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)
            // as large as it goes in whole
            val upright = turn % 180 != 0
            val w = if (upright) p.height else p.width
            val h = if (upright) p.width else p.height
            val k = min(viewW.toFloat() / w, viewH.toFloat() / h)
            // the screen is drawn whole: above and below the camera's picture the model goes on
            val beyond = floatArrayOf(viewW / (w * k), viewH / (h * k))
            val (bx, by) = if (upright) beyond[1] to beyond[0] else beyond[0] to beyond[1]
            layer.note.view = listOf(0.5f - bx / 2, 0.5f - by / 2, 0.5f + bx / 2, 0.5f + by / 2)
            GLES30.glUseProgram(picture.id)
            fun at(name: String) = picture.at(name)
            for (i in 0..2) {
                GLES30.glActiveTexture(GLES30.GL_TEXTURE0 + i)
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, planes[i])
            }
            GLES30.glActiveTexture(GLES30.GL_TEXTURE3)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, small[0])
            GLES30.glUniform1i(at("uY"), 0)
            GLES30.glUniform1i(at("uU"), 1)
            GLES30.glUniform1i(at("uV"), 2)
            GLES30.glUniform1i(at("uRoom"), 3)
            GLES30.glUniform2f(at("uSmall"), max(smallW, 1).toFloat(), max(smallH, 1).toFloat())
            // from the screen's corner to the picture's: the sensor lies on its side in a phone that is held upright
            val r = when (turn) {
                90 -> floatArrayOf(0f, -1f, 1f, 0f, 0f, 1f)
                180 -> floatArrayOf(-1f, 0f, 0f, -1f, 1f, 1f)
                270 -> floatArrayOf(0f, 1f, -1f, 0f, 1f, 0f)
                else -> floatArrayOf(1f, 0f, 0f, 1f, 0f, 0f)
            }
            GLES30.glUniform4f(at("uTurn"), r[0], r[1], r[2], r[3])
            GLES30.glUniform2f(at("uFrom"), r[4], r[5])
            GLES30.glUniform2f(at("uBeyond"), beyond[0], beyond[1])
            GLES30.glUniform1f(at("uWhole"), s.cover)
            GLES30.glUniform1f(at("uTint"), if (look == RoomLook.TINT) 1f else 0f)
            GLES30.glUniform1f(at("uModel"), if (pose == null) 0f else share)
            if (pose != null) {
                val pw = pose.width.toFloat()
                val ph = pose.height.toFloat()
                GLES30.glUniform4f(at("uLens"), pose.lens[0] / pw, pose.lens[1] / ph, (pose.lens[2] + .5f) / pw, (pose.lens[3] + .5f) / ph)
                GLES30.glUniform1fv(at("uBend"), 5, pose.bend, 0)
                GLES30.glUniform1f(at("uCorner"), RoomLens.corner(pose.width, pose.height, pose.lens))
            }
            GLES30.glActiveTexture(GLES30.GL_TEXTURE4)
            GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, this.filmed)
            GLES30.glUniform1i(at("uFilm"), 4)
            if (filmed != null) {
                // from the camera as it is now to the one the film's picture was drawn by
                val m = filmed.picture
                val back = Quat.inv(Quat.of(m.turn))
                val turned = Quat.mul(back, s.turn)
                for (c in 0..2) {
                    val v = Quat.turn(turned, DoubleArray(3) { if (it == c) 1.0 else 0.0 })
                    for (i in 0..2) matrix[3 * c + i] = v[i].toFloat()
                }
                GLES30.glUniformMatrix3fv(at("uToFilm"), 1, false, matrix, 0)
                val shift = Quat.turn(back, DoubleArray(3) { s.place[it] - m.place[it] })
                GLES30.glUniform3f(at("uShift"), shift[0].toFloat(), shift[1].toFloat(), shift[2].toFloat())
                GLES30.glUniform4f(at("uFilmLens"), m.lens[0] / m.width, m.lens[1] / m.height, (m.lens[2] + .5f) / m.width, (m.lens[3] + .5f) / m.height)
                GLES30.glUniform3f(at("uFilmSize"), m.width.toFloat(), (m.height + m.height / StreamProtocol.PICTURE_PARTS).toFloat(), 1f / m.nearest)
                GLES30.glUniformMatrix4fv(at("uCorners"), 1, false, filmed.corners, 0)
            }
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, mesh)
            GLES30.glEnableVertexAttribArray(0)
            GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 8, 0)
            GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, corners)
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        }

        private fun quad() {
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, quad)
            GLES30.glEnableVertexAttribArray(0)
            GLES30.glVertexAttribPointer(0, 2, GLES30.GL_UNSIGNED_BYTE, false, 2, 0)
            GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
        }

        private fun program(vertex: String, fragment: String): Program {
            val g = GLES30.glCreateProgram()
            for ((type, text) in listOf(GLES30.GL_VERTEX_SHADER to vertex, GLES30.GL_FRAGMENT_SHADER to fragment)) {
                val s = GLES30.glCreateShader(type)
                GLES30.glShaderSource(s, text.trim())
                GLES30.glCompileShader(s)
                val ok = IntArray(1)
                GLES30.glGetShaderiv(s, GLES30.GL_COMPILE_STATUS, ok, 0)
                check(ok[0] != 0) { "this phone's graphics driver does not take the room's drawing: ${GLES30.glGetShaderInfoLog(s)}" }
                GLES30.glAttachShader(g, s)
                GLES30.glDeleteShader(s)
            }
            GLES30.glLinkProgram(g)
            val ok = IntArray(1)
            GLES30.glGetProgramiv(g, GLES30.GL_LINK_STATUS, ok, 0)
            check(ok[0] != 0) { "this phone's graphics driver does not link the room's drawing: ${GLES30.glGetProgramInfoLog(g)}" }
            return Program(g)
        }
    }

    private companion object {
        const val TAG = "RoomView"
        const val GYRO_HZ = 200
        /** The shorter side of what is drawn, px, and that of a phone which is too slow for it. */
        const val DRAWN_PX = 720f
        const val SLOW_PX = 540f
        /** The longer side of the picture that the dots are drawn into, px. */
        const val SMALL = 256
        /** Dots nearer to one another than this in it are left out, and the others are larger: it is made soft over more than that afterwards. */
        const val DENSEST_PX = 1.8f
        /**
         * A picture that takes longer than [SLOW_MS] is too slow for thirty a second; then they are thinned, up to this, and closer again when it is quick. No
         * further: the fewer they are the larger each is, and what is scanned would seem to reach too far.
         */
        const val SPARSEST_PX = 2.5f
        const val SLOW_MS = 30f
        const val QUICK_MS = 24f
        /** Of these so many are enough to say how far it is. */
        const val HIDING = 0.5f
        /** A dot is drawn larger than the room between two, or there would be holes. */
        const val GROW = 1.7f
        const val BACK_M = 0.05f
        const val FARTHEST_M = 9f
        /** The view is taken for wider than it is: the lens bends, and dots have a size. */
        const val MARGIN = 1.15f
        /** Blocks that go onto the chip for one picture. */
        const val STORED_AT_ONCE = 3
        /** How often the small picture is softened, by some 1.7 px each time. */
        const val SOFTENED = 2
        const val MESH_X = 24
        const val MESH_Y = 32
        /** A picture of the film whose frame is this much older than the camera's is no use any more. */
        const val FILM_OLD_NS = 450_000_000L

        const val DOTS_VERTEX = """#version 300 es
            layout(location = 0) in vec3 aAt;
            layout(location = 1) in vec4 aMore;      // two bytes of its direction, how old it is, how well it was seen
            uniform mat3 uTurn;                      // the room's axes to the camera's
            uniform vec3 uLow;                       // the block's corner, from the camera
            uniform vec4 uLens;                      // f and c as parts of the picture
            uniform float uBend[5];
            uniform float uFarthest, uNow, uSize, uBack;
            out float vCover;
            void main() {
                vec3 p = uLow + aAt * 2.0;
                vec3 y = uTurn * p;
                vec2 q = y.xy / max(y.z, 0.001);
                float r = dot(q, q);
                vec2 e = aMore.xy * 2.0 - 1.0;
                vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
                if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * vec2(n.x < 0.0 ? -1.0 : 1.0, n.y < 0.0 ? -1.0 : 1.0);
                float behind = dot(normalize(n), normalize(p));
                gl_PointSize = clamp(uSize / max(y.z, 0.001), 1.6, 48.0);
                if (y.z < 0.12 || r > uFarthest || (uBack == 0.0 && behind > 0.1)) {
                    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
                    vCover = 0.0;
                    return;
                }
                float g = 1.0 + r * (uBend[0] + r * (uBend[1] + r * uBend[4]));
                vec2 b = q * g + vec2(2.0 * uBend[2] * q.x * q.y + uBend[3] * (r + 2.0 * q.x * q.x), uBend[2] * (r + 2.0 * q.y * q.y) + 2.0 * uBend[3] * q.x * q.y);
                gl_Position = vec4((b * uLens.xy + uLens.zw) * 2.0 - 1.0, 1.0 - 0.24 / (y.z + uBack), 1.0);
                float born = floor(aMore.z * 255.0 + 0.5);
                vCover = born < 0.5 ? 1.0 : smoothstep(0.0, 16.0, mod(uNow - born + 1.0 + 255.0, 255.0));
            }"""
        const val DOTS_FRAGMENT = """#version 300 es
            precision mediump float;
            in float vCover;
            out vec4 oCover;
            void main() { oCover = vec4(vCover); }"""
        const val QUAD_VERTEX = """#version 300 es
            layout(location = 0) in vec2 aAt;
            out vec2 vAt;
            void main() { vAt = aAt; gl_Position = vec4(aAt * 2.0 - 1.0, 0.0, 1.0); }"""
        const val SOFTEN_FRAGMENT = """#version 300 es
            precision mediump float;
            in highp vec2 vAt;
            uniform sampler2D uFrom;
            uniform highp vec2 uStep;
            out vec4 oCover;
            void main() {
                float c = texture(uFrom, vAt).r * 0.2270;
                c += (texture(uFrom, vAt + uStep * 1.3846).r + texture(uFrom, vAt - uStep * 1.3846).r) * 0.3162;
                c += (texture(uFrom, vAt + uStep * 3.2308).r + texture(uFrom, vAt - uStep * 3.2308).r) * 0.0703;
                oCover = vec4(c);
            }"""
        const val PICTURE_VERTEX = """#version 300 es
            layout(location = 0) in vec2 aAt;
            uniform vec4 uTurn;
            uniform vec2 uFrom, uBeyond;             // the screen is so many times as large as the picture
            uniform vec4 uLens;                      // f and c as parts of the picture
            uniform float uBend[5], uCorner;
            uniform mat3 uToFilm;                    // this camera's axes to those of the one the film was drawn by
            out vec2 vAt;
            out vec3 vRay;
            void main() {
                vec2 s = (vec2(aAt.x, 1.0 - aAt.y) - 0.5) * uBeyond + 0.5;   // from the picture's upper left corner on the screen
                vAt = uFrom + vec2(uTurn.z * s.y + uTurn.x * s.x, uTurn.y * s.x + uTurn.w * s.y);
                vec2 b = (vAt - uLens.zw) / max(uLens.xy, 0.01);
                // farther out than the picture's corners nobody has measured the bend: it goes on as it is there
                float beyond = max(length(b) / max(uCorner, 0.01), 1.0);
                b /= beyond;
                vec2 q = b;
                for (int i = 0; i < 8; i++) {        // the other way round than the lens bends
                    float r = dot(q, q), g = 1.0 + r * (uBend[0] + r * (uBend[1] + r * uBend[4]));
                    q = (b - vec2(2.0 * uBend[2] * q.x * q.y + uBend[3] * (r + 2.0 * q.x * q.x), uBend[2] * (r + 2.0 * q.y * q.y) + 2.0 * uBend[3] * q.x * q.y)) / max(g, 0.2);
                }
                vRay = uToFilm * vec3(q * beyond, 1.0);
                gl_Position = vec4(aAt * 2.0 - 1.0, 0.0, 1.0);
            }"""
        const val PICTURE_FRAGMENT = """
            precision mediump float;
            in highp vec2 vAt;
            in highp vec3 vRay;
            uniform sampler2D uY, uU, uV, uRoom;
            uniform float uWhole, uTint, uModel;     // how much of the layer is seen, whether it is the tint, how much of it is the film
            uniform highp vec2 uSmall;               // the small picture's size
            out vec4 oColour;
            // between the small picture's pixels on a smooth curve, not on straight lines: its edge would show their steps
            float room(highp vec2 at) {
                highp vec2 p = at * uSmall - 0.5, i = floor(p), f = p - i, g = 1.0 - f;
                highp vec2 a = g * g * g, b = 4.0 - 3.0 * f * f * (1.0 + g), c = 4.0 - 3.0 * g * g * (1.0 + f), d = f * f * f;
                highp vec2 m = a + b, n = c + d;
                highp vec2 u = (i - 0.5 + b / m) / uSmall, v = (i + 1.5 + d / n) / uSmall;
                highp vec2 k = m / 6.0;
                return mix(mix(texture(uRoom, v).r, texture(uRoom, vec2(u.x, v.y)).r, k.x), mix(texture(uRoom, vec2(v.x, u.y)).r, texture(uRoom, u).r, k.x), k.y);
            }
            #ifdef FILM
            uniform samplerExternalOES uFilm;
            uniform highp mat4 uCorners;
            uniform highp vec3 uShift, uFilmSize;    // this camera from the film's, m; the film's size, px, and what white says of how near it is, 1 / m
            uniform highp vec4 uFilmLens;
            // a place of the film, px from its upper left corner
            vec3 film(highp vec2 px) { highp vec2 at = px / uFilmSize.xy; return texture(uFilm, (uCorners * vec4(at.x, 1.0 - at.y, 0.0, 1.0)).xy).rgb; }
            // the engine's picture there, and how much of it is covered: the part (0, 1, 2) of the film a place of its picture lies in
            highp vec2 part(highp vec2 at, float which) {
                highp vec2 s = vec2(uFilmSize.x, uFilmSize.y * 0.75) / 3.0;
                return clamp(at * s, vec2(2.0), s - 2.0) + vec2(which * s.x, uFilmSize.y * 0.75);
            }
            vec4 model() {
                if (vRay.z < 0.05) return vec4(0.0);
                highp vec3 r = vRay / vRay.z;
                highp vec2 at = r.xy * uFilmLens.xy + uFilmLens.zw;
                // it was drawn from a little elsewhere: how far things are says where each of them is seen from there
                for (int i = 0; i < 2; i++) {
                    highp float near = film(part(at, 1.0)).g * uFilmSize.z;
                    highp vec3 q = r * (1.0 - uShift.z * near) + uShift * near;
                    at = q.xy * uFilmLens.xy + uFilmLens.zw;
                }
                highp vec2 edge = min(at, 1.0 - at);
                float c = smoothstep(0.45, 0.95, film(part(at, 0.0)).g) * smoothstep(0.0, 0.03, min(edge.x, edge.y));
                return vec4(film(clamp(at, 0.002, 0.998) * uFilmSize.xy * vec2(1.0, 0.75)), c);
            }
            #endif
            void main() {
                highp vec2 out2 = abs(vAt - 0.5);
                float inside = max(out2.x, out2.y) < 0.5 ? 1.0 : 0.0;
                float y = texture(uY, vAt).r;
                float u = texture(uU, vAt).r - 0.50196;
                float v = texture(uV, vAt).r - 0.50196;
                vec3 c = clamp(vec3(y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u), 0.0, 1.0) * inside;
                vec3 a = c;
                if (uWhole > 0.0 && uModel < 1.0 && inside > 0.0) {
                    float there = smoothstep(0.35, 0.8, room(vAt)), rim = 4.0 * there * (1.0 - there);
                    a = uTint > 0.5 ? mix(c, vec3(0.314, 0.824, 0.745), 0.24 * there + 0.16 * rim) : mix(c, vec3(1.0, 0.549, 0.118), 0.40 * (1.0 - there) + 0.50 * rim * rim);
                }
                #ifdef FILM
                if (uWhole > 0.0 && uModel > 0.0) {
                    vec4 m = model();
                    // the camera's picture goes over into the dark about it without a line
                    float own = 0.55 * pow(dot(c, vec3(0.299, 0.587, 0.114)), 0.8) * smoothstep(0.0, 0.04, 0.5 - max(out2.x, out2.y));
                    a = mix(a, mix(vec3(own + 0.02), m.rgb, m.a), uModel);
                }
                #endif
                oColour = vec4(mix(c, a, uWhole), 1.0);
            }"""
    }
}

/** The way of the camera's small pictures to [RoomView]: copied on the preview's own thread, the newest taken by the one that draws. */
class RoomPictures {
    private val buffers = TripleBuffer { CameraPicture() }
    private val even = EvenLight()
    @Volatile var onPicture: (() -> Unit)? = null

    /** One image, on the thread that got it; it is not kept. */
    fun offer(image: android.media.Image) {
        val tell = onPicture ?: return
        val p = image.planes
        // a light that flashes for longer in every other frame does not reach the screen
        if (!even.shows(image.timestamp, EvenLight.mean(p[0].buffer, image.width, image.height, p[0].rowStride))) return
        buffers.writeBuffer().copy(image.timestamp, image.width, image.height, Array(3) { p[it].buffer }, IntArray(3) { p[it].rowStride }, IntArray(3) { p[it].pixelStride })
        buffers.publish()
        tell()
    }

    /** The newest; null before the first. By one thread. */
    fun latest(): CameraPicture? = buffers.latest()
}

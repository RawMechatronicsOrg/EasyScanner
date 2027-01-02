package com.rawmechatronics.easyscanner

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Color
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.util.AttributeSet
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import androidx.core.content.ContextCompat
import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.cos
import kotlin.math.sin

/**
 * A point cloud on the phone: OpenGL ES 2 points, Z up, coloured by height
 * or in their own colours ([colouring]). One finger orbits, two fingers zoom
 * and pan, a double tap frames it again. Renders only when something changes.
 */
class CloudView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : GLSurfaceView(context, attrs) {

    /** [HEIGHT]: [HeightRamp] over the cloud's Z range; [OWN]: the PLY's RGB (the laser-tinted camera colour). */
    enum class Colouring { HEIGHT, OWN }

    private val renderer = Renderer(resources.displayMetrics.density, ContextCompat.getColor(context, R.color.rwm_bg_canvas))

    /** The view was turned, moved or zoomed by hand since it was last framed: a cloud that grows is not framed anew then. */
    var turned = false
        private set

    /** Both colourings are uploaded with the cloud, so switching only binds the other buffer. */
    var colouring = Colouring.HEIGHT
        set(value) {
            field = value
            queueEvent { renderer.own = value == Colouring.OWN }
            requestRender()
        }

    init {
        setEGLContextClientVersion(2)
        preserveEGLContextOnPause = true
        setRenderer(renderer)
        renderMode = RENDERMODE_WHEN_DIRTY
    }

    /**
     * [heights]: [HeightRamp.colours] of the cloud, made by the caller off the
     * main thread like the cloud itself. [reframe] false: a cloud that
     * replaces the one shown (a stream's live cloud) keeps the view as the
     * user turned it.
     */
    fun show(cloud: PlyCloud, heights: ByteArray, reframe: Boolean = true) {
        val (centre, radius) = cloud.bounds()
        queueEvent {
            renderer.upload(cloud, heights, centre, radius, reframe)
            requestRender()
        }
    }

    private val scale = ScaleGestureDetector(context, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
        private var fx = 0f
        private var fy = 0f
        override fun onScaleBegin(d: ScaleGestureDetector): Boolean { fx = d.focusX; fy = d.focusY; turned = true; return true }
        override fun onScale(d: ScaleGestureDetector): Boolean {
            val dx = d.focusX - fx; val dy = d.focusY - fy
            fx = d.focusX; fy = d.focusY
            queueEvent { renderer.zoom(d.scaleFactor); renderer.pan(dx / height, dy / height) }
            requestRender()
            return true
        }
    })

    private val taps = GestureDetector(context, object : GestureDetector.SimpleOnGestureListener() {
        override fun onDoubleTap(e: MotionEvent): Boolean {
            queueEvent { renderer.reset() }
            turned = false
            requestRender()
            return true
        }
    })

    private var lastX = 0f
    private var lastY = 0f
    private var orbiting = false

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        taps.onTouchEvent(e)
        scale.onTouchEvent(e)
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> { lastX = e.x; lastY = e.y; orbiting = true }
            MotionEvent.ACTION_POINTER_DOWN -> orbiting = false
            MotionEvent.ACTION_MOVE -> if (orbiting && e.pointerCount == 1 && !scale.isInProgress) {
                val dx = e.x - lastX; val dy = e.y - lastY
                lastX = e.x; lastY = e.y
                if (dx != 0f || dy != 0f) turned = true
                queueEvent { renderer.orbit(dx / width, dy / height) }
                requestRender()
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> orbiting = false
        }
        return true
    }

    private class Renderer(private val density: Float, background: Int) : GLSurfaceView.Renderer {
        private val clear = floatArrayOf(Color.red(background) / 255f, Color.green(background) / 255f, Color.blue(background) / 255f)
        private var program = 0
        /** Positions, own colours, height colours. */
        private var buffers = IntArray(3)
        private var cloud: PlyCloud? = null
        private var heights: ByteArray? = null
        var own = false
        private var count = 0
        private val centre = FloatArray(3)
        private val target = FloatArray(3)
        private var radius = 1f
        private var yaw = -0.9f
        private var pitch = 0.6f
        private var distance = 3f
        private var aspect = 1f
        private val proj = FloatArray(16)
        private val view = FloatArray(16)
        private val mvp = FloatArray(16)

        fun upload(cloud: PlyCloud, heights: ByteArray, c: FloatArray, r: Float, reframe: Boolean = true) {
            this.cloud = cloud
            this.heights = heights
            centre.indices.forEach { centre[it] = c[it] }
            radius = r
            if (reframe) reset()
            push(cloud, heights)
        }

        private fun push(cloud: PlyCloud, heights: ByteArray) {
            val pos = ByteBuffer.allocateDirect(cloud.xyz.size * 4).order(ByteOrder.nativeOrder())
            pos.asFloatBuffer().put(cloud.xyz)
            if (buffers[0] == 0) GLES20.glGenBuffers(3, buffers, 0)
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, buffers[0])
            GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, cloud.xyz.size * 4, pos, GLES20.GL_STATIC_DRAW)
            for ((buffer, rgb) in listOf(buffers[1] to cloud.rgb, buffers[2] to heights)) {
                val col = ByteBuffer.allocateDirect(rgb.size).order(ByteOrder.nativeOrder()).put(rgb)
                col.position(0)
                GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, buffer)
                GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, rgb.size, col, GLES20.GL_STATIC_DRAW)
            }
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
            count = cloud.count
        }

        fun reset() {
            target.indices.forEach { target[it] = centre[it] }
            yaw = -0.9f
            pitch = 0.6f
            distance = radius * 3.2f
        }

        fun orbit(dx: Float, dy: Float) {
            yaw -= dx * 4f
            pitch = (pitch + dy * 3f).coerceIn(-1.5f, 1.5f)
        }

        fun zoom(factor: Float) {
            distance = (distance / factor).coerceIn(radius * .05f, radius * 20f)
        }

        /** Move the orbit centre in the view plane; dx, dy in screen heights. */
        fun pan(dx: Float, dy: Float) {
            val k = distance * .8f
            // right = (-sin yaw, cos yaw, 0); up = Z-ish, tilted with the pitch
            val rx = -sin(yaw); val ry = cos(yaw)
            val ux = -cos(yaw) * sin(pitch); val uy = -sin(yaw) * sin(pitch); val uz = cos(pitch)
            target[0] -= (rx * dx - ux * dy) * k
            target[1] -= (ry * dx - uy * dy) * k
            target[2] -= (-uz * dy) * k
        }

        override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
            GLES20.glClearColor(clear[0], clear[1], clear[2], 1f)
            GLES20.glEnable(GLES20.GL_DEPTH_TEST)
            program = link(VERTEX, FRAGMENT)
            buffers = IntArray(3)   // a new context lost the old buffers
            val c = cloud
            val h = heights
            if (c != null && h != null) push(c, h)
        }

        override fun onSurfaceChanged(gl: GL10?, w: Int, h: Int) {
            GLES20.glViewport(0, 0, w, h)
            aspect = w.toFloat() / maxOf(h, 1)
        }

        override fun onDrawFrame(gl: GL10?) {
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
            if (count == 0 || buffers[0] == 0) return
            Matrix.perspectiveM(proj, 0, 45f, aspect, distance * .01f, distance + radius * 40f)
            val ex = target[0] + distance * cos(pitch) * cos(yaw)
            val ey = target[1] + distance * cos(pitch) * sin(yaw)
            val ez = target[2] + distance * sin(pitch)
            Matrix.setLookAtM(view, 0, ex, ey, ez, target[0], target[1], target[2], 0f, 0f, 1f)
            Matrix.multiplyMM(mvp, 0, proj, 0, view, 0)

            GLES20.glUseProgram(program)
            GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(program, "uMvp"), 1, false, mvp, 0)
            GLES20.glUniform1f(GLES20.glGetUniformLocation(program, "uSize"), 2.2f * density)
            val aPos = GLES20.glGetAttribLocation(program, "aPos")
            val aCol = GLES20.glGetAttribLocation(program, "aCol")
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, buffers[0])
            GLES20.glEnableVertexAttribArray(aPos)
            GLES20.glVertexAttribPointer(aPos, 3, GLES20.GL_FLOAT, false, 0, 0)
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, if (own) buffers[1] else buffers[2])
            GLES20.glEnableVertexAttribArray(aCol)
            GLES20.glVertexAttribPointer(aCol, 3, GLES20.GL_UNSIGNED_BYTE, true, 0, 0)
            GLES20.glDrawArrays(GLES20.GL_POINTS, 0, count)
            GLES20.glDisableVertexAttribArray(aPos)
            GLES20.glDisableVertexAttribArray(aCol)
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
        }

        private fun link(vs: String, fs: String): Int {
            fun shader(type: Int, src: String) = GLES20.glCreateShader(type).also {
                GLES20.glShaderSource(it, src)
                GLES20.glCompileShader(it)
            }
            return GLES20.glCreateProgram().also {
                GLES20.glAttachShader(it, shader(GLES20.GL_VERTEX_SHADER, vs))
                GLES20.glAttachShader(it, shader(GLES20.GL_FRAGMENT_SHADER, fs))
                GLES20.glLinkProgram(it)
            }
        }

        companion object {
            const val VERTEX = """
                uniform mat4 uMvp;
                uniform float uSize;
                attribute vec3 aPos;
                attribute vec3 aCol;
                varying vec3 vCol;
                void main() {
                    gl_Position = uMvp * vec4(aPos, 1.0);
                    gl_PointSize = uSize;
                    vCol = aCol;
                }"""
            const val FRAGMENT = """
                precision mediump float;
                varying vec3 vCol;
                void main() {
                    vec2 c = gl_PointCoord - 0.5;
                    if (dot(c, c) > 0.25) discard;
                    gl_FragColor = vec4(vCol, 1.0);
                }"""
        }
    }
}

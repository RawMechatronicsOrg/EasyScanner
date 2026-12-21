package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.HostException.Kind
import com.rawmechatronics.easyscanner.SessionUpload.Result
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import java.nio.file.Files

/** The files of a laser sweep on their way to the host: [SessionUpload] and [HostClient] against [FakeHost]. */
class SweepUploadTest {
    private val host = FakeHost()
    private val root: File = Files.createTempDirectory("easyscanner-sweep-upload").toFile()
    private val id = "sweep-20261118-173102"
    private val dir = File(root, id)
    private val sweep = File(dir, "sweep")

    private fun upload() = SessionUpload(HostClient(host.baseUrl, connectTimeoutMs = 2000, readTimeoutMs = 2000))

    @After
    fun tearDown() {
        host.close()
        root.deleteRecursively()
    }

    /** A sweep's session as the phone writes it before the first frame. */
    private fun session() {
        sweep.mkdirs()
        File(dir, "session.json").writeText(
            """{"schema":"orbiter.native.photo_session.v1","session_id":"$id","started_utc":"2026-11-18T17:31:02Z","sweep":{"version":1}}"""
        )
    }

    private fun bytes(name: String) = ("$name:" + "x".repeat(300 + name.length)).toByteArray()

    /** A finished file of the sweep, and one still being written that will be [name] when it is done. */
    private fun file(name: String) = File(sweep, name).apply { writeBytes(bytes(name)) }

    private fun writing(name: String) = File(sweep, SweepFiles.partName(name)).apply { writeBytes(byteArrayOf(1, 2, 3)) }

    private fun onHost() = host.sessions.getValue(id)

    private fun failsWith(kind: Kind, block: () -> Unit): HostException {
        try {
            block()
        } catch (e: HostException) {
            assertEquals(e.message, kind, e.kind)
            return e
        }
        fail("no $kind")
        throw AssertionError()
    }

    @Test
    fun aSweepWithoutPhotographsGoesAsItGrowsAndIsSealedWithItsCount() {
        session()
        file("rig_0001.jsonl")
        file("video_0001.mp4")
        writing("video_0001.json")
        writing("rig_0002.jsonl")
        // something that is not a sweep file stays on the phone
        File(sweep, "notes.txt").writeText("not for the host")
        val seen = ArrayList<Pair<Int, Int>>()
        var r = upload().sync(dir, closed = false, progress = { a, b -> seen += a to b })
        assertEquals(Result.Open(0, emptyMap(), sweep = 2), r)
        assertEquals(setOf("rig_0001.jsonl", "video_0001.mp4"), onHost().sweep.keys)
        assertArrayEquals(bytes("video_0001.mp4"), onHost().sweep["video_0001.mp4"])
        assertEquals(listOf(0 to 2, 1 to 2, 2 to 2), seen)
        assertEquals(listOf("POST /host/sessions", "PUT /host/sessions/$id/sweep/rig_0001.jsonl", "PUT /host/sessions/$id/sweep/video_0001.mp4"),
            host.requests.filter { !it.startsWith("GET") })

        // the files in the making are done; the next pass sends those and nothing twice
        File(sweep, ".video_0001.json.part").delete()
        File(sweep, ".rig_0002.jsonl.part").delete()
        file("video_0001.json")
        file("rig_0002.jsonl")
        host.requests.clear()
        r = upload().sync(dir, closed = false)
        assertEquals(Result.Open(0, emptyMap(), sweep = 4), r)
        assertEquals(listOf("PUT /host/sessions/$id/sweep/rig_0002.jsonl", "PUT /host/sessions/$id/sweep/video_0001.json"),
            host.requests.filter { it.startsWith("PUT") })

        // the end: run.json, last of all, then the finish with both counts
        file("run.json")
        host.requests.clear()
        r = upload().sync(dir, closed = true)
        assertEquals(Result.Done(0, "2026-11-15T10:42:07Z", emptyMap(), sweep = 5), r)
        assertEquals(listOf("PUT /host/sessions/$id/sweep/run.json", "POST /host/sessions/$id/finish"), host.requests.filter { !it.startsWith("GET") })
        assertTrue(JSONObject().put("photos", 0).put("sweep", 5).similar(JSONObject(host.finishBodies.last())))
        assertEquals(0, onHost().sealedWith)
        assertEquals(5, onHost().sweep.size)
        // nothing on the host is a temporary file
        assertFalse(onHost().sweep.keys.any { it.endsWith(".part") || it.startsWith(".") })
    }

    @Test
    fun sweepFilesAreSentInOrderWithRunJsonLast() {
        session()
        for (n in listOf("video_0002.mp4", "run.json", "rig_0001.jsonl", "video_0001.mp4", "video_0001.json")) file(n)
        upload().sync(dir, closed = false)
        assertEquals(listOf("rig_0001.jsonl", "video_0001.json", "video_0001.mp4", "video_0002.mp4", "run.json"), onHost().sweep.keys.toList())
    }

    @Test
    fun aSessionWithPhotographsAndASweepCountsBoth() {
        session()
        File(dir, "photos").mkdirs()
        val jpeg = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xE0.toByte()) + ByteArray(500)
        File(dir, "photos/left_0001.jpg").writeBytes(jpeg)
        File(dir, "photos.jsonl").writeText("""{"n":1,"side":"left","file":"photos/left_0001.jpg"}""" + "\n")
        file("rig_0001.jsonl")
        val seen = ArrayList<Pair<Int, Int>>()
        val r = upload().sync(dir, closed = true, progress = { a, b -> seen += a to b })
        assertEquals(Result.Done(1, "2026-11-15T10:42:07Z", emptyMap(), sweep = 1), r)
        assertEquals(listOf(0 to 2, 1 to 2, 2 to 2), seen)
        assertTrue(JSONObject().put("photos", 1).put("sweep", 1).similar(JSONObject(host.finishBodies.last())))
    }

    @Test
    fun aSessionWithoutASweepIsSealedExactlyAsBefore() {
        File(dir, "photos").mkdirs()
        File(dir, "session.json").writeText("""{"schema":"orbiter.native.photo_session.v1","session_id":"$id"}""")
        upload().sync(dir, closed = true)
        assertEquals("""{"photos":0}""", host.finishBodies.last())
    }

    @Test
    fun aSealedSessionThatLacksASweepFileIsAConflict() {
        session()
        file("rig_0001.jsonl")
        upload().sync(dir, closed = true)
        file("video_0001.mp4")
        host.requests.clear()
        val e = failsWith(Kind.CONFLICT) { upload().sync(dir, closed = true) }
        assertTrue(e.message, e.message!!.contains("video_0001.mp4"))
        // found from the status alone: nothing was sent against the seal
        assertFalse(host.requests.any { it.startsWith("PUT") })
    }

    @Test
    fun aFileTheHostHoldsWithOtherBytesIsAConflict() {
        session()
        file("rig_0001.jsonl")
        upload().sync(dir, closed = false)
        onHost().sweep["rig_0001.jsonl"] = "other".toByteArray()
        failsWith(Kind.CONFLICT) { upload().sync(dir, closed = false) }
        // and the host's count must match the phone's: one more on the phone is no seal
        onHost().sweep["rig_0001.jsonl"] = bytes("rig_0001.jsonl")
        file("rig_0002.jsonl")
        assertEquals(Result.Done(0, "2026-11-15T10:42:07Z", emptyMap(), sweep = 2), upload().sync(dir, closed = true))
    }

    @Test
    fun aStopBetweenSweepFilesIsAStopAndTheNextPassGoesOn() {
        session()
        for (n in 1..4) file(SweepFiles.name("rig", n, "jsonl"))
        var asked = 0
        val r = upload().sync(dir, closed = true, stop = { ++asked > 2 })
        assertEquals(Result.Stopped(2, 4, emptyMap()), r)
        assertEquals(2, onHost().sweep.size)
        assertEquals(Result.Done(0, "2026-11-15T10:42:07Z", emptyMap(), sweep = 4), upload().sync(dir, closed = true))
    }

    @Test
    fun theQueueCountsFilesForASweep() {
        session()
        file("rig_0001.jsonl")
        file("video_0001.mp4")
        val client = HostClient(host.baseUrl, connectTimeoutMs = 2000, readTimeoutMs = 2000)
        UploadQueue(root, host.baseUrl, client, 0L, isOpen = { true }).run()
        val open = UploadState.read(dir)!!
        assertEquals(UploadState.Phase.OPEN, open.phase)
        assertEquals(2, open.sent)
        file("run.json")
        UploadQueue(root, host.baseUrl, client, 0L, isOpen = { false }).run()
        val done = UploadState.read(dir)!!
        assertEquals(UploadState.Phase.DONE, done.phase)
        assertEquals(3, done.total)
    }

    @Test
    fun theStatusListsTheSweepFilesAndAnOlderHostNone() {
        val s = HostStatus.parse("""{"finished":false,"photos":[],"missing":[],"clouds":{},"sweep":{"video_0001.mp4":1234,"rig_0001.jsonl":56}}""")
        assertEquals(mapOf("video_0001.mp4" to 1234L, "rig_0001.jsonl" to 56L), s.sweep)
        assertEquals(emptyMap<String, Long>(), HostStatus.parse("""{"finished":false,"photos":[],"missing":[],"clouds":{}}""").sweep)
    }
}

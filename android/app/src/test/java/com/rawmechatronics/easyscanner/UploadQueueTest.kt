package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.UploadState.Phase
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

/** [UploadQueue] over a directory of sessions, against [FakeHost]. */
class UploadQueueTest {
    private val host = FakeHost()
    private val root: File = Files.createTempDirectory("easyscanner-queue").toFile()
    private val open = HashSet<String>()
    private val discarded = HashSet<String>()

    private fun queue(h: FakeHost = host, token: String = "", since: Long = 0L) = UploadQueue(
        root, h.baseUrl, HostClient(h.baseUrl, token, connectTimeoutMs = 2000, readTimeoutMs = 2000), since,
        isOpen = { it in open }, isDiscarded = { it in discarded },
    )

    @After
    fun tearDown() {
        host.close()
        root.deleteRecursively()
    }

    private fun jpeg(n: Int) = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xE0.toByte()) + ByteArray(500 + n) { (it + n).toByte() }

    private fun addPhoto(id: String, n: Int) {
        val dir = File(root, id)
        File(dir, "photos/left_%04d.jpg".format(n)).writeBytes(jpeg(n))
        File(dir, "photos.jsonl").appendText("""{"n":$n,"side":"left","file":"photos/left_%04d.jpg"}""".format(n) + "\n")
    }

    private fun session(id: String, photos: Int): File {
        val dir = File(root, id)
        File(dir, "photos").mkdirs()
        File(dir, "session.json").writeText("""{"schema":"orbiter.native.photo_session.v1","session_id":"$id"}""")
        for (n in 1..photos) addPhoto(id, n)
        File(dir, "laser.ply").writeBytes("ply\n".toByteArray() + ByteArray(64))
        return dir
    }

    private fun state(id: String) = UploadState.read(File(root, id))

    @Test
    fun sendsEverySessionAndWritesDownWhereEachStands() {
        session("20261115-101500", 3)
        session("20261115-111500", 2)
        val changed = ArrayList<String>()
        val out = queue().run(changed = { changed += it.name })
        assertFalse(out.retryLater)
        assertEquals(2, out.sealed)
        for ((id, n) in listOf("20261115-101500" to 3, "20261115-111500" to 2)) {
            val s = state(id)!!
            assertEquals(Phase.DONE, s.phase)
            assertEquals(n, s.sent)
            assertEquals(n, s.total)
            assertEquals(host.baseUrl, s.host)
            assertEquals("2026-11-15T10:42:07Z", s.finishedUtc)
            assertEquals(n, host.sessions.getValue(id).sealedWith)
        }
        // the gallery heard of every step: 0 of 3 … 3 of 3, done
        assertEquals(5, changed.count { it == "20261115-101500" })

        // a second pass has nothing to do, and asks the host nothing
        host.requests.clear()
        assertEquals(0, queue().run().sealed)
        assertTrue(host.requests.isEmpty())
    }

    @Test
    fun aSessionFromBeforeTheHostWasSetWaitsToBeAskedFor() {
        val old = session("20261019-083000", 2)
        File(old, "session.json").setLastModified(1_000_000L)
        session("20261115-101500", 1)
        queue(since = 2_000_000L).run()
        assertNull(state("20261019-083000"))
        assertFalse("20261019-083000" in host.sessions)
        assertEquals(Phase.DONE, state("20261115-101500")!!.phase)

        // asked for by hand
        UploadQueue.request(old, host.baseUrl)
        assertEquals(Phase.QUEUED, state("20261019-083000")!!.phase)
        assertEquals(1, queue(since = 2_000_000L).run().sealed)
        assertEquals(Phase.DONE, state("20261019-083000")!!.phase)
    }

    @Test
    fun anOpenScanIsFollowedAndSealedOnceItIsClosed() {
        val id = "20261115-101500"
        session(id, 1)
        open += id
        assertEquals(0, queue().run().sealed)
        assertEquals(Phase.OPEN, state(id)!!.phase)
        assertEquals(1, state(id)!!.sent)
        assertNull(host.sessions.getValue(id).sealedWith)

        addPhoto(id, 2)
        queue().run()
        assertEquals(2, state(id)!!.sent)
        assertEquals(2, host.sessions.getValue(id).rows.size)

        open -= id
        assertEquals(1, queue().run().sealed)
        assertEquals(Phase.DONE, state(id)!!.phase)
        assertEquals(2, host.sessions.getValue(id).sealedWith)
    }

    @Test
    fun aHostThatIsDownHoldsThePassAndIsTriedAgain() {
        session("20261115-101500", 3)
        session("20261115-111500", 1)
        host.breakAt = 4 // status, create, photo 1, photo 2 <- the connection breaks
        val out = queue().run()
        assertTrue(out.retryLater)
        val s = state("20261115-101500")!!
        assertEquals(Phase.WAITING, s.phase)
        assertEquals(1, s.sent)
        assertEquals(3, s.total)
        assertTrue(s.reason, s.reason.contains("cannot reach the host"))
        // the pass ended there: the host is the same for the next session
        assertNull(state("20261115-111500"))

        // later, the host back: from what it holds
        host.breakAt = 0
        host.requests.clear()
        val again = queue().run()
        assertFalse(again.retryLater)
        assertEquals(2, again.sealed)
        assertEquals(2, host.count("POST /host/sessions/20261115-101500/photos"))
        assertEquals(Phase.DONE, state("20261115-101500")!!.phase)
        assertEquals("", state("20261115-101500")!!.reason)
    }

    @Test
    fun aRefusedTokenWaitsForTheSettingNotForTime() {
        val locked = FakeHost(token = "s3cret")
        try {
            session("20261115-101500", 2)
            val out = queue(locked, token = "wrong").run()
            assertFalse(out.retryLater)
            val s = state("20261115-101500")!!
            assertEquals(Phase.WAITING, s.phase)
            assertTrue(s.reason, s.reason.contains("token"))
            assertTrue(locked.sessions.isEmpty())
            // the token is set right: the same session goes through
            assertEquals(1, queue(locked, token = "s3cret").run().sealed)
            assertEquals(Phase.DONE, state("20261115-101500")!!.phase)
        } finally {
            locked.close()
        }
    }

    @Test
    fun whatTheHostRefusesForGoodFailsAndWaitsForARetryByHand() {
        // the host holds another session under this id
        val id = "20261115-101500"
        val dir = session(id, 2)
        host.sessions[id] = FakeHost.Session("""{"schema":"orbiter.native.photo_session.v1","session_id":"$id","started_utc":"2020-01-01T00:00:00Z"}""".toByteArray())
        host.sessions.getValue(id).sealedWith = 0
        session("20261115-111500", 1)
        val out = queue().run()
        assertFalse(out.retryLater)
        val s = state(id)!!
        assertEquals(Phase.FAILED, s.phase)
        assertTrue(s.reason, s.reason.contains("sealed"))
        // the next session is not held up by it
        assertEquals(Phase.DONE, state("20261115-111500")!!.phase)

        // not tried again by itself
        host.requests.clear()
        queue().run()
        assertTrue(host.requests.isEmpty())

        // asked again by hand, with the cause gone
        host.sessions.remove(id)
        UploadQueue.request(dir, host.baseUrl)
        assertEquals(1, queue().run().sealed)
        assertEquals(Phase.DONE, state(id)!!.phase)
    }

    @Test
    fun aScanWithoutPhotographsIsLeftAloneUnlessAskedFor() {
        // a scan-only session: clouds, no session.json
        val dir = File(root, "20261115-101500").apply { mkdirs() }
        File(dir, "scan.ply").writeBytes("ply\n".toByteArray())
        queue().run()
        assertNull(state("20261115-101500"))
        assertTrue(host.requests.isEmpty())
        // asked for: it says why not
        UploadQueue.request(dir, host.baseUrl)
        queue().run()
        assertEquals(Phase.FAILED, state("20261115-101500")!!.phase)
        assertTrue(state("20261115-101500")!!.reason.contains("no photographs"))
    }

    @Test
    fun stoppingKeepsWhatWasSentAndComesBack() {
        session("20261115-101500", 4)
        var asked = 0
        val out = queue().run(stop = { ++asked > 3 })
        assertTrue(out.retryLater)
        val s = state("20261115-101500")!!
        assertEquals(Phase.UPLOADING, s.phase)
        assertEquals(2, s.sent)
        assertEquals(4, s.total)
        assertEquals(1, queue().run().sealed)
        assertEquals(4, host.count("POST /host/sessions/20261115-101500/photos"))
    }

    @Test
    fun aSessionOnItsWayToAnotherHostStartsOverAtTheNewOne() {
        val id = "20261115-101500"
        session(id, 3)
        host.breakAt = 4
        queue().run()
        assertEquals(Phase.WAITING, state(id)!!.phase)
        // the host address is changed in Settings
        val other = FakeHost()
        try {
            assertEquals(1, queue(other).run().sealed)
            assertEquals(other.baseUrl, state(id)!!.host)
            assertEquals(3, other.sessions.getValue(id).sealedWith)
            assertEquals(setOf("laser.ply"), other.sessions.getValue(id).clouds.keys)
        } finally {
            other.close()
        }
        // one that was sealed at the first host stays done there
        session("20261115-111500", 1)
        host.breakAt = 0
        queue().run()
        val third = FakeHost()
        try {
            third.requests.clear()
            queue(third).run()
            assertFalse("20261115-111500" in third.sessions)
            assertEquals(host.baseUrl, state("20261115-111500")!!.host)
        } finally {
            third.close()
        }
    }

    @Test
    fun aDiscardedSessionIsNeitherSentOnNorSealed() {
        // Discard during the scan: the session is taken from the uploader first, then its files go
        val id = "20261115-101500"
        val dir = session(id, 4)
        open += id
        session("20261115-111500", 1)
        val out = queue().run(changed = {
            if (it.name == id && state(id)?.sent == 1) {
                discarded += id
                open -= id
                dir.deleteRecursively()
            }
        })
        assertFalse(dir.exists())
        // what had gone out stays on the host, unsealed; nothing more follows
        assertNull(host.sessions.getValue(id).sealedWith)
        assertTrue(host.count("POST /host/sessions/$id/photos") <= 2)
        assertEquals(0, host.count("POST /host/sessions/$id/finish"))
        // and the next session is not held up
        assertEquals(Phase.DONE, state("20261115-111500")!!.phase)
        assertEquals(1, out.sealed)

        // a discarded session whose files are still there is not looked at, and gets no state file back
        val other = session("20261115-121500", 2)
        discarded += "20261115-121500"
        host.requests.clear()
        queue().run()
        assertTrue(host.requests.isEmpty())
        assertNull(UploadState.read(other))
    }

}

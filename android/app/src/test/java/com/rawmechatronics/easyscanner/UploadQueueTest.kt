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
    fun aHostThatIsUnwellIsWaitedOut() {
        session("20261115-101500", 3)
        session("20261115-111500", 1)
        host.failWith = 503
        repeat(UploadQueue.MAX_STALLS + 2) {
            val out = queue().run()
            assertTrue(out.retryLater)
            for (id in listOf("20261115-101500", "20261115-111500")) {
                val s = state(id)!!
                assertEquals(Phase.WAITING, s.phase)
                assertTrue(s.reason, s.reason.contains("the host failed"))
            }
        }

        // later, the host well again
        host.failWith = 0
        val again = queue().run()
        assertFalse(again.retryLater)
        assertEquals(2, again.sealed)
        assertEquals("", state("20261115-101500")!!.reason)
    }

    @Test
    fun aHostThatIsGoneEndsThePassAtTheFirstSession() {
        session("20261115-101500", 3)
        session("20261115-111500", 1)
        host.close()
        val out = queue().run()
        assertTrue(out.retryLater)
        val s = state("20261115-101500")!!
        assertEquals(Phase.WAITING, s.phase)
        assertTrue(s.reason, s.reason.contains("cannot reach the host"))
        // nothing answers: the same for every session, so the next one was not tried
        assertNull(state("20261115-111500"))
    }

    @Test
    fun aSessionTheHostCannotEvenSayAnythingAboutNeverKeepsTheOthersWaiting() {
        val bad = "20261115-101500"
        session(bad, 2)
        session("20261115-111500", 1)
        // the host fails on the very first question about this session, every time
        host.failOn = "GET /host/sessions/$bad" to 500
        val first = queue().run()
        assertTrue(first.retryLater)
        assertEquals(1, first.sealed)
        assertEquals(Phase.DONE, state("20261115-111500")!!.phase)
        repeat(UploadQueue.MAX_STALLS + 2) {
            assertTrue(queue().run().retryLater)
            assertEquals(Phase.WAITING, state(bad)!!.phase)
        }
        // nor a scan recorded later
        session("20261115-121500", 1)
        assertEquals(1, queue().run().sealed)
        host.failOn = null
        assertEquals(1, queue().run().sealed)
    }

    @Test
    fun aConnectionThatBreaksOnTheFirstQuestionIsNoFileTheHostRefuses() {
        val bad = "20261115-101500"
        session(bad, 2)
        session("20261115-111500", 1)
        // the host drops the connection on the question about this session, and answers everything else
        host.breakOn = listOf("GET /host/sessions/$bad")
        repeat(UploadQueue.MAX_STALLS + 2) {
            assertTrue(queue().run().retryLater)
            val s = state(bad)!!
            // it waits; only a file that does not go through is counted towards giving a session up
            assertEquals(Phase.WAITING, s.phase)
            assertEquals(0, s.stalls)
            assertEquals(Phase.DONE, state("20261115-111500")!!.phase)
        }
        host.breakOn = emptyList()
        assertEquals(1, queue().run().sealed)
    }

    @Test
    fun aConnectionThatBreaksOnAFileHoldsUpThatSessionOnly() {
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
        // a photograph arrived in this pass: the session is moving
        assertEquals(0, s.stalls)
        // the host had answered: the next session is tried, and goes through
        assertEquals(Phase.DONE, state("20261115-111500")!!.phase)
        assertEquals(1, out.sealed)

        // the next pass: from what the host holds
        host.breakAt = 0
        host.requests.clear()
        val again = queue().run()
        assertFalse(again.retryLater)
        assertEquals(1, again.sealed)
        assertEquals(2, host.count("POST /host/sessions/20261115-101500/photos"))
        assertEquals(Phase.DONE, state("20261115-101500")!!.phase)
        assertEquals("", state("20261115-101500")!!.reason)
    }

    @Test
    fun aFileTheHostWillNotTakeFailsItsSessionAfterSomePassesAndNeverHoldsUpTheRest() {
        val bad = "20261115-101500"
        session(bad, 2)
        session("20261115-111500", 1)
        // the host closes the connection on this session's photographs — too large for it — every time
        host.breakOn = listOf("POST /host/sessions/$bad/photos")
        for (pass in 1 until UploadQueue.MAX_STALLS) {
            val out = queue().run()
            assertTrue("pass $pass", out.retryLater)
            val s = state(bad)!!
            assertEquals("pass $pass", Phase.WAITING, s.phase)
            assertEquals(pass, s.stalls)
            // sorted before the other, and yet the other is not kept waiting
            assertEquals(Phase.DONE, state("20261115-111500")!!.phase)
        }
        val last = queue().run()
        assertFalse(last.retryLater)
        val s = state(bad)!!
        assertEquals(Phase.FAILED, s.phase)
        assertTrue(s.reason, s.reason.contains("did not go through"))

        // not tried again by itself
        host.requests.clear()
        queue().run()
        assertTrue(host.requests.isEmpty())

        // asked again by hand, with the cause gone
        host.breakOn = emptyList()
        UploadQueue.request(File(root, bad), host.baseUrl)
        assertEquals(1, queue().run().sealed)
        assertEquals(Phase.DONE, state(bad)!!.phase)
        assertEquals(0, state(bad)!!.stalls)
    }

    @Test
    fun aHostThatCannotStoreJustNowIsWaitedOutAndFailsNoSession() {
        // the host has the session and two of its photographs, from while the scan was open
        val id = "20261115-101500"
        session(id, 2)
        open += id
        queue().run()
        assertEquals(Phase.OPEN, state(id)!!.phase)
        addPhoto(id, 3)
        open -= id
        session("20261115-111500", 1)
        // now its disk is full, or it is busy: it answers what it holds and refuses every write
        for (code in listOf(507, 429, 503)) {
            host.failWritesWith = code
            // far more passes than it takes to give a session up
            repeat(UploadQueue.MAX_STALLS + 2) {
                val out = queue().run()
                assertTrue("$code", out.retryLater)
                assertEquals("$code", Phase.WAITING, state("20261115-101500")!!.phase)
                assertEquals("$code", 0, state("20261115-101500")!!.stalls)
            }
        }
        // the other session was asked for in its turn and refused as well: it waits, it is not given up
        assertEquals(Phase.WAITING, state("20261115-111500")!!.phase)
        host.failWritesWith = 0
        assertEquals(2, queue().run().sealed)
    }

    @Test
    fun aSessionTheHostKeepsFailingOnNeverKeepsTheOthersWaiting() {
        val bad = "20261115-101500"
        session(bad, 2)
        session("20261115-111500", 1)
        // the host fails on this session's photographs every time — a fault of its own, with an answer
        host.failOn = "POST /host/sessions/$bad/photos" to 500
        val first = queue().run()
        assertTrue(first.retryLater)
        // sorted before the other, and the other goes through in the same pass
        assertEquals(1, first.sealed)
        assertEquals(Phase.DONE, state("20261115-111500")!!.phase)
        // what the host says passes with time: the session waits, however often, and is not given up
        repeat(UploadQueue.MAX_STALLS + 2) {
            assertTrue(queue().run().retryLater)
            assertEquals(Phase.WAITING, state(bad)!!.phase)
            assertEquals(0, state(bad)!!.stalls)
        }
        // a scan recorded later does not wait behind it either
        session("20261115-121500", 1)
        assertEquals(1, queue().run().sealed)
        host.failOn = null
        assertEquals(1, queue().run().sealed)
        assertEquals(Phase.DONE, state(bad)!!.phase)
    }

    @Test
    fun aHostThatIsSlowToAnswerIsNotTakenForOneThatRefuses() {
        val slow = "20261115-101500"
        session(slow, 1)
        session("20261115-111500", 1)
        // the host takes longer over sealing this session than the phone waits, every time
        host.slowOn = "POST /host/sessions/$slow/finish" to 900L
        val impatient = UploadQueue(
            root, host.baseUrl, HostClient(host.baseUrl, "", connectTimeoutMs = 2000, readTimeoutMs = 300), 0L,
            isOpen = { it in open }, isDiscarded = { it in discarded },
        )
        repeat(UploadQueue.MAX_STALLS + 1) {
            assertTrue(impatient.run().retryLater)
            val s = state(slow)!!
            // waiting, and not counted towards giving it up
            assertEquals(Phase.WAITING, s.phase)
            assertEquals(0, s.stalls)
            assertEquals(Phase.DONE, state("20261115-111500")!!.phase)
        }
        host.slowOn = null
        // what the host holds is still what counts: nothing is sent twice now
        host.requests.clear()
        assertEquals(1, queue().run().sealed)
        assertEquals(0, host.count("POST /host/sessions/$slow/photos"))
        assertEquals(Phase.DONE, state(slow)!!.phase)
    }

    @Test
    fun aNetworkThatWentAwayInTheMiddleOfAFileIsNotHeldAgainstTheSession() {
        val id = "20261115-101500"
        session(id, 2)
        session("20261115-111500", 1)
        // the connection breaks on a photograph, and nothing answers afterwards either
        host.breakOn = listOf("POST /host/sessions/$id/photos", "GET /host/sessions/-")
        repeat(UploadQueue.MAX_STALLS + 2) {
            val out = queue().run()
            assertTrue(out.retryLater)
            assertEquals(Phase.WAITING, state(id)!!.phase)
            assertEquals(0, state(id)!!.stalls)
        }
        // nothing answering is the same for every session: the next one was not tried
        assertNull(state("20261115-111500"))
        host.breakOn = emptyList()
        assertEquals(2, queue().run().sealed)
    }

    @Test
    fun aCloudThatWentThroughIsNotPutAgainAfterALaterFailure() {
        val id = "20261115-101500"
        session(id, 1)
        host.breakAt = 5 // status, create, photo, cloud, finish <- the connection breaks
        assertTrue(queue().run().retryLater)
        assertEquals(Phase.WAITING, state(id)!!.phase)
        assertEquals(1, host.count("PUT /host/sessions/$id/clouds/laser.ply"))
        host.breakAt = 0
        assertEquals(1, queue().run().sealed)
        // the same cloud, already on the host: not sent a second time
        assertEquals(1, host.count("PUT /host/sessions/$id/clouds/laser.ply"))
    }

    @Test
    fun whatPassesWaitsAndIsNotTakenForARefusal() {
        val id = "20261115-101500"
        session(id, 1)
        // the host is busy
        host.failWith = 429
        assertTrue(queue().run().retryLater)
        assertEquals(Phase.WAITING, state(id)!!.phase)
        // the token is not allowed: waits for the setting
        host.failWith = 403
        assertFalse(queue().run().retryLater)
        assertEquals(Phase.WAITING, state(id)!!.phase)
        assertTrue(state(id)!!.reason, state(id)!!.reason.contains("token"))
        // the network's sign-in page answers in the host's place, with a 200
        host.failWith = 0
        host.signInPage = true
        assertTrue(queue().run().retryLater)
        assertEquals(Phase.WAITING, state(id)!!.phase)
        assertTrue(state(id)!!.reason, state(id)!!.reason.contains("not the host API"))
        assertTrue(host.sessions.isEmpty())
        // signed in: the session goes through
        host.signInPage = false
        assertEquals(1, queue().run().sealed)
    }

    @Test
    fun aTokenNoHeaderCanCarryIsSaidAndNothingIsSent() {
        val id = "20261115-101500"
        session(id, 1)
        val out = queue(token = "ключ").run()
        assertFalse(out.retryLater)
        assertEquals(Phase.WAITING, state(id)!!.phase)
        assertTrue(state(id)!!.reason, state(id)!!.reason.contains("token"))
        assertTrue(host.requests.isEmpty())
    }

    @Test
    fun twoWritersOfAStateLeaveOneWholeStateAndNoScraps() {
        // the uploader and a request by hand, at the same moment
        val dir = session("20261115-101500", 1)
        val failures = java.util.concurrent.CopyOnWriteArrayList<Throwable>()
        val writers = (1..2).map { t ->
            Thread {
                try {
                    repeat(200) { UploadState.write(dir, UploadState(host.baseUrl, Phase.UPLOADING, sent = it, total = 200 + t)) }
                } catch (e: Throwable) {
                    failures += e
                }
            }
        }
        writers.forEach { it.start() }
        writers.forEach { it.join() }
        assertTrue(failures.toString(), failures.isEmpty())
        // one of the writers' states, whole (which of them was last is not the point)
        val s = UploadState.read(dir)!!
        assertTrue(s.toString(), s.total in 201..202)
        assertTrue(dir.list()!!.none { it.endsWith(".tmp") })
    }

    @Test
    fun eachWriteOfAStateGoesThroughAFileOfItsOwn() {
        // whatever stands under one fixed temporary name — another writer's file, a scrap of a run
        // that died — is not in a writer's way
        val dir = session("20261115-101500", 1)
        File(dir, UploadState.FILE + ".tmp").mkdir()
        UploadState.write(dir, UploadState(host.baseUrl, Phase.QUEUED))
        assertEquals(Phase.QUEUED, UploadState.read(dir)!!.phase)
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

package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.HostException.Kind
import com.rawmechatronics.easyscanner.SessionUpload.Result
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import java.net.ServerSocket
import java.nio.file.Files

/** [SessionUpload] and [HostClient] against [FakeHost] on the loopback interface, over session directories on disk. */
class SessionUploadTest {
    private val host = FakeHost()
    private val root: File = Files.createTempDirectory("easyscanner-upload").toFile()
    private val id = "20261115-101500"
    private val dir = File(root, id)

    private fun upload(h: FakeHost = host, token: String = "") = SessionUpload(HostClient(h.baseUrl, token, connectTimeoutMs = 2000, readTimeoutMs = 2000))

    @After
    fun tearDown() {
        host.close()
        root.deleteRecursively()
    }

    private fun jpeg(n: Int) = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xE0.toByte()) + ByteArray(2000 + n) { (it * 31 + n).toByte() }

    private fun row(n: Int) = """{"n":$n,"side":"left","camera_id":"0","file":"photos/left_%04d.jpg","pose":{"q_wxyz":[1.0,0.0,0.0,0.0],"t_mm":[0.0,0.0,300.5],"convention":"board->camera, world=board"},"laser_on":false,"sensor_timestamp_ns":${1000L * n}}""".format(n)

    /** A session as the core leaves it on disk, with [photos] photographs. */
    private fun session(photos: Int, clouds: Boolean = true) {
        File(dir, "photos").mkdirs()
        File(dir, "session.json").writeText(
            """{
  "schema": "orbiter.native.photo_session.v1",
  "session_id": "$id",
  "started_utc": "2026-11-15T10:15:00Z",
  "eyes": { "left": { "camera_id": "0", "wh": [4000, 3000] } }
}"""
        )
        for (n in 1..photos) addPhoto(n)
        if (clouds) {
            File(dir, "laser.ply").writeBytes("ply\nformat binary_little_endian 1.0\nend_header\n".toByteArray() + ByteArray(500))
            File(dir, "scan.ply").writeBytes("ply\nformat binary_little_endian 1.0\nend_header\n".toByteArray() + ByteArray(700))
        }
    }

    private fun addPhoto(n: Int) {
        File(dir, "photos/left_%04d.jpg".format(n)).writeBytes(jpeg(n))
        File(dir, "photos.jsonl").appendText(row(n) + "\n")
    }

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

    private fun onHost() = host.sessions.getValue(id)

    /** The host holds exactly what the phone holds. */
    private fun assertMirrored(photos: Int) {
        val s = onHost()
        assertArrayEquals(File(dir, "session.json").readBytes(), s.json)
        assertEquals((1..photos).map { "photos/left_%04d.jpg".format(it) }.toSet(), s.rows.keys)
        for (n in 1..photos) {
            val file = "photos/left_%04d.jpg".format(n)
            assertArrayEquals(file, jpeg(n), s.jpegs[file])
            assertTrue(file, JSONObject(row(n)).similar(JSONObject(s.rows.getValue(file))))
        }
        for (name in listOf("laser.ply", "scan.ply")) {
            if (File(dir, name).exists()) assertArrayEquals(name, File(dir, name).readBytes(), s.clouds[name])
        }
    }

    // ── the whole way ───────────────────────────────────────────────────────

    @Test
    fun sendsAClosedSessionAndSealsIt() {
        session(photos = 5)
        val seen = ArrayList<Pair<Int, Int>>()
        val r = upload().sync(dir, closed = true, progress = { a, b -> seen += a to b })
        assertEquals(Result.Done(5, "2026-11-15T10:42:07Z", r.let { (it as Result.Done).clouds }), r)
        assertEquals(listOf(0 to 5, 1 to 5, 2 to 5, 3 to 5, 4 to 5, 5 to 5), seen)
        assertMirrored(5)
        assertEquals(5, onHost().sealedWith)
        // status (404), create, five photographs, two clouds, finish — and nothing else
        assertEquals(
            listOf("GET /host/sessions/$id", "POST /host/sessions") + List(5) { "POST /host/sessions/$id/photos" } +
                listOf("PUT /host/sessions/$id/clouds/laser.ply", "PUT /host/sessions/$id/clouds/scan.ply", "POST /host/sessions/$id/finish"),
            host.requests,
        )
    }

    @Test
    fun aSessionAlreadyOnTheHostSendsNothingAgain() {
        session(photos = 4)
        val first = upload().sync(dir, closed = true) as Result.Done
        host.requests.clear()
        val again = upload().sync(dir, closed = true, clouds = first.clouds)
        assertEquals(first, again)
        // asked what is there, and confirmed the seal: no photograph, no cloud
        assertEquals(listOf("GET /host/sessions/$id", "POST /host/sessions/$id/finish"), host.requests)
        assertMirrored(4)
    }

    @Test
    fun followsASessionAsItGrowsAndSealsItWhenTheScanIsOver() {
        // the scan is running: one photograph so far, no cloud yet
        session(photos = 1, clouds = false)
        var r = upload().sync(dir, closed = false)
        assertEquals(Result.Open(1, emptyMap()), r)
        assertNull(onHost().sealedWith)

        // two more photographs, and the first pause writes the clouds
        addPhoto(2)
        addPhoto(3)
        File(dir, "laser.ply").writeBytes("ply\n".toByteArray() + ByteArray(100))
        host.requests.clear()
        r = upload().sync(dir, closed = false, clouds = (r as Result.Open).clouds)
        assertEquals(3, (r as Result.Open).photos)
        assertEquals(2, host.count("POST /host/sessions/$id/photos"))
        assertEquals(1, host.count("PUT"))

        // nothing new: nothing sent
        host.requests.clear()
        r = upload().sync(dir, closed = false, clouds = r.clouds)
        assertEquals(listOf("GET /host/sessions/$id"), host.requests)

        // the cloud grew at the next pause: the snapshot is replaced; the photographs stay
        File(dir, "laser.ply").writeBytes("ply\n".toByteArray() + ByteArray(900))
        host.requests.clear()
        r = upload().sync(dir, closed = false, clouds = (r as Result.Open).clouds)
        assertEquals(listOf("GET /host/sessions/$id", "PUT /host/sessions/$id/clouds/laser.ply"), host.requests)

        // Finish: one more photograph, the final clouds, the seal
        addPhoto(4)
        File(dir, "scan.ply").writeBytes("ply\n".toByteArray() + ByteArray(300))
        host.requests.clear()
        val done = upload().sync(dir, closed = true, clouds = (r as Result.Open).clouds)
        assertEquals(4, (done as Result.Done).photos)
        // only what was new: the fourth photograph and the cloud that was not there before
        assertEquals(
            listOf("GET /host/sessions/$id", "POST /host/sessions/$id/photos", "PUT /host/sessions/$id/clouds/scan.ply", "POST /host/sessions/$id/finish"),
            host.requests,
        )
        assertMirrored(4)
        assertEquals(4, onHost().sealedWith)
    }

    @Test
    fun aRowStillBeingWrittenWaitsForTheNextPass() {
        session(photos = 2, clouds = false)
        // the core is in the middle of appending the third row
        File(dir, "photos/left_0003.jpg").writeBytes(jpeg(3))
        File(dir, "photos.jsonl").appendText(row(3).take(40))
        assertEquals(Result.Open(2, emptyMap()), upload().sync(dir, closed = false))
        assertEquals(2, onHost().rows.size)
        File(dir, "photos.jsonl").appendText(row(3).drop(40) + "\n")
        assertEquals(Result.Open(3, emptyMap()), upload().sync(dir, closed = false))
        assertMirrored(3)
    }

    @Test
    fun aScanWithoutPhotographsIsNothingAHostTakes() {
        // a scan-only session: the core writes no session.json
        dir.mkdirs()
        File(dir, "scan.ply").writeBytes("ply\n".toByteArray())
        assertTrue(upload().sync(dir, closed = true) is Result.Empty)
        assertTrue(upload().sync(dir, closed = false) is Result.Empty)
        // half a session.json, while the scan runs: wait; after it: say so
        File(dir, "session.json").writeText("""{"schema": "orbiter.native.photo_session.v1", "sess""")
        assertTrue(upload().sync(dir, closed = false) is Result.Empty)
        failsWith(Kind.REJECTED) { upload().sync(dir, closed = true) }
        assertTrue(host.requests.isEmpty())
    }

    // ── a break at each stage ───────────────────────────────────────────────

    @Test
    fun resumesAfterABreakAtEveryRequest() {
        session(photos = 3)
        // 8 requests make a whole upload: status, create, 3 photographs, 2 clouds, finish.
        // Break the connection at each one in turn, on a fresh host, and carry on from what the host says.
        for (at in 1..8) {
            val h = FakeHost()
            try {
                h.breakAt = at
                var clouds = emptyMap<String, String>()
                var done: Result.Done? = null
                var breaks = 0
                for (pass in 1..3) {
                    try {
                        done = upload(h).sync(dir, closed = true, clouds = clouds) as Result.Done
                        break
                    } catch (e: HostException) {
                        assertEquals("break at $at: ${e.message}", Kind.RETRY, e.kind)
                        breaks++
                    }
                }
                // a broken GET is asked again by the HTTP stack itself, unseen; anything that carries a body is not
                if (at == 1) assertTrue("break at $at", breaks <= 1) else assertEquals("break at $at", 1, breaks)
                assertEquals("break at $at", 3, done!!.photos)
                val s = h.sessions.getValue(id)
                assertEquals("break at $at", 3, s.sealedWith)
                assertEquals("break at $at", 3, s.rows.size)
                assertEquals("break at $at", setOf("laser.ply", "scan.ply"), s.clouds.keys)
                // nothing was stored twice: the host refuses nothing, and each photograph was accepted once
                for (n in 1..3) assertArrayEquals(jpeg(n), s.jpegs["photos/left_%04d.jpg".format(n)])
            } finally {
                h.close()
            }
        }
    }

    @Test
    fun anAnswerThatIsLostDoesNotStoreTwice() {
        // the host stored the photograph, the phone never heard: sending it again is a 200, not a second copy
        session(photos = 3, clouds = false)
        host.loseAnswerAt = 4 // status, create, photo 1, photo 2 <- stored, answer lost
        failsWith(Kind.RETRY) { upload().sync(dir, closed = true) }
        assertEquals(2, onHost().rows.size)
        host.requests.clear()
        val done = upload().sync(dir, closed = true) as Result.Done
        assertEquals(3, done.photos)
        // only the one photograph the host did not have yet
        assertEquals(1, host.count("POST /host/sessions/$id/photos"))
        assertMirrored(3)

        // the same for the answer to create, and to finish
        val h = FakeHost()
        try {
            h.loseAnswerAt = 2
            failsWith(Kind.RETRY) { upload(h).sync(dir, closed = true) }
            h.loseAnswerAt = 0
            assertEquals(3, (upload(h).sync(dir, closed = true) as Result.Done).photos)
            // created once: the second pass found it there
            assertEquals(1, h.requests.count { it == "POST /host/sessions" })
            assertEquals(3, h.count("POST /host/sessions/$id/photos"))
        } finally {
            h.close()
        }
    }

    @Test
    fun stoppingBetweenPhotographsLeavesTheRestForTheNextPass() {
        session(photos = 5)
        var asked = 0
        val r = upload().sync(dir, closed = true, stop = { ++asked > 2 })
        assertEquals(2, (r as Result.Stopped).sent)
        assertEquals(5, r.total)
        assertEquals(2, onHost().rows.size)
        assertNull(onHost().sealedWith)
        host.requests.clear()
        assertEquals(5, (upload().sync(dir, closed = true) as Result.Done).photos)
        assertEquals(3, host.count("POST /host/sessions/$id/photos"))
        assertMirrored(5)
    }

    @Test
    fun aPhotographTheHostLostIsSentAgain() {
        session(photos = 3, clouds = false)
        upload().sync(dir, closed = false)
        // its file was removed on the host; the row stayed, and the status lists it under "missing"
        onHost().jpegs.remove("photos/left_0002.jpg")
        assertEquals(setOf("photos/left_0002.jpg"), HostClient(host.baseUrl).status(id).missing)
        host.requests.clear()
        upload().sync(dir, closed = false)
        assertEquals(1, host.count("POST /host/sessions/$id/photos"))
        assertMirrored(3)
    }

    // ── refusals ────────────────────────────────────────────────────────────

    @Test
    fun aSessionThatDiffersFromTheHostsIsAConflict() {
        session(photos = 2, clouds = false)
        upload().sync(dir, closed = false)

        // the host holds a photograph under a name with other bytes than the phone's: the phone's
        // copy changed after it was sent, which is a bug on the phone and nothing to retry
        val client = HostClient(host.baseUrl)
        File(dir, "photos/left_0002.jpg").writeBytes(jpeg(77))
        val bytes = failsWith(Kind.CONFLICT) { client.addPhoto(id, File(dir, "photos/left_0002.jpg"), row(2)) }
        assertEquals(409, bytes.httpCode)
        assertFalse(bytes.transient)
        // or with another row
        File(dir, "photos/left_0002.jpg").writeBytes(jpeg(2))
        failsWith(Kind.CONFLICT) { client.addPhoto(id, File(dir, "photos/left_0002.jpg"), row(2).replace("300.5", "301.5")) }
        // the host kept what it had
        assertMirrored(2)
        // and a pass over the session does not even try: what the host lists is not sent again
        host.requests.clear()
        assertEquals(Result.Open(2, emptyMap()), upload().sync(dir, closed = false))
        assertEquals(listOf("GET /host/sessions/$id"), host.requests)

        // another session.json under the same id
        val other = FakeHost()
        try {
            other.sessions[id] = FakeHost.Session("""{"schema":"orbiter.native.photo_session.v1","session_id":"$id","started_utc":"2020-01-01T00:00:00Z"}""".toByteArray())
            // the host knows the id, so the upload goes on to the photographs; creating it anew is what conflicts
            failsWith(Kind.CONFLICT) { HostClient(other.baseUrl).create(File(dir, "session.json").readBytes()) }
        } finally {
            other.close()
        }
    }

    @Test
    fun aSessionSealedWithFewerPhotographsIsAConflict() {
        session(photos = 2, clouds = false)
        upload().sync(dir, closed = true)
        assertEquals(2, onHost().sealedWith)
        // the phone holds a photograph the sealed session does not
        addPhoto(3)
        host.requests.clear()
        val e = failsWith(Kind.CONFLICT) { upload().sync(dir, closed = true) }
        assertTrue(e.message!!, e.message!!.contains("sealed"))
        // found from the status alone: nothing was sent against the seal
        assertEquals(listOf("GET /host/sessions/$id"), host.requests)
    }

    @Test
    fun aWrongTokenIsRefusedBeforeAnythingIsSent() {
        session(photos = 2)
        val locked = FakeHost(token = "s3cret")
        try {
            for (token in listOf("", "wrong")) {
                val e = failsWith(Kind.UNAUTHORIZED) { upload(locked, token).sync(dir, closed = true) }
                assertEquals(401, e.httpCode)
                assertFalse(e.transient)
            }
            // the first request is the status, which carries no body: no photograph went out to be refused
            assertEquals(listOf("GET /host/sessions/$id", "GET /host/sessions/$id"), locked.requests)
            assertTrue(locked.sessions.isEmpty())
            assertEquals(2, (upload(locked, "s3cret").sync(dir, closed = true) as Result.Done).photos)
        } finally {
            locked.close()
        }
    }

    @Test
    fun aHostThatIsDownOrUnwellIsTriedAgainLater() {
        session(photos = 2)
        // nobody there
        val port = ServerSocket(0).use { it.localPort }
        val gone = SessionUpload(HostClient("http://127.0.0.1:$port", connectTimeoutMs = 1000))
        assertTrue(failsWith(Kind.RETRY) { gone.sync(dir, closed = true) }.transient)

        // a fault on the host: its 5xx is not the request's fault
        host.failWith = 503
        assertTrue(failsWith(Kind.RETRY) { upload().sync(dir, closed = true) }.transient)
        host.failWith = 0
        assertEquals(2, (upload().sync(dir, closed = true) as Result.Done).photos)

        // the host goes away in the middle
        val h = FakeHost()
        h.breakAt = 3
        failsWith(Kind.RETRY) { upload(h).sync(dir, closed = true) }
        h.close()
        assertTrue(failsWith(Kind.RETRY) { upload(h).sync(dir, closed = true) }.transient)
    }

    @Test
    fun whatTheHostRejectsIsNotRetried() {
        session(photos = 1, clouds = false)
        // not a photo session
        File(dir, "session.json").writeText("""{"schema":"something.else","session_id":"$id"}""")
        failsWith(Kind.REJECTED) { upload().sync(dir, closed = true) }
        // an id the host does not take
        val e = failsWith(Kind.REJECTED) { HostClient(host.baseUrl).create("""{"schema":"orbiter.native.photo_session.v1","session_id":"Has.Dots"}""".toByteArray()) }
        assertEquals(400, e.httpCode)
        assertTrue(e.message!!, e.message!!.contains("invalid session id"))
        assertFalse(e.transient)
    }

    // ── the state file, the address ─────────────────────────────────────────

    @Test
    fun theStateSurvivesBeingWrittenAndRead() {
        dir.mkdirs()
        assertNull(UploadState.read(dir))
        val s = UploadState(
            "http://192.168.1.10:8000", UploadState.Phase.UPLOADING, sent = 7, total = 120,
            clouds = mapOf("laser.ply" to "18734211:1763200000000"),
        )
        UploadState.write(dir, s)
        assertEquals(s, UploadState.read(dir))
        val failed = s.copy(phase = UploadState.Phase.FAILED, reason = "the host holds something else: \"x\"\nline two")
        UploadState.write(dir, failed)
        assertEquals(failed, UploadState.read(dir))
        // a dot-file: the copy to Download and the gallery pass over it
        assertTrue(UploadState.FILE.startsWith("."))
        assertFalse(File(dir, UploadState.FILE + ".tmp").exists())
        // damaged: as if it had never been taken up
        File(dir, UploadState.FILE).writeText("{\"host\":")
        assertNull(UploadState.read(dir))
    }

    @Test
    fun aHostAddressIsPlainHttpOnTheLocalNetworkOrHttpsAnywhere() {
        // the Orbiter server on the LAN: its port unless another is given
        assertEquals("http://192.168.1.10:8000", HostAddress.baseUrl("192.168.1.10"))
        assertEquals("http://192.168.1.10:8000", HostAddress.baseUrl(" http://192.168.1.10/ "))
        assertEquals("http://192.168.1.10:9000", HostAddress.baseUrl("192.168.1.10:9000"))
        assertEquals("http://orbiter.local:8000", HostAddress.baseUrl("orbiter.local:8000"))
        assertEquals("http://orbiter.local:8000", HostAddress.baseUrl("http://Orbiter.local"))
        // a service elsewhere: only encrypted
        assertEquals("https://scan.example.com", HostAddress.baseUrl("https://scan.example.com/"))
        assertEquals("https://scan.example.com:8443/api", HostAddress.baseUrl("https://scan.example.com:8443/api"))
        for (no in listOf(
            "", "scan.example.com", "http://scan.example.com", "8.8.8.8:8000", "ftp://192.168.1.10",
            "192.168.1.10:0", "user@192.168.1.10", "192.168.1.10/a b", "https://", "https://exa mple.com", "192.168.1.10/?x=1",
        )) {
            assertNull(no, HostAddress.baseUrl(no))
        }
        // from a QR code: the address, or the address with a token
        assertEquals("http://192.168.1.10:8000" to "", HostAddress.fromQr("http://192.168.1.10:8000"))
        assertEquals("http://192.168.1.10:8000" to "s3cret", HostAddress.fromQr("""{"host":"192.168.1.10","token":"s3cret"}"""))
        assertNull(HostAddress.fromQr("WIFI:S:HomeNet;T:WPA;P:pass;;"))
        assertNull(HostAddress.fromQr("""{"host":"example.com"}"""))
    }
}

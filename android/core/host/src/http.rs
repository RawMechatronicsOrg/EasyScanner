//! A small HTTP/1.1 client and server over `std::net`, as much as the hosted
//! protocol (`docs/HOSTED.md`, "Transport") and the clock reference need:
//! bodies with a `Content-Length` both ways, connections kept alive, one
//! request at a time on a connection. No chunked bodies (the phone sends none
//! and refuses them), no TLS, no redirects, no async runtime: a host talks
//! to one phone, and a thread per connection is plenty.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::Value;

/// A request head of more than this is refused (the phone's limit is 16 KiB).
const MAX_HEAD: usize = 64 * 1024;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

// ── heads ───────────────────────────────────────────────────────────────────

/// The lines of a head up to the blank line; `None` at the end of the stream
/// before its first byte.
fn read_head(r: &mut impl BufRead) -> io::Result<Option<Vec<String>>> {
    let mut lines = Vec::new();
    let mut total = 0;
    loop {
        let mut raw = Vec::new();
        let n = r.read_until(b'\n', &mut raw)?;
        if n == 0 {
            if lines.is_empty() && total == 0 {
                return Ok(None);
            }
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the head broke off"));
        }
        total += n;
        if total > MAX_HEAD {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "head too large"));
        }
        while raw.last().is_some_and(|b| *b == b'\n' || *b == b'\r') {
            raw.pop();
        }
        if raw.is_empty() {
            if lines.is_empty() {
                // a blank line before a request (allowed between requests)
                continue;
            }
            return Ok(Some(lines));
        }
        lines.push(String::from_utf8_lossy(&raw).into_owned());
    }
}

fn parse_headers(lines: &[String]) -> Vec<(String, String)> {
    lines
        .iter()
        .filter_map(|l| l.split_once(':').map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string())))
        .collect()
}

fn header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    let name = name.to_ascii_lowercase();
    headers.iter().find(|(k, _)| *k == name).map(|(_, v)| v.as_str())
}

fn content_length(headers: &[(String, String)]) -> io::Result<Option<u64>> {
    match header(headers, "content-length") {
        None => Ok(None),
        Some(v) => v.parse().map(Some).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, format!("Content-Length {v:?}"))),
    }
}

// ── the client ──────────────────────────────────────────────────────────────

/// What came back: the status, the headers (names in lower case) and the body.
#[derive(Clone, Debug)]
pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Response {
    pub fn header(&self, name: &str) -> Option<&str> {
        header(&self.headers, name)
    }

    pub fn json(&self) -> Result<Value, String> {
        serde_json::from_slice(&self.body).map_err(|e| format!("not JSON ({e}): {}", self.text(200)))
    }

    /// The body as text, at most `max` characters, for a message.
    pub fn text(&self, max: usize) -> String {
        let t = String::from_utf8_lossy(&self.body);
        let t = t.trim();
        if t.chars().count() > max { format!("{}…", t.chars().take(max).collect::<String>()) } else { t.to_string() }
    }

    /// An error answer's text: its `{"error": …}`, else the body.
    pub fn error_text(&self) -> String {
        serde_json::from_slice::<Value>(&self.body)
            .ok()
            .and_then(|v| v.get("error").and_then(Value::as_str).map(str::to_string))
            .unwrap_or_else(|| self.text(300))
    }
}

/// The status and headers of an answer whose body went elsewhere.
#[derive(Clone, Debug)]
pub struct Head {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    /// The body's length as it came.
    pub length: u64,
}

impl Head {
    pub fn header(&self, name: &str) -> Option<&str> {
        header(&self.headers, name)
    }
}

/// One server, one connection kept open between requests and opened again
/// when the server has closed it.
pub struct Client {
    addr: SocketAddr,
    /// The `Host` header.
    host: String,
    conn: Option<BufReader<TcpStream>>,
}

impl Client {
    pub fn new(addr: SocketAddr, host: String) -> Client {
        Client { addr, host, conn: None }
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Sends a request and reads the whole answer. `timeout` bounds each
    /// wait for the server, not the whole exchange.
    pub fn request(&mut self, method: &str, path: &str, body: Option<&[u8]>, timeout: Duration) -> io::Result<Response> {
        let mut out = Vec::new();
        let head = self.exchange(method, path, body, timeout, &mut |_| true, &mut out)?;
        Ok(Response { status: head.status, headers: head.headers, body: out })
    }

    /// Sends a request and writes the body of a `200` into `sink` as it
    /// comes, without holding it; another status's body is returned in the
    /// response. For a file far larger than memory should hold.
    pub fn request_into(&mut self, method: &str, path: &str, timeout: Duration, sink: &mut dyn Write) -> io::Result<(Head, Vec<u8>)> {
        let mut small = Vec::new();
        let mut to_sink = false;
        let head = {
            let mut into = SinkChoice { sink, small: &mut small, to_sink: &mut to_sink };
            self.exchange(method, path, None, timeout, &mut |status| status == 200, &mut into)?
        };
        Ok((head, if to_sink { Vec::new() } else { small }))
    }

    /// One request and its answer; once more on a new connection when a
    /// connection kept from before turns out closed before any of the answer
    /// came (the server closes an idle one: the phone after 30 s).
    fn exchange(
        &mut self,
        method: &str,
        path: &str,
        body: Option<&[u8]>,
        timeout: Duration,
        stream_body: &mut dyn FnMut(u16) -> bool,
        out: &mut dyn BodySink,
    ) -> io::Result<Head> {
        let reused = self.conn.is_some();
        match self.try_exchange(method, path, body, timeout, stream_body, out) {
            Err(Attempt::BeforeAnswer(e)) if reused => {
                log::debug!("{} {path}: the kept connection was closed ({e}); again on a new one", self.addr);
                self.conn = None;
                self.try_exchange(method, path, body, timeout, stream_body, out).map_err(Attempt::into_error)
            }
            r => r.map_err(Attempt::into_error),
        }
    }

    fn try_exchange(
        &mut self,
        method: &str,
        path: &str,
        body: Option<&[u8]>,
        timeout: Duration,
        stream_body: &mut dyn FnMut(u16) -> bool,
        out: &mut dyn BodySink,
    ) -> Result<Head, Attempt> {
        if self.conn.is_none() {
            let s = TcpStream::connect_timeout(&self.addr, CONNECT_TIMEOUT.min(timeout.max(Duration::from_millis(100))))
                .map_err(Attempt::Connect)?;
            let _ = s.set_nodelay(true);
            self.conn = Some(BufReader::with_capacity(256 * 1024, s));
        }
        let conn = self.conn.as_mut().expect("connected");
        let s = conn.get_mut();
        s.set_read_timeout(Some(timeout)).map_err(Attempt::BeforeAnswer)?;
        s.set_write_timeout(Some(timeout)).map_err(Attempt::BeforeAnswer)?;
        let body = body.unwrap_or(&[]);
        let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {}\r\nConnection: keep-alive\r\n", self.host);
        if !body.is_empty() || method == "POST" {
            req.push_str(&format!("Content-Type: application/json\r\nContent-Length: {}\r\n", body.len()));
        }
        req.push_str("\r\n");
        let mut whole = req.into_bytes();
        whole.extend_from_slice(body);
        s.write_all(&whole).and_then(|_| s.flush()).map_err(Attempt::BeforeAnswer)?;

        let result = (|| -> Result<(Head, bool), Attempt> {
            let lines = match read_head(conn) {
                Ok(Some(l)) => l,
                Ok(None) => return Err(Attempt::BeforeAnswer(io::Error::new(io::ErrorKind::UnexpectedEof, "closed before an answer"))),
                Err(e) if matches!(e.kind(), io::ErrorKind::ConnectionReset | io::ErrorKind::ConnectionAborted | io::ErrorKind::BrokenPipe) => {
                    return Err(Attempt::BeforeAnswer(e));
                }
                Err(e) => return Err(Attempt::During(e)),
            };
            let status_line = &lines[0];
            let mut parts = status_line.splitn(3, ' ');
            let (proto, code) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
            if !proto.starts_with("HTTP/1.") {
                return Err(Attempt::During(io::Error::new(io::ErrorKind::InvalidData, format!("not HTTP: {status_line:?}"))));
            }
            let status: u16 = code.parse().map_err(|_| Attempt::During(io::Error::new(io::ErrorKind::InvalidData, format!("status {code:?}"))))?;
            let headers = parse_headers(&lines[1..]);
            if header(&headers, "transfer-encoding").is_some() {
                return Err(Attempt::During(io::Error::new(io::ErrorKind::InvalidData, "a chunked answer: not the hosted protocol")));
            }
            let close = header(&headers, "connection").is_some_and(|v| v.eq_ignore_ascii_case("close"));
            let length = content_length(&headers).map_err(Attempt::During)?;
            let streaming = stream_body(status);
            out.start(streaming);
            let got = if method == "HEAD" || status == 204 || status == 304 || (100..200).contains(&status) {
                0
            } else {
                match length {
                    Some(n) => copy_exact(conn, n, out).map_err(Attempt::During)?,
                    // no length: the body runs to the end of the connection
                    None => copy_to_end(conn, out).map_err(Attempt::During)?,
                }
            };
            Ok((Head { status, headers, length: got }, close || length.is_none()))
        })();
        match result {
            Ok((head, done)) => {
                if done {
                    self.conn = None;
                }
                Ok(head)
            }
            Err(e) => {
                self.conn = None;
                Err(e)
            }
        }
    }
}

/// Where a request went wrong: before any of the answer came (worth one more
/// try on a fresh connection), or after.
enum Attempt {
    Connect(io::Error),
    BeforeAnswer(io::Error),
    During(io::Error),
}

impl Attempt {
    fn into_error(self) -> io::Error {
        match self {
            Attempt::Connect(e) | Attempt::BeforeAnswer(e) | Attempt::During(e) => e,
        }
    }
}

trait BodySink {
    /// Called once before the body: whether it goes to the stream.
    fn start(&mut self, _streaming: bool) {}
    fn put(&mut self, b: &[u8]) -> io::Result<()>;
}

impl BodySink for Vec<u8> {
    fn put(&mut self, b: &[u8]) -> io::Result<()> {
        self.extend_from_slice(b);
        Ok(())
    }
}

struct SinkChoice<'a> {
    sink: &'a mut dyn Write,
    small: &'a mut Vec<u8>,
    to_sink: &'a mut bool,
}

impl BodySink for SinkChoice<'_> {
    fn start(&mut self, streaming: bool) {
        *self.to_sink = streaming;
    }

    fn put(&mut self, b: &[u8]) -> io::Result<()> {
        if *self.to_sink {
            self.sink.write_all(b)
        } else {
            self.small.extend_from_slice(b);
            Ok(())
        }
    }
}

fn copy_exact(r: &mut impl Read, mut n: u64, out: &mut dyn BodySink) -> io::Result<u64> {
    let mut buf = vec![0u8; 256 * 1024];
    let total = n;
    while n > 0 {
        let want = buf.len().min(n as usize);
        let got = r.read(&mut buf[..want])?;
        if got == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("the body broke off {} bytes short of {total}", n)));
        }
        out.put(&buf[..got])?;
        n -= got as u64;
    }
    Ok(total)
}

fn copy_to_end(r: &mut impl Read, out: &mut dyn BodySink) -> io::Result<u64> {
    let mut buf = vec![0u8; 64 * 1024];
    let mut total = 0;
    loop {
        let got = r.read(&mut buf)?;
        if got == 0 {
            return Ok(total);
        }
        out.put(&buf[..got])?;
        total += got as u64;
    }
}

// ── the server ──────────────────────────────────────────────────────────────

/// One request as a handler sees it.
#[derive(Clone, Debug)]
pub struct Request {
    pub method: String,
    /// The path without the query.
    pub path: String,
    /// `k=v` pairs of the query, as sent (not percent-decoded).
    pub query: Vec<(String, String)>,
    /// Names in lower case.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    /// When the whole request was in.
    pub arrived: Instant,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        header(&self.headers, name)
    }

    pub fn query(&self, name: &str) -> Option<&str> {
        self.query.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }

    /// The body as a JSON value; an empty body is `{}`.
    pub fn json(&self) -> Result<Value, String> {
        if self.body.is_empty() {
            return Ok(Value::Object(Default::default()));
        }
        serde_json::from_slice(&self.body).map_err(|e| e.to_string())
    }
}

/// What a handler answers: a status, a content type, extra headers, a body.
#[derive(Clone, Debug)]
pub struct Answer {
    pub status: u16,
    pub content_type: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Answer {
    pub fn json(status: u16, v: &Value) -> Answer {
        Answer { status, content_type: "application/json".into(), headers: Vec::new(), body: v.to_string().into_bytes() }
    }

    /// `{"error": message}`, as the phone answers a refusal.
    pub fn error(status: u16, message: &str) -> Answer {
        Answer::json(status, &serde_json::json!({ "error": message }))
    }

    pub fn bytes(status: u16, content_type: &str, body: Vec<u8>) -> Answer {
        Answer { status, content_type: content_type.into(), headers: Vec::new(), body }
    }

    pub fn with_header(mut self, name: &str, value: &str) -> Answer {
        self.headers.push((name.into(), value.into()));
        self
    }
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        507 => "Insufficient Storage",
        _ => "Status",
    }
}

/// The next request on a connection; `None` when the client closed it.
pub fn read_request(r: &mut impl BufRead) -> io::Result<Option<Request>> {
    let Some(lines) = read_head(r)? else { return Ok(None) };
    let mut first = lines[0].split(' ');
    let (method, target) = (first.next().unwrap_or("").to_ascii_uppercase(), first.next().unwrap_or("/").to_string());
    let headers = parse_headers(&lines[1..]);
    if header(&headers, "transfer-encoding").is_some() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "a body needs a Content-Length"));
    }
    let n = content_length(&headers)?.unwrap_or(0);
    if n > 16 * 1024 * 1024 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "body too large"));
    }
    let mut body = vec![0u8; n as usize];
    r.read_exact(&mut body)?;
    let (path, q) = target.split_once('?').unwrap_or((&target, ""));
    let query = q.split('&').filter(|p| !p.is_empty()).map(|p| p.split_once('=').map_or((p.to_string(), String::new()), |(k, v)| (k.into(), v.into()))).collect();
    Ok(Some(Request { method, path: path.to_string(), query, headers, body, arrived: Instant::now() }))
}

/// An answer with its `Content-Length`; `body` false leaves the body out (a `HEAD`).
pub fn write_answer(w: &mut impl Write, a: &Answer, keep_alive: bool, body: bool) -> io::Result<()> {
    let mut head = format!("HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\n", a.status, reason(a.status), a.content_type, a.body.len());
    for (k, v) in &a.headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str(if keep_alive { "Connection: keep-alive\r\n\r\n" } else { "Connection: close\r\n\r\n" });
    let mut whole = head.into_bytes();
    if body {
        whole.extend_from_slice(&a.body);
    }
    w.write_all(&whole)?;
    w.flush()
}

pub type Handler = dyn Fn(&Request) -> Answer + Send + Sync;

/// Serves `handler` on a listener, each connection on a thread of its own,
/// until stopped or dropped. A `HEAD` is its `GET` without the body.
pub struct Server {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Server {
    pub fn start(listener: TcpListener, handler: Arc<Handler>) -> io::Result<Server> {
        let addr = listener.local_addr()?;
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let thread = std::thread::Builder::new().name(format!("http-{addr}")).spawn(move || {
            for conn in listener.incoming() {
                if flag.load(Ordering::SeqCst) {
                    break;
                }
                let Ok(s) = conn else { continue };
                let (h, f) = (handler.clone(), flag.clone());
                let _ = std::thread::Builder::new().name("http-conn".into()).spawn(move || serve(s, &*h, &f));
            }
        })?;
        Ok(Server { addr, stop, thread: Some(thread) })
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Stops listening; connections under way finish their request.
    pub fn stop(&mut self) {
        if self.stop.swap(true, Ordering::SeqCst) {
            return;
        }
        // wake the listener up
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_secs(1));
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop();
    }
}

/// A connection each part of which is acknowledged as it is read. A sender that waits with the last part of what it says until the parts before are acknowledged, as WSL's own
/// relay from Windows does, waits 40 ms else, and so did every body of more than some kB.
struct Prompt(TcpStream);

impl io::Read for Prompt {
    fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
        #[cfg(target_os = "linux")]
        let _ = std::os::linux::net::TcpStreamExt::set_quickack(&self.0, true); // for this once: the kernel takes it back
        self.0.read(b)
    }
}

fn serve(s: TcpStream, handler: &Handler, stop: &AtomicBool) {
    let _ = s.set_nodelay(true);
    let _ = s.set_read_timeout(Some(Duration::from_secs(30)));
    let Ok(w) = s.try_clone() else { return };
    let mut w = io::BufWriter::new(w);
    let mut r = BufReader::new(Prompt(s));
    while !stop.load(Ordering::SeqCst) {
        let req = match read_request(&mut r) {
            Ok(Some(req)) => req,
            Ok(None) => break,
            Err(e) => {
                if e.kind() == io::ErrorKind::InvalidData {
                    let _ = write_answer(&mut w, &Answer::error(400, &e.to_string()), false, true);
                }
                break;
            }
        };
        let head = req.method == "HEAD";
        let a = if head { handler(&Request { method: "GET".into(), ..req.clone() }) } else { handler(&req) };
        let keep = !req.header("connection").is_some_and(|v| v.eq_ignore_ascii_case("close"));
        if write_answer(&mut w, &a, keep, !head).is_err() || !keep {
            break;
        }
    }
    let _ = r.get_ref().0.shutdown(Shutdown::Both);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn echo() -> Server {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        Server::start(
            l,
            Arc::new(|r: &Request| match r.path.as_str() {
                "/close" => Answer::json(200, &json!({"bye": true})).with_header("X-Test", "1"),
                "/big" => Answer::bytes(200, "application/octet-stream", (0..300_000u32).map(|i| i as u8).collect()),
                _ => Answer::json(
                    if r.method == "POST" { 201 } else { 200 },
                    &json!({"method": r.method, "path": r.path, "q": r.query("a"), "body": r.json().ok()}),
                ),
            }),
        )
        .unwrap()
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn who_sends_in_parts_does_not_wait_for_an_answer_to_each() {
        let e = echo();
        let mut c = TcpStream::connect(e.addr()).unwrap(); // as it is from the start: a small part waits until the one before is acknowledged
        let mut times: Vec<Duration> = (0..21)
            .map(|_| {
                let t = Instant::now();
                c.write_all(b"POST /echo HTTP/1.1\r\nHost: x\r\nContent-Length: 3\r\n\r\n").unwrap();
                c.write_all(b"abc").unwrap();
                let mut b = [0; 4096];
                assert!(c.read(&mut b).unwrap() > 0);
                std::thread::sleep(Duration::from_millis(5));
                t.elapsed()
            })
            .collect();
        times.sort();
        assert!(times[10] < Duration::from_millis(25), "{:?} at the median", times[10]);
    }

    #[test]
    fn a_kept_connection_carries_requests_and_bodies_both_ways() {
        let srv = echo();
        let mut c = Client::new(srv.addr(), srv.addr().to_string());
        let t = Duration::from_secs(5);
        let a = c.request("GET", "/x?a=1&b", None, t).unwrap();
        assert_eq!(a.status, 200);
        assert_eq!(a.json().unwrap(), json!({"method": "GET", "path": "/x", "q": "1", "body": {}}));
        let a = c.request("POST", "/y", Some(br#"{"k":[1,2]}"#), t).unwrap();
        assert_eq!((a.status, a.json().unwrap()["body"].clone()), (201, json!({"k": [1, 2]})));
        let a = c.request("HEAD", "/close", None, t).unwrap();
        assert_eq!((a.status, a.body.len(), a.header("x-test")), (200, 0, Some("1")));
        let mut sink = Vec::new();
        let (h, small) = c.request_into("GET", "/big", t, &mut sink).unwrap();
        assert_eq!((h.status, h.length, sink.len(), small.len()), (200, 300_000, 300_000, 0));
        assert!(sink.iter().enumerate().all(|(i, b)| *b == i as u8));
    }

    #[test]
    fn a_connection_the_server_closed_is_opened_again() {
        let srv = echo();
        let mut c = Client::new(srv.addr(), "x".into());
        let t = Duration::from_secs(5);
        assert_eq!(c.request("GET", "/1", None, t).unwrap().status, 200);
        // the server drops the kept connection as the phone does an idle one
        c.conn.as_ref().unwrap().get_ref().shutdown(Shutdown::Both).unwrap();
        assert_eq!(c.request("GET", "/2", None, t).unwrap().json().unwrap()["path"], "/2");
    }
}

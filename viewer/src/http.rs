//! `GET` from a program on this PC, and `POST` to it, over one connection that stays. No more of HTTP than the guide, the builder and the host speak, and what a program with a layer of
//! its own may answer with: a length told beforehand, pieces, or an end that is the connection's. Whoever answers cannot hold this program up, nor fill its memory.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

/// Longer than this nobody takes to go on who is there; and all of an answer may take so long.
const PATIENCE: Duration = Duration::from_secs(4);
const WHOLE: Duration = Duration::from_secs(30);
/// No answer is larger: a room of 40 million points. Memory is taken as it comes, not as it is promised.
const MOST: u64 = 500 << 20;
/// The lines before the answer: how long each may be, and how many.
const LINE: u64 = 8 << 10;
const LINES: usize = 100;

/// A connection of which nothing is read any more once the time is up.
struct Until {
    s: TcpStream,
    end: Instant,
}

impl Read for Until {
    fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
        let left = self.end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "the answer takes too long"));
        }
        self.s.set_read_timeout(Some(left.min(PATIENCE)))?;
        self.s.read(b)
    }
}

pub struct Get {
    host: String,
    at: SocketAddr,
    before: String,
    open: Option<BufReader<Until>>,
    whole: Duration,
}

fn wrong(e: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e.into())
}

impl Get {
    /// `address`: `http://127.0.0.1:8770/room`; what is asked for is added to it.
    pub fn new(address: &str) -> io::Result<Get> {
        let rest = address.strip_prefix("http://").ok_or_else(|| wrong(format!("{address}: not an address that begins with http://")))?;
        let (host, before) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
        let with_port = if host.contains(':') { host.to_string() } else { format!("{host}:80") };
        let at = with_port.to_socket_addrs()?.find(SocketAddr::is_ipv4).ok_or_else(|| wrong(format!("{host}: no such host")))?;
        // the scan answers only who asks from this PC, and this window has no business elsewhere
        if !at.ip().is_loopback() {
            return Err(wrong(format!("{host}: not on this PC; a feed is at 127.0.0.1")));
        }
        Ok(Get { host: host.to_string(), at, before: before.trim_end_matches('/').to_string(), open: None, whole: WHOLE })
    }

    /// The status and the body. A connection that was closed meanwhile is opened anew, once.
    pub fn get(&mut self, path: &str) -> io::Result<(u16, Vec<u8>)> {
        self.with(path, None)
    }

    /// The same, `body` going there.
    pub fn post(&mut self, path: &str, body: &[u8]) -> io::Result<(u16, Vec<u8>)> {
        self.with(path, Some(body))
    }

    fn with(&mut self, path: &str, body: Option<&[u8]>) -> io::Result<(u16, Vec<u8>)> {
        let kept = self.open.is_some();
        match self.ask(path, body) {
            Err(e) if kept && e.kind() != io::ErrorKind::TimedOut && e.kind() != io::ErrorKind::WouldBlock => self.ask(path, body),
            got => got,
        }
    }

    fn ask(&mut self, path: &str, body: Option<&[u8]>) -> io::Result<(u16, Vec<u8>)> {
        // taken: after anything that goes wrong the connection is no more
        let mut c = match self.open.take() {
            Some(c) => c,
            None => {
                let s = TcpStream::connect_timeout(&self.at, Duration::from_millis(700))?;
                s.set_write_timeout(Some(PATIENCE))?;
                s.set_nodelay(true)?;
                BufReader::with_capacity(1 << 16, Until { s, end: Instant::now() })
            }
        };
        c.get_mut().end = Instant::now() + self.whole;
        let root = if self.before.is_empty() && !path.starts_with('/') { "/" } else { "" };
        let (method, length) = body.map_or(("GET", String::new()), |b| ("POST", format!("Content-Length: {}\r\n", b.len())));
        let mut all = format!("{method} {}{root}{path} HTTP/1.1\r\nHost: {}\r\n{length}\r\n", self.before, self.host).into_bytes();
        all.extend_from_slice(body.unwrap_or_default());
        c.get_mut().s.write_all(&all)?;
        let first = line(&mut c)?;
        let status = first.split(' ').nth(1).and_then(|s| s.parse().ok()).ok_or_else(|| wrong(format!("not an answer: {first}")))?;
        let (mut length, mut pieces, mut stays) = (None, false, first.starts_with("HTTP/1.1"));
        for i in 0.. {
            let l = line(&mut c)?;
            if l.is_empty() {
                break;
            }
            if i == LINES {
                return Err(wrong("too many lines before the answer"));
            }
            let (name, value) = l.split_once(':').unwrap_or((&l, ""));
            match name.to_ascii_lowercase().as_str() {
                "content-length" => length = Some(value.trim().parse::<u64>().map_err(|_| wrong(format!("a length of {value}")))?),
                "transfer-encoding" => pieces = value.to_ascii_lowercase().contains("chunked"),
                "connection" => stays &= !value.trim().eq_ignore_ascii_case("close"),
                _ => {}
            }
        }
        let mut body = Vec::new();
        if pieces {
            loop {
                let l = line(&mut c)?;
                let n = u64::from_str_radix(l.split(';').next().unwrap_or("").trim(), 16).map_err(|_| wrong(format!("a piece of {l}")))?;
                exactly(&mut c, n, &mut body)?;
                // behind each piece an empty line; behind the last, which has nothing, what else there is to say
                while !line(&mut c)?.is_empty() {}
                if n == 0 {
                    break;
                }
            }
        } else if let Some(n) = length {
            exactly(&mut c, n, &mut body)?;
        } else if status != 204 && status != 304 {
            // it ends when the connection does
            stays = false;
            c.by_ref().take(MOST + 1).read_to_end(&mut body)?;
            if body.len() as u64 > MOST {
                return Err(wrong("an answer without an end"));
            }
        }
        self.open = stays.then_some(c);
        Ok((status, body))
    }
}

fn line(c: &mut BufReader<Until>) -> io::Result<String> {
    let mut b = Vec::new();
    c.by_ref().take(LINE).read_until(b'\n', &mut b)?;
    if b.last() != Some(&b'\n') {
        return Err(if b.len() as u64 == LINE { wrong("a line without an end") } else { io::ErrorKind::UnexpectedEof.into() });
    }
    Ok(String::from_utf8_lossy(&b).trim_end().to_string())
}

fn exactly(c: &mut BufReader<Until>, n: u64, to: &mut Vec<u8>) -> io::Result<()> {
    if n.saturating_add(to.len() as u64) > MOST {
        return Err(wrong(format!("an answer of {n} bytes")));
    }
    if (c.by_ref().take(n).read_to_end(to)? as u64) < n { Err(io::ErrorKind::UnexpectedEof.into()) } else { Ok(()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::mpsc::{Receiver, channel};

    /// Whoever answers each connection with `answer`, a piece at a time, and closes it unless it `stays`; and the first lines it was asked with.
    fn says(answer: &'static [&'static [u8]], stays: bool, every: Duration) -> (u16, Receiver<String>) {
        let l = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let (port, (tell, told)) = (l.local_addr().unwrap().port(), channel());
        std::thread::spawn(move || {
            for c in l.incoming() {
                let (mut c, tell) = (c.unwrap(), tell.clone());
                std::thread::spawn(move || {
                    let mut r = BufReader::new(c.try_clone().unwrap());
                    loop {
                        let mut first = String::new();
                        let mut l = String::from("x");
                        if r.read_line(&mut first).unwrap_or(0) == 0 {
                            return;
                        }
                        while !l.trim().is_empty() {
                            l.clear();
                            if r.read_line(&mut l).unwrap_or(0) == 0 {
                                return;
                            }
                        }
                        let _ = tell.send(first);
                        for p in answer {
                            if c.write_all(p).is_err() {
                                return;
                            }
                            std::thread::sleep(every);
                        }
                        if !stays {
                            return;
                        }
                    }
                });
            }
        });
        (port, told)
    }

    #[test]
    fn an_answer_is_taken_whole_however_its_end_is_told() {
        const ENDS: [(&[&[u8]], bool); 3] = [
            (&[b"HTTP/1.0 200 OK\r\nContent-Type: application/json\r\n\r\n{\"words\"", b": []}"], false),
            (&[b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n8\r\n{\"words\"\r\n", b"5;x=1\r\n: []}\r\n0\r\nMore: 1\r\n\r\n"], true),
            (&[b"HTTP/1.1 200 OK\r\nContent-Length: 13\r\n\r\n{\"words\"", b": []}"], true),
        ];
        for (answer, stays) in ENDS {
            let (port, told) = says(answer, stays, Duration::from_millis(5));
            let mut g = Get::new(&format!("http://127.0.0.1:{port}/layer")).unwrap();
            for _ in 0..3 {
                assert_eq!(g.get("").unwrap(), (200, b"{\"words\": []}".to_vec()));
                assert_eq!(told.recv().unwrap(), "GET /layer HTTP/1.1\r\n");
            }
            assert_eq!(g.open.is_some(), stays);
        }
    }

    #[test]
    fn an_address_without_a_path_asks_for_the_root() {
        let (port, told) = says(&[b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"], true, Duration::ZERO);
        for (address, path, first) in [("", "", "GET / "), ("/", "", "GET / "), ("", "/state", "GET /state "), ("/room", "/state", "GET /room/state ")] {
            Get::new(&format!("http://127.0.0.1:{port}{address}")).unwrap().get(path).unwrap();
            assert!(told.recv().unwrap().starts_with(first), "{address:?} {path:?}");
        }
    }

    #[test]
    fn whoever_answers_without_end_is_left() {
        const LONG: &[u8] = &[b'a'; 1 << 16];
        const MANY: &[u8] = b"X: 1\r\nX: 1\r\nX: 1\r\nX: 1\r\nX: 1\r\nX: 1\r\nX: 1\r\nX: 1\r\nX: 1\r\nX: 1\r\n";
        let quick = |answer, why: &str| {
            let (port, _told) = says(answer, true, Duration::ZERO);
            let t = Instant::now();
            let e = Get::new(&format!("http://127.0.0.1:{port}")).unwrap().get("/state").unwrap_err();
            assert!(e.to_string().contains(why) && t.elapsed() < Duration::from_secs(1), "{e} after {:?}", t.elapsed());
        };
        quick(&[b"HTTP/1.1 200 OK\r\nX: ", LONG, LONG, LONG], "a line without an end");
        quick(&[b"HTTP/1.1 200 OK\r\n", MANY, MANY, MANY, MANY, MANY, MANY, MANY, MANY, MANY, MANY, MANY], "too many lines");
        quick(&[b"HTTP/1.1 200 OK\r\nContent-Length: 99999999999\r\n\r\n"], "an answer of 99999999999 bytes");
        quick(&[b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nffffffffffffffff\r\n"], "an answer of");
        // a byte now and then, each of them in time
        let (port, _told) = says(&[b"HTTP/1.1 200 OK\r\nContent-Length: 90\r\n\r\n", b"a", b"a", b"a", b"a", b"a", b"a", b"a", b"a", b"a", b"a", b"a", b"a", b"a", b"a", b"a", b"a", b"a", b"a", b"a", b"a"], true, Duration::from_millis(100));
        let (mut g, t) = (Get::new(&format!("http://127.0.0.1:{port}")).unwrap(), Instant::now());
        g.whole = Duration::from_millis(500);
        assert_eq!(g.get("/state").unwrap_err().kind(), io::ErrorKind::TimedOut);
        assert!(t.elapsed() < Duration::from_secs(1));
    }
}

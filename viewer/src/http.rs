//! `GET` from a program on this PC, over one connection that stays. No more of HTTP than the guide, the builder and the host speak.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::Duration;

/// Longer than this nobody takes to answer who is there, s.
const PATIENCE: Duration = Duration::from_secs(4);
/// No answer is larger: a room of 40 million points.
const MOST: usize = 500 << 20;

pub struct Get {
    host: String,
    at: SocketAddr,
    before: String,
    open: Option<BufReader<TcpStream>>,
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
        Ok(Get { host: host.to_string(), at, before: before.trim_end_matches('/').to_string(), open: None })
    }

    /// The status and the body. A connection that was closed meanwhile is opened anew, once.
    pub fn get(&mut self, path: &str) -> io::Result<(u16, Vec<u8>)> {
        let kept = self.open.is_some();
        match self.ask(path) {
            Err(e) if kept && e.kind() != io::ErrorKind::TimedOut && e.kind() != io::ErrorKind::WouldBlock => self.ask(path),
            got => got,
        }
    }

    fn ask(&mut self, path: &str) -> io::Result<(u16, Vec<u8>)> {
        // taken: after anything that goes wrong the connection is no more
        let mut c = match self.open.take() {
            Some(c) => c,
            None => {
                let s = TcpStream::connect_timeout(&self.at, Duration::from_millis(700))?;
                s.set_read_timeout(Some(PATIENCE))?;
                s.set_write_timeout(Some(PATIENCE))?;
                s.set_nodelay(true)?;
                BufReader::with_capacity(1 << 16, s)
            }
        };
        c.get_mut().write_all(format!("GET {}{path} HTTP/1.1\r\nHost: {}\r\n\r\n", self.before, self.host).as_bytes())?;
        let mut line = String::new();
        let mut next = |c: &mut BufReader<TcpStream>| -> io::Result<String> {
            line.clear();
            if c.read_line(&mut line)? == 0 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            Ok(line.trim_end().to_string())
        };
        let first = next(&mut c)?;
        let status = first.split(' ').nth(1).and_then(|s| s.parse().ok()).ok_or_else(|| wrong(format!("not an answer: {first}")))?;
        let (mut length, mut stays) = (None, first.starts_with("HTTP/1.1"));
        loop {
            let l = next(&mut c)?;
            if l.is_empty() {
                break;
            }
            let (name, value) = l.split_once(':').unwrap_or((&l, ""));
            match name.to_ascii_lowercase().as_str() {
                "content-length" => length = value.trim().parse::<usize>().ok(),
                "connection" => stays &= !value.trim().eq_ignore_ascii_case("close"),
                _ => {}
            }
        }
        let n = length.unwrap_or(0);
        if n > MOST {
            return Err(wrong(format!("an answer of {n} bytes")));
        }
        let mut body = Vec::with_capacity(n);
        if c.by_ref().take(n as u64).read_to_end(&mut body)? < n {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        // where no length is told the end is not known
        self.open = (stays && (length.is_some() || status == 204)).then_some(c);
        Ok((status, body))
    }
}

//! The few hosted routes the probe calls (docs/HOSTED.md), over a plain
//! HTTP/1.1 request on its own connection: a JSON body with a
//! `Content-Length`, the answer read to its `Content-Length`.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::Duration;

use serde_json::Value;

/// `http://<host>:<port>` (the port 8080 when left out) as an address.
pub fn parse_url(url: &str) -> Result<SocketAddr, String> {
    let rest = url.strip_prefix("http://").unwrap_or(url).trim_end_matches('/');
    if rest.is_empty() || rest.contains('/') {
        return Err(format!("{url:?}: give the phone as http://<ip>:<port>"));
    }
    let with_port = if rest.rsplit_once(':').is_some_and(|(_, p)| p.parse::<u16>().is_ok()) { rest.to_string() } else { format!("{rest}:8080") };
    with_port
        .to_socket_addrs()
        .map_err(|e| format!("{url}: {e}"))?
        .find(SocketAddr::is_ipv4)
        .ok_or_else(|| format!("{url}: no IPv4 address"))
}

/// `method path` with `body`: the status and the answer, parsed as JSON
/// where it is (else as a string).
pub fn request(addr: SocketAddr, method: &str, path: &str, body: Option<&Value>, timeout: Duration) -> Result<(u16, Value), String> {
    let what = format!("{method} {path}");
    let fail = |e: std::io::Error| format!("{what}: {e}");
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).map_err(|e| format!("{what}: {addr}: {e}"))?;
    s.set_read_timeout(Some(timeout)).map_err(fail)?;
    s.set_write_timeout(Some(timeout)).map_err(fail)?;
    let body = body.map(Value::to_string).unwrap_or_default();
    let head = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    s.write_all(head.as_bytes()).and_then(|_| s.write_all(body.as_bytes())).map_err(fail)?;
    let mut r = BufReader::new(s);
    let mut line = String::new();
    r.read_line(&mut line).map_err(fail)?;
    let status = line
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse::<u16>().ok())
        .ok_or_else(|| format!("{what}: the answer begins {:?}, not an HTTP status line", line.trim_end()))?;
    let mut length = None;
    loop {
        line.clear();
        if r.read_line(&mut line).map_err(fail)? == 0 {
            return Err(format!("{what}: the answer's head broke off"));
        }
        let l = line.trim_end();
        if l.is_empty() {
            break;
        }
        if let Some((k, v)) = l.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            length = v.trim().parse::<usize>().ok();
        }
    }
    let mut buf = Vec::new();
    match length {
        Some(n) => {
            buf.resize(n, 0);
            r.read_exact(&mut buf).map_err(fail)?;
        }
        None => {
            r.read_to_end(&mut buf).map_err(fail)?;
        }
    }
    let v = serde_json::from_slice(&buf).unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&buf).into_owned()));
    Ok((status, v))
}

/// What an error answer says: its `error`, else the whole answer.
pub fn error_text(v: &Value) -> String {
    v.get("error").and_then(Value::as_str).map_or_else(|| v.to_string(), str::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_phone_url_is_an_address_with_8080_by_default() {
        assert_eq!(parse_url("http://192.168.0.172:8080").unwrap(), "192.168.0.172:8080".parse().unwrap());
        assert_eq!(parse_url("http://192.168.0.172/").unwrap(), "192.168.0.172:8080".parse().unwrap());
        assert_eq!(parse_url("127.0.0.1:9000").unwrap(), "127.0.0.1:9000".parse().unwrap());
        assert!(parse_url("http://1.2.3.4:8080/status").is_err());
        assert!(parse_url("http://").is_err());
    }
}

//! `GET /eye` and `POST /picture` of a trial ([`crate::trial`]), on a port of 127.0.0.1, as the live host has them on that of its `--view` (docs/REMOTE.md): so that who
//! draws the room for the phone can be tried with a way that was made up or recorded.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Duration;

use easyscanner_stream::film::Film;

/// A picture is far smaller.
const MOST: usize = 8 << 20;

pub fn serve(port: u16, film: Arc<Film>) -> Result<(), String> {
    let l = TcpListener::bind((Ipv4Addr::LOCALHOST, port)).map_err(|e| format!("--view {port}: {e}"))?;
    std::thread::spawn(move || {
        for c in l.incoming().flatten() {
            let film = film.clone();
            std::thread::spawn(move || while answer(&c, &film).is_ok() {});
        }
    });
    Ok(())
}

/// One request of a connection; `Err` when there is none more.
fn answer(c: &TcpStream, film: &Film) -> std::io::Result<()> {
    c.set_nodelay(true)?;
    c.set_read_timeout(Some(Duration::from_secs(30)))?;
    let mut r = BufReader::new(c);
    let (mut first, mut line, mut length) = (String::new(), String::new(), 0);
    if r.read_line(&mut first)? == 0 {
        return Err(std::io::ErrorKind::UnexpectedEof.into());
    }
    while line.trim() != "" || line.is_empty() {
        line.clear();
        if r.read_line(&mut line)? == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        if let Some((k, v)) = line.split_once(':')
            && k.eq_ignore_ascii_case("content-length")
        {
            length = v.trim().parse().unwrap_or(MOST + 1);
        }
    }
    if length > MOST {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    let mut body = vec![0; length];
    r.read_exact(&mut body)?;
    let path = first.split(' ').nth(1).unwrap_or("");
    let told = match (first.split(' ').next(), path.split_once('?').unwrap_or((path, ""))) {
        (Some("GET"), ("/eye", q)) => Ok(film.eye(q.strip_prefix("after=").and_then(|n| n.parse().ok()).unwrap_or(0))),
        (Some("POST"), ("/picture", _)) => film.give(&body),
        _ => Err("GET /eye or POST /picture".into()),
    };
    let (status, text) = told.map_or_else(|e| ("400 Bad Request", serde_json::json!({"error": e}).to_string()), |v| ("200 OK", v.to_string()));
    let mut w = c;
    w.write_all(format!("HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{text}", text.len()).as_bytes())
}

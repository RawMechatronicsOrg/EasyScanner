//! What a running `easyscanner-host live` sees, for a screen on this PC: the
//! newest frame with what the engine found in it, and the cloud
//! (docs/REMOTE.md). On a port of 127.0.0.1, to be read only.
//!
//! `GET /frame?after=<ts_ns>` and `GET /cloud?have=<n>`: as
//! [`Stream::view_frame`] and [`Stream::view_cloud`] give them, `204` when
//! there is nothing newer.

use std::net::{Ipv4Addr, TcpListener};
use std::sync::Arc;

use crate::http::{Answer, Request, Server};
use crate::live::Stream;

pub fn serve(port: u16, stream: Arc<Stream>) -> Result<Server, String> {
    let l = TcpListener::bind((Ipv4Addr::LOCALHOST, port)).map_err(|e| format!("--view {port}: {e}"))?;
    Server::start(l, Arc::new(move |r: &Request| answer(&stream, r))).map_err(|e| format!("--view {port}: {e}"))
}

fn answer(stream: &Stream, r: &Request) -> Answer {
    // a page of the web whose name was made to lead here does not get the camera's picture
    if !r.header("host").is_some_and(|h| h.starts_with("127.0.0.1") || h.starts_with("localhost")) {
        return Answer::error(403, "from this PC, by its number");
    }
    let number = |k: &str| r.query(k).and_then(|v| v.parse::<i64>().ok()).unwrap_or(0);
    let found = match (r.method.as_str(), r.path.as_str()) {
        ("GET", "/frame") => stream.view_frame(number("after")),
        ("GET", "/cloud") => stream.view_cloud(number("have") as u64),
        _ => return Answer::error(404, "GET /frame or /cloud"),
    };
    found.map_or_else(|| Answer::bytes(204, "application/octet-stream", Vec::new()), |b| Answer::bytes(200, "application/octet-stream", b))
}

//! The echo host ([`easyscanner_stream::echo`]) as a program, to check a
//! phone's side of the stream without the engine: the app's JVM tests run
//! it against the Kotlin side when it is built (`cargo test` builds it).
//!
//! ```text
//! stream-echo listen [--bind 127.0.0.1] [--port 0] [--end-after N]
//!     phone-led: waits for one phone; prints `listening <port>` once it listens
//! stream-echo connect <ip:port> <stream_id> [--end-after N]
//!     hosted: connects to a phone that listens for this stream
//! ```
//!
//! When the connection is over it prints `summary <json>` (what came, the
//! clock fit) and exits 0; a handshake that fails prints `error <why>` and
//! exits 1.

use std::io::Write;
use std::net::{SocketAddr, TcpListener};
use std::process::ExitCode;

use easyscanner_stream::clock::RefClock;
use easyscanner_stream::echo::{self, Options};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let options = Options { end_after_frames: flag("--end-after").map(|n| n.parse().expect("--end-after takes a number")) };
    let result = match args.first().map(String::as_str) {
        Some("listen") => {
            let bind = flag("--bind").unwrap_or_else(|| "127.0.0.1".into());
            let port: u16 = flag("--port").map(|p| p.parse().expect("--port takes a port")).unwrap_or(0);
            let listener = match TcpListener::bind((bind.as_str(), port)) {
                Ok(l) => l,
                Err(e) => return fail(&format!("cannot listen on {bind}:{port}: {e}")),
            };
            println!("listening {}", listener.local_addr().map(|a| a.port()).unwrap_or(0));
            let _ = std::io::stdout().flush();
            match listener.accept() {
                Ok((s, _)) => echo::serve_accepted(s, RefClock::new(), options),
                Err(e) => return fail(&format!("accept: {e}")),
            }
        }
        Some("connect") => {
            let (Some(addr), Some(id)) = (args.get(1), args.get(2)) else { return usage() };
            let addr: SocketAddr = match addr.parse() {
                Ok(a) => a,
                Err(e) => return fail(&format!("{addr}: {e}")),
            };
            echo::serve_connected(addr, id, RefClock::new(), options)
        }
        _ => return usage(),
    };
    match result {
        Ok(summary) => {
            println!("summary {}", summary.json());
            ExitCode::SUCCESS
        }
        Err(e) => fail(&e.to_string()),
    }
}

fn fail(why: &str) -> ExitCode {
    println!("error {why}");
    ExitCode::FAILURE
}

fn usage() -> ExitCode {
    eprintln!("usage: stream-echo listen [--bind IP] [--port N] [--end-after N] | connect <ip:port> <stream_id> [--end-after N]");
    ExitCode::from(2)
}
